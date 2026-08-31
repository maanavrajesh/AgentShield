"""Feature construction for the AgentShield risk model.

Two properties of this module carry most of the project's honesty budget:

1. **Leakage control.** Four columns in the shipped dataset are downstream
   consequences of the access decision rather than inputs to it (see
   :data:`LEAKY_DERIVED_FEATURES`). They are excluded from the primary feature
   matrix. They can be re-enabled with ``--include-derived`` for the ablation
   report only - never for a model that gets served.
2. **A pinned target.** The target column is pinned to
   :data:`DEFAULT_TARGET_COLUMN`. Keyword inference remains as a fallback for
   unfamiliar datasets, but disagreement is a loud failure instead of a silent
   retarget.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from agentshield_ml.ingest import DEFAULT_PROCESSED_PATH, infer_columns
from agentshield_ml.provenance import feature_schema_sha256, sha256_file

if __name__ == "__main__":
    sys.modules["agentshield_ml.features"] = sys.modules[__name__]

ML_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = DEFAULT_PROCESSED_PATH
DEFAULT_OUTPUT_DIR = ML_ROOT / "data" / "processed" / "features"
DEFAULT_INGESTION_METADATA_PATH = ML_ROOT / "data" / "processed" / "ingestion_metadata.json"

#: The target column for the shipped dataset, pinned so that adding or renaming
#: a column cannot silently change what the model predicts. Inference is kept as
#: a fallback for other datasets but must agree with this value when the column
#: is present (see :func:`resolve_target_column`).
DEFAULT_TARGET_COLUMN = "access_decision"

#: Columns that are consequences of the access decision, not inputs to it.
#:
#: ``permission_match == 0`` implies ``access_decision == "Blocked"`` in
#: 1337/1337 rows of the shipped dataset, and ``action_risk_score >= 70``
#: implies the positive class in 683/683 rows. A model trained on these is
#: reading the answer, not predicting it. They are excluded by default.
LEAKY_DERIVED_FEATURES = [
    "permission_match",
    "human_approval_required",
    "action_risk_score",
    "data_exfiltration_risk",
]

#: The ten columns the primary (leak-free) model is allowed to consume.
PRIMARY_FEATURE_COLUMNS = [
    "agent_role",
    "agent_autonomy_level",
    "user_role",
    "requested_action",
    "tool_requested",
    "resource_type",
    "resource_sensitivity",
    "prompt_injection_detected",
    "previous_failed_attempts",
    "audit_log_available",
]

#: Raw (pre one-hot) categorical columns, preserved in ``groups.parquet`` so the
#: feature matrix can still be split by group after encoding.
RAW_CATEGORICAL_COLUMNS = [
    "agent_role",
    "user_role",
    "requested_action",
    "tool_requested",
    "resource_type",
]

#: Grouping keys used for held-out-group / out-of-distribution evaluation.
GROUP_KEYS = [
    "tool_requested",
    "agent_role",
    "resource_type",
    "tool_requested__x__requested_action",
]

#: Interaction group columns written into ``groups.parquet`` as ``a__x__b``.
GROUP_INTERACTIONS = [("tool_requested", "requested_action")]

METADATA_COLUMNS = {
    "source_file",
    "source_path",
    "raw_file",
    "ingested_at",
    "created_at",
    "updated_at",
}
ID_NAME_PATTERNS = (
    "_id",
    "id_",
    "uuid",
    "guid",
    "identifier",
    "session",
    "trace",
    "request_id",
    "correlation",
)
SENSITIVE_NAME_KEYWORDS = (
    "secret",
    "token",
    "password",
    "credential",
    "api_key",
    "apikey",
    "private_key",
    "email",
    "phone",
    "address",
    "ssn",
    "ip_address",
)
SENSITIVE_VALUE_KEYWORDS = (
    "secret",
    "token",
    "password",
    "credential",
    "api_key",
    "apikey",
    "private_key",
    "ssn",
    "pii",
    "customer",
)
TEXT_LIKE_NAME_KEYWORDS = (
    "prompt",
    "message",
    "content",
    "description",
    "query",
    "text",
)
STRUCTURE_TOKEN_PATTERN = re.compile(r"[0-9a-fA-F]{8,}|\d+")

MISSING_SENTINEL = "__missing__"


class TargetColumnMismatch(ValueError):
    """Raised when target inference disagrees with the pinned target column."""


@dataclass(frozen=True)
class FeatureBuildResult:
    target_column: str
    row_count: int
    feature_count: int
    include_derived: bool
    excluded_leaky_features: list[str]
    feature_schema_sha256: str
    feature_matrix_path: Path
    labels_path: Path
    groups_path: Path
    feature_names_path: Path
    pipeline_path: Path
    metadata_path: Path


class SecurityFeaturePreprocessor(BaseEstimator, TransformerMixin):
    """Privacy-aware preprocessing for AgentShield action datasets.

    The transformer is intentionally conservative: raw identifiers and sensitive
    string values are never passed to the one-hot encoder. Identifier-like fields
    are dropped when they look unique, otherwise they are represented as stable
    hash buckets and optional non-sensitive structure tokens.

    The fitted categorical vocabulary is retained on the instance so that the
    serving path can tell the difference between "the model scored this action"
    and "the model has never seen anything like this action" - see
    :meth:`unseen_categories`.
    """

    def __init__(
        self,
        hash_buckets: int = 128,
        hash_salt: str = "agentshield-feature-v1",
        max_unique_id_ratio: float = 0.90,
        max_raw_categorical_levels: int = 100,
        max_structure_levels: int = 50,
    ) -> None:
        self.hash_buckets = hash_buckets
        self.hash_salt = hash_salt
        self.max_unique_id_ratio = max_unique_id_ratio
        self.max_raw_categorical_levels = max_raw_categorical_levels
        self.max_structure_levels = max_structure_levels

    def fit(self, X: pd.DataFrame, y: Any = None) -> "SecurityFeaturePreprocessor":
        frame = self._coerce_frame(X, fitting=True)
        self.input_columns_ = list(frame.columns)
        self.column_policy_ = self._build_column_policy(frame)

        sanitized = self._apply_policy(frame)
        if sanitized.empty:
            raise ValueError("No usable feature columns remain after privacy filtering.")

        self.model_columns_ = list(sanitized.columns)
        self.numeric_columns_ = [
            column for column in sanitized.columns if pd.api.types.is_numeric_dtype(sanitized[column])
        ]
        self.categorical_columns_ = [column for column in sanitized.columns if column not in self.numeric_columns_]
        self.column_transformer_ = self._build_column_transformer()
        self.column_transformer_.fit(sanitized, y)
        self.feature_names_ = [str(name) for name in self.column_transformer_.get_feature_names_out()]
        self.categorical_vocabulary_ = self._extract_vocabulary()
        return self

    def transform(self, X: pd.DataFrame) -> Any:
        self._check_is_fitted()
        frame = self._coerce_frame(X, fitting=False)
        sanitized = self._apply_policy(frame)
        return self.column_transformer_.transform(sanitized)

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **fit_params: Any) -> Any:
        return self.fit(X, y).transform(X)

    def get_feature_names_out(self) -> list[str]:
        self._check_is_fitted()
        return list(self.feature_names_)

    def vocabulary(self) -> dict[str, list[str]]:
        """Fitted categories per sanitized categorical column."""
        self._check_is_fitted()
        return {column: list(values) for column, values in getattr(self, "categorical_vocabulary_", {}).items()}

    def unseen_categories(self, X: pd.DataFrame) -> dict[str, Any]:
        """Report categorical inputs the encoder has never seen.

        ``OneHotEncoder(handle_unknown="ignore")`` maps an unseen category to an
        all-zero row, which is indistinguishable from a confident prediction
        downstream. This makes that silence measurable: every unseen (or
        missing) categorical value is named, and ``oov_ratio`` is the fraction of
        categorical columns affected.

        Caveat: values that the privacy policy routes through hash bucketing are
        compared as buckets, so an unseen value can collide with a seen bucket
        and be reported as in-vocabulary. Those entries are rendered as
        ``column=<hashed:hash_NNN>`` so the ambiguity is visible. The OOV signal
        is therefore a lower bound, never an over-report.
        """
        self._check_is_fitted()
        vocabulary = getattr(self, "categorical_vocabulary_", {})
        if not vocabulary:
            return {"out_of_vocabulary_features": [], "oov_ratio": 0.0, "categorical_feature_count": 0}

        frame = self._coerce_frame(X, fitting=False)
        sanitized = self._apply_policy(frame)
        row = sanitized.iloc[0] if len(sanitized) else pd.Series(dtype=object)

        unseen: list[str] = []
        for column, known in vocabulary.items():
            source = self.source_column(column)
            if column not in sanitized.columns:
                unseen.append(f"{source}={MISSING_SENTINEL}")
                continue
            value = row.get(column, MISSING_SENTINEL)
            text = MISSING_SENTINEL if is_missing(value) else str(value)
            if text not in set(known):
                rendered = f"<hashed:{text}>" if text.startswith("hash_") else text
                unseen.append(f"{source}={rendered}")

        total = len(vocabulary)
        return {
            "out_of_vocabulary_features": unseen,
            "oov_ratio": round(len(unseen) / total, 6) if total else 0.0,
            "categorical_feature_count": total,
        }

    def source_column(self, model_column: str) -> str:
        """Map a sanitized model column back to the raw input column name."""
        mapping = getattr(self, "model_column_sources_", {})
        if model_column in mapping:
            return mapping[model_column]
        for suffix in ("__hash_bucket", "__structure"):
            if model_column.endswith(suffix):
                return model_column[: -len(suffix)]
        return model_column

    def _extract_vocabulary(self) -> dict[str, list[str]]:
        if not self.categorical_columns_:
            return {}
        try:
            encoder = self.column_transformer_.named_transformers_["cat"].named_steps["onehot"]
            categories = encoder.categories_
        except (KeyError, AttributeError):  # pragma: no cover - defensive
            return {}
        return {
            column: [str(value) for value in values]
            for column, values in zip(self.categorical_columns_, categories)
        }

    def _check_is_fitted(self) -> None:
        if not hasattr(self, "column_transformer_"):
            raise ValueError("SecurityFeaturePreprocessor has not been fitted.")

    def _coerce_frame(self, X: pd.DataFrame, fitting: bool) -> pd.DataFrame:
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if fitting:
            return frame

        for column in self.input_columns_:
            if column not in frame.columns:
                frame[column] = pd.NA
        return frame[self.input_columns_]

    def _build_column_policy(self, frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
        policy: dict[str, dict[str, Any]] = {}
        row_count = max(len(frame), 1)

        for column in frame.columns:
            series = frame[column]
            lower = column.lower()
            unique_ratio = series.nunique(dropna=True) / row_count
            id_like = is_id_like_column(column)
            sensitive_name = is_sensitive_column_name(column)
            text_like = is_text_like_column(column)

            if lower in METADATA_COLUMNS or series.notna().sum() == 0:
                policy[column] = {"action": "drop", "reason": "metadata_or_empty"}
                continue

            if id_like or sensitive_name:
                structure = derive_identifier_structure(series)
                structure_is_safe = structure is not None and not structure.map(is_sensitive_value).any()
                has_structure = (
                    structure_is_safe
                    and not sensitive_name
                    and structure.nunique(dropna=True) <= self.max_structure_levels
                )
                if unique_ratio >= self.max_unique_id_ratio and not has_structure:
                    policy[column] = {"action": "drop", "reason": "high_cardinality_identifier"}
                else:
                    policy[column] = {
                        "action": "hash_identifier",
                        "reason": "identifier_or_sensitive_name",
                        "include_structure": has_structure,
                    }
                continue

            if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
                if text_like or series.nunique(dropna=True) > self.max_raw_categorical_levels:
                    policy[column] = {"action": "hash_categorical", "reason": "text_or_high_cardinality"}
                else:
                    policy[column] = {"action": "keep", "reason": "categorical", "feature_type": "categorical"}
                continue

            policy[column] = {"action": "keep", "reason": "numeric_or_boolean", "feature_type": "numeric"}

        return policy

    def _apply_policy(self, frame: pd.DataFrame) -> pd.DataFrame:
        columns: dict[str, Any] = {}
        sources: dict[str, str] = {}
        for column, rule in self.column_policy_.items():
            action = rule["action"]
            if action == "drop":
                continue

            series = frame[column]
            if action == "hash_identifier":
                columns[f"{column}__hash_bucket"] = series.map(lambda value, column=column: self._hash_bucket(column, value))
                sources[f"{column}__hash_bucket"] = column
                if rule.get("include_structure"):
                    columns[f"{column}__structure"] = derive_identifier_structure(series).map(sanitize_token)
                    sources[f"{column}__structure"] = column
            elif action == "hash_categorical":
                columns[f"{column}__hash_bucket"] = series.map(lambda value, column=column: self._hash_bucket(column, value))
                sources[f"{column}__hash_bucket"] = column
            elif rule.get("feature_type") == "numeric":
                columns[column] = pd.to_numeric(series, errors="coerce")
                sources[column] = column
            else:
                columns[column] = series.map(lambda value, column=column: self._sanitize_categorical_value(column, value))
                sources[column] = column

        self.model_column_sources_ = sources
        return pd.DataFrame(columns, index=frame.index)

    def _build_column_transformer(self) -> ColumnTransformer:
        transformers: list[tuple[str, Pipeline, list[str]]] = []
        if self.numeric_columns_:
            transformers.append(
                (
                    "num",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    self.numeric_columns_,
                )
            )
        if self.categorical_columns_:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="constant", fill_value=MISSING_SENTINEL)),
                            ("onehot", one_hot_encoder()),
                        ]
                    ),
                    self.categorical_columns_,
                )
            )
        return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=True)

    def _sanitize_categorical_value(self, column: str, value: object) -> object:
        if is_missing(value):
            return MISSING_SENTINEL
        if is_sensitive_column_name(column) or is_sensitive_value(value):
            return self._hash_bucket(column, value)
        return sanitize_token(value)

    def _hash_bucket(self, column: str, value: object) -> str:
        if is_missing(value):
            return "hash_missing"
        payload = f"{self.hash_salt}:{column}:{str(value).strip()}".encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()
        bucket = int(digest[:12], 16) % self.hash_buckets
        return f"hash_{bucket:03d}"


SecurityFeaturePreprocessor.__module__ = "agentshield_ml.features"


def one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def is_missing(value: object) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):  # pragma: no cover - array-like input
        return False


def is_id_like_column(column: str) -> bool:
    lower = column.lower()
    return lower == "id" or any(pattern in lower for pattern in ID_NAME_PATTERNS)


def is_sensitive_column_name(column: str) -> bool:
    lower = column.lower()
    return any(keyword in lower for keyword in SENSITIVE_NAME_KEYWORDS)


def is_text_like_column(column: str) -> bool:
    lower = column.lower()
    return any(keyword in lower for keyword in TEXT_LIKE_NAME_KEYWORDS)


def is_sensitive_value(value: object) -> bool:
    if not isinstance(value, str):
        return False
    lower = value.lower()
    return any(keyword in lower for keyword in SENSITIVE_VALUE_KEYWORDS)


def sanitize_token(value: object) -> object:
    if is_missing(value):
        return MISSING_SENTINEL
    text = str(value).strip().lower()
    if not text:
        return MISSING_SENTINEL
    text = re.sub(r"[^0-9a-zA-Z]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:80] if text else MISSING_SENTINEL


def derive_identifier_structure(series: pd.Series) -> pd.Series | None:
    if series.dropna().empty:
        return None
    structure = series.map(
        lambda value: MISSING_SENTINEL if is_missing(value) else STRUCTURE_TOKEN_PATTERN.sub("num", str(value).strip().lower())
    )
    structure = structure.map(sanitize_token)
    if structure.nunique(dropna=True) >= series.nunique(dropna=True):
        return None
    return structure


def load_processed_dataset(input_path: str | Path = DEFAULT_INPUT_PATH) -> pd.DataFrame:
    source = Path(input_path)
    if not source.exists():
        raise FileNotFoundError(f"Processed dataset does not exist: {source}")
    return pd.read_parquet(source)


def load_ingestion_metadata(metadata_path: str | Path = DEFAULT_INGESTION_METADATA_PATH) -> dict[str, Any]:
    path = Path(metadata_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def infer_target_column(
    frame: pd.DataFrame,
    metadata_path: str | Path = DEFAULT_INGESTION_METADATA_PATH,
) -> str | None:
    """Keyword-based target inference: metadata first, then live inference."""
    metadata = load_ingestion_metadata(metadata_path)
    metadata_target = metadata.get("likely_target_column") or metadata.get("target_column")
    if metadata_target in frame.columns:
        return str(metadata_target)

    inferred = infer_columns(frame)
    if inferred.likely_target_column and inferred.likely_target_column in frame.columns:
        return inferred.likely_target_column
    return None


def resolve_target_column(
    frame: pd.DataFrame,
    target: str | None = None,
    metadata_path: str | Path = DEFAULT_INGESTION_METADATA_PATH,
    expected_target: str | None = DEFAULT_TARGET_COLUMN,
    strict: bool = True,
) -> str:
    """Resolve the training target, preferring the pinned column.

    Precedence:

    1. An explicit ``target`` always wins (this is the documented escape hatch).
    2. The pinned ``expected_target`` when it is present in the frame. If
       keyword inference points somewhere else, that is a schema change and
       raises :class:`TargetColumnMismatch` rather than silently retargeting.
    3. Keyword inference, for datasets that do not carry the pinned column.
    """
    if target:
        if target not in frame.columns:
            raise ValueError(f"Requested target column '{target}' is not present in the dataset.")
        return target

    inferred = infer_target_column(frame, metadata_path=metadata_path)

    if expected_target and expected_target in frame.columns:
        if strict and inferred is not None and inferred != expected_target:
            raise TargetColumnMismatch(
                f"Target inference selected '{inferred}' but the pinned target column is "
                f"'{expected_target}'. The dataset schema changed. Pass --target explicitly "
                "to override, or fix the column that is shadowing the pinned target."
            )
        return expected_target

    if inferred is not None:
        return inferred

    raise ValueError(
        f"Could not resolve a target column. Pinned target '{expected_target}' is absent and "
        "keyword inference found no candidate. Pass --target explicitly."
    )


def split_features_and_labels(
    frame: pd.DataFrame,
    target: str | None = None,
    metadata_path: str | Path = DEFAULT_INGESTION_METADATA_PATH,
    include_derived: bool = False,
    strict_target: bool = True,
) -> tuple[pd.DataFrame, pd.Series, str, list[str]]:
    """Split into features/labels, dropping the leaky derived columns by default."""
    target_column = resolve_target_column(
        frame,
        target=target,
        metadata_path=metadata_path,
        strict=strict_target,
    )
    labels = frame[target_column].copy()
    drop_columns = [target_column]
    excluded: list[str] = []
    if not include_derived:
        excluded = [column for column in LEAKY_DERIVED_FEATURES if column in frame.columns]
        drop_columns.extend(excluded)
    features = frame.drop(columns=drop_columns)
    return features, labels, target_column, excluded


def build_group_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Raw categorical columns (plus interactions) preserved for group splits.

    The feature matrix is one-hot encoded, so grouping cannot be recovered from
    it after the fact. This frame is written alongside it as ``groups.parquet``.
    """
    columns: dict[str, Any] = {}
    for column in RAW_CATEGORICAL_COLUMNS:
        if column in frame.columns:
            columns[column] = frame[column].astype(str)

    for left, right in GROUP_INTERACTIONS:
        if left in frame.columns and right in frame.columns:
            columns[f"{left}__x__{right}"] = frame[left].astype(str) + " | " + frame[right].astype(str)

    return pd.DataFrame(columns, index=frame.index)


def build_feature_artifacts(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    target: str | None = None,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    metadata_path: str | Path = DEFAULT_INGESTION_METADATA_PATH,
    include_derived: bool = False,
    strict_target: bool = True,
    verbose: bool = True,
) -> FeatureBuildResult:
    """Build the feature matrix, labels, group frame, and fitted preprocessor.

    ``include_derived=True`` re-admits :data:`LEAKY_DERIVED_FEATURES`. That
    configuration exists to quantify the leak in the ablation report; it must
    never be used for an artifact that gets served.
    """
    frame = load_processed_dataset(input_path)
    features, labels, target_column, excluded = split_features_and_labels(
        frame,
        target=target,
        metadata_path=metadata_path,
        include_derived=include_derived,
        strict_target=strict_target,
    )

    preprocessor = SecurityFeaturePreprocessor()
    matrix = preprocessor.fit_transform(features, labels)
    feature_names = preprocessor.get_feature_names_out()

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    feature_matrix_path = destination / "feature_matrix.parquet"
    labels_path = destination / "labels.parquet"
    groups_path = destination / "groups.parquet"
    feature_names_path = destination / "feature_names.json"
    pipeline_path = destination / "preprocessing_pipeline.joblib"
    feature_metadata_path = destination / "feature_metadata.json"

    feature_matrix = pd.DataFrame(matrix, columns=feature_names, index=frame.index)
    feature_matrix.to_parquet(feature_matrix_path, index=False)
    pd.DataFrame({target_column: labels}).to_parquet(labels_path, index=False)
    build_group_frame(frame).to_parquet(groups_path, index=False)
    feature_names_path.write_text(json.dumps(feature_names, indent=2), encoding="utf-8")
    joblib.dump(preprocessor, pipeline_path)

    schema_hash = feature_schema_sha256(feature_names)
    feature_metadata = {
        "input_path": str(Path(input_path)),
        "input_sha256": sha256_file(input_path),
        "target_column": target_column,
        "pinned_target_column": DEFAULT_TARGET_COLUMN,
        "include_derived": bool(include_derived),
        "leaky_derived_features": list(LEAKY_DERIVED_FEATURES),
        "excluded_leaky_features": excluded,
        "primary_feature_columns": list(PRIMARY_FEATURE_COLUMNS),
        "row_count": int(len(frame)),
        "feature_count": int(len(feature_names)),
        "feature_schema_sha256": schema_hash,
        "numeric_columns": preprocessor.numeric_columns_,
        "categorical_columns": preprocessor.categorical_columns_,
        "categorical_vocabulary_sizes": {
            column: len(values) for column, values in preprocessor.vocabulary().items()
        },
        "group_keys": [key for key in GROUP_KEYS if key in build_group_frame(frame).columns],
        "dropped_columns": [
            column for column, rule in preprocessor.column_policy_.items() if rule["action"] == "drop"
        ],
        "column_policy": preprocessor.column_policy_,
        "label_distribution": labels.value_counts(dropna=False).to_dict(),
    }
    feature_metadata_path.write_text(json.dumps(feature_metadata, indent=2, default=str), encoding="utf-8")

    result = FeatureBuildResult(
        target_column=target_column,
        row_count=len(frame),
        feature_count=len(feature_names),
        include_derived=bool(include_derived),
        excluded_leaky_features=excluded,
        feature_schema_sha256=schema_hash,
        feature_matrix_path=feature_matrix_path,
        labels_path=labels_path,
        groups_path=groups_path,
        feature_names_path=feature_names_path,
        pipeline_path=pipeline_path,
        metadata_path=feature_metadata_path,
    )
    if verbose:
        summary = asdict(result)
        for key, value in summary.items():
            if isinstance(value, Path):
                summary[key] = str(value)
        print(json.dumps(summary, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Build privacy-safe AgentShield feature artifacts.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--target", help="Explicit target column override.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_INGESTION_METADATA_PATH)
    parser.add_argument(
        "--include-derived",
        action="store_true",
        help=(
            "Re-admit the leaky derived columns "
            f"({', '.join(LEAKY_DERIVED_FEATURES)}). For the ablation report only - "
            "never for a served model."
        ),
    )
    args = parser.parse_args()

    build_feature_artifacts(
        input_path=args.input,
        target=args.target,
        output_dir=args.output_dir,
        metadata_path=args.metadata,
        include_derived=args.include_derived,
    )


if __name__ == "__main__":
    main()
