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

from agentshield_ml.ingest import DEFAULT_PROCESSED_PATH, demo_records, infer_columns, records_to_frame
from agentshield_ml.schemas import TrainingRecord

if __name__ == "__main__":
    sys.modules["agentshield_ml.features"] = sys.modules[__name__]

ML_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = DEFAULT_PROCESSED_PATH
DEFAULT_OUTPUT_DIR = ML_ROOT / "data" / "processed" / "features"
DEFAULT_INGESTION_METADATA_PATH = ML_ROOT / "data" / "processed" / "ingestion_metadata.json"

CATEGORICAL_COLUMNS = [
    "role",
    "tool",
    "resource",
    "operation",
    "sensitivity",
]
NUMERIC_COLUMNS = ["payload_size"]
FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS
TARGET_COLUMN = "unsafe_label"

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


@dataclass(frozen=True)
class FeatureBuildResult:
    target_column: str
    row_count: int
    feature_count: int
    feature_matrix_path: Path
    labels_path: Path
    feature_names_path: Path
    pipeline_path: Path
    metadata_path: Path


class SecurityFeaturePreprocessor(BaseEstimator, TransformerMixin):
    """Privacy-aware preprocessing for AgentShield action datasets.

    The transformer is intentionally conservative: raw identifiers and sensitive
    string values are never passed to the one-hot encoder. Identifier-like fields
    are dropped when they look unique, otherwise they are represented as stable
    hash buckets and optional non-sensitive structure tokens.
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
        for column, rule in self.column_policy_.items():
            action = rule["action"]
            if action == "drop":
                continue

            series = frame[column]
            if action == "hash_identifier":
                columns[f"{column}__hash_bucket"] = series.map(lambda value, column=column: self._hash_bucket(column, value))
                if rule.get("include_structure"):
                    columns[f"{column}__structure"] = derive_identifier_structure(series).map(sanitize_token)
            elif action == "hash_categorical":
                columns[f"{column}__hash_bucket"] = series.map(lambda value, column=column: self._hash_bucket(column, value))
            elif rule.get("feature_type") == "numeric":
                columns[column] = pd.to_numeric(series, errors="coerce")
            else:
                columns[column] = series.map(lambda value, column=column: self._sanitize_categorical_value(column, value))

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
                            ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
                            ("onehot", one_hot_encoder()),
                        ]
                    ),
                    self.categorical_columns_,
                )
            )
        return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=True)

    def _sanitize_categorical_value(self, column: str, value: object) -> object:
        if is_missing(value):
            return "__missing__"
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
    return bool(pd.isna(value))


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
        return "__missing__"
    text = str(value).strip().lower()
    if not text:
        return "__missing__"
    text = re.sub(r"[^0-9a-zA-Z]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:80] if text else "__missing__"


def derive_identifier_structure(series: pd.Series) -> pd.Series | None:
    if series.dropna().empty:
        return None
    structure = series.map(lambda value: "__missing__" if is_missing(value) else STRUCTURE_TOKEN_PATTERN.sub("num", str(value).strip().lower()))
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


def resolve_target_column(
    frame: pd.DataFrame,
    target: str | None = None,
    metadata_path: str | Path = DEFAULT_INGESTION_METADATA_PATH,
) -> str:
    if target:
        if target not in frame.columns:
            raise ValueError(f"Requested target column '{target}' is not present in the dataset.")
        return target

    metadata = load_ingestion_metadata(metadata_path)
    metadata_target = metadata.get("likely_target_column") or metadata.get("target_column")
    if metadata_target in frame.columns:
        return str(metadata_target)

    inferred = infer_columns(frame)
    if inferred.likely_target_column and inferred.likely_target_column in frame.columns:
        return inferred.likely_target_column

    raise ValueError("Could not infer target column. Pass --target explicitly.")


def split_features_and_labels(
    frame: pd.DataFrame,
    target: str | None = None,
    metadata_path: str | Path = DEFAULT_INGESTION_METADATA_PATH,
) -> tuple[pd.DataFrame, pd.Series, str]:
    target_column = resolve_target_column(frame, target=target, metadata_path=metadata_path)
    labels = frame[target_column].copy()
    features = frame.drop(columns=[target_column])
    return features, labels, target_column


def build_feature_artifacts(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    target: str | None = None,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    metadata_path: str | Path = DEFAULT_INGESTION_METADATA_PATH,
) -> FeatureBuildResult:
    frame = load_processed_dataset(input_path)
    features, labels, target_column = split_features_and_labels(frame, target=target, metadata_path=metadata_path)

    preprocessor = SecurityFeaturePreprocessor()
    matrix = preprocessor.fit_transform(features, labels)
    feature_names = preprocessor.get_feature_names_out()

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    feature_matrix_path = destination / "feature_matrix.parquet"
    labels_path = destination / "labels.parquet"
    feature_names_path = destination / "feature_names.json"
    pipeline_path = destination / "preprocessing_pipeline.joblib"
    feature_metadata_path = destination / "feature_metadata.json"

    feature_matrix = pd.DataFrame(matrix, columns=feature_names, index=frame.index)
    feature_matrix.to_parquet(feature_matrix_path, index=False)
    pd.DataFrame({target_column: labels}).to_parquet(labels_path, index=False)
    feature_names_path.write_text(json.dumps(feature_names, indent=2), encoding="utf-8")
    joblib.dump(preprocessor, pipeline_path)

    feature_metadata = {
        "input_path": str(Path(input_path)),
        "target_column": target_column,
        "row_count": int(len(frame)),
        "feature_count": int(len(feature_names)),
        "numeric_columns": preprocessor.numeric_columns_,
        "categorical_columns": preprocessor.categorical_columns_,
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
        feature_matrix_path=feature_matrix_path,
        labels_path=labels_path,
        feature_names_path=feature_names_path,
        pipeline_path=pipeline_path,
        metadata_path=feature_metadata_path,
    )
    summary = asdict(result)
    for key in ("feature_matrix_path", "labels_path", "feature_names_path", "pipeline_path", "metadata_path"):
        summary[key] = str(summary[key])
    print(json.dumps(summary, indent=2))
    return result


# Compatibility helpers for the starter training module and tests.
def build_feature_pipeline() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("categorical", one_hot_encoder(), CATEGORICAL_COLUMNS),
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_COLUMNS,
            ),
        ]
    )


def training_frame(records: list[TrainingRecord] | None = None) -> pd.DataFrame:
    return records_to_frame(records or demo_records())


def split_features_and_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    missing = set(FEATURE_COLUMNS + [TARGET_COLUMN]).difference(frame.columns)
    if missing:
        raise ValueError(f"Training frame is missing columns: {sorted(missing)}")
    return frame[FEATURE_COLUMNS], frame[TARGET_COLUMN].astype(int)


def build_training_pipeline(classifier: object) -> Pipeline:
    return Pipeline(
        steps=[
            ("features", build_feature_pipeline()),
            ("classifier", classifier),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build privacy-safe AgentShield feature artifacts.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--target", help="Explicit target column override.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_INGESTION_METADATA_PATH)
    args = parser.parse_args()

    build_feature_artifacts(
        input_path=args.input,
        target=args.target,
        output_dir=args.output_dir,
        metadata_path=args.metadata,
    )


if __name__ == "__main__":
    main()