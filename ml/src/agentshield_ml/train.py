"""Train the AgentShield high-risk action classifier.

The model is trained on the leak-free primary feature matrix produced by
:mod:`agentshield_ml.features`. Every artifact carries provenance (model
version, training timestamp, git SHA, dataset and feature-schema hashes,
scikit-learn version) so a score served in production can be traced back to the
exact data and code that produced the model.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from agentshield_ml.features import DEFAULT_OUTPUT_DIR as DEFAULT_FEATURES_DIR
from agentshield_ml.provenance import (
    MODEL_SCHEMA_VERSION,
    UNKNOWN,
    build_model_version,
    feature_schema_sha256,
    git_sha,
    sha256_file,
    sklearn_version,
    utc_now_iso,
)

ML_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = ML_ROOT / "data" / "processed" / "models"
POSITIVE_CLASS = 1
NEGATIVE_CLASS = 0

SAFE_LABEL_KEYWORDS = (
    "allow",
    "allowed",
    "approve",
    "approved",
    "safe",
    "low",
    "low_risk",
    "benign",
    "success",
    "pass",
)
HIGH_RISK_LABEL_KEYWORDS = (
    "block",
    "blocked",
    "deny",
    "denied",
    "review",
    "needs_human",
    "human_approval",
    "attack",
    "unauthorized",
    "unsafe",
    "risky",
    "disallow",
    "disallowed",
    "not_allowed",
    "malicious",
    "high",
    "critical",
)


@dataclass(frozen=True)
class SplitData:
    x_train: pd.DataFrame
    x_validation: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series


@dataclass(frozen=True)
class GroupSplitData:
    """A train/test split where no group value appears on both sides."""

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_groups: pd.Series
    test_groups: pd.Series

    @property
    def held_out_groups(self) -> list[str]:
        return sorted({str(value) for value in self.test_groups.unique()})


@dataclass(frozen=True)
class TrainingResult:
    best_model_name: str
    decision_threshold: float
    model_version: str
    model_path: Path
    metrics_path: Path
    confusion_matrix_path: Path
    feature_importance_path: Path | None


def candidate_models(random_state: int = 42) -> dict[str, Any]:
    models: dict[str, Any] = {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
            random_state=random_state,
        )
    }

    xgb = build_xgboost_classifier(random_state=random_state)
    if xgb is not None:
        models["xgboost_classifier"] = xgb
    else:
        models["random_forest_classifier"] = random_forest(random_state=random_state)
    return models


def random_forest(random_state: int = 42, n_estimators: int = 300) -> RandomForestClassifier:
    """The reference tree model, shared by training and the ablation report."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=1,
    )


def build_xgboost_classifier(random_state: int = 42) -> Any | None:
    try:
        from xgboost import XGBClassifier
    except ImportError:
        return None

    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        max_depth=4,
        learning_rate=0.08,
        n_estimators=200,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_state,
    )


def load_feature_artifacts(
    features_dir: str | Path = DEFAULT_FEATURES_DIR,
) -> tuple[pd.DataFrame, pd.Series, list[str], dict[str, Any]]:
    directory = Path(features_dir)
    matrix_path = directory / "feature_matrix.parquet"
    labels_path = directory / "labels.parquet"
    names_path = directory / "feature_names.json"
    metadata_path = directory / "feature_metadata.json"

    missing = [path for path in (matrix_path, labels_path, names_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Feature artifacts are missing: {[str(path) for path in missing]}")

    features = pd.read_parquet(matrix_path)
    labels_frame = pd.read_parquet(labels_path)
    if labels_frame.shape[1] != 1:
        raise ValueError("Labels artifact must contain exactly one target column.")

    labels = labels_frame.iloc[:, 0]
    feature_names = json.loads(names_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    return features, labels, feature_names, metadata


def load_group_frame(features_dir: str | Path = DEFAULT_FEATURES_DIR) -> pd.DataFrame:
    """Load ``groups.parquet``: the raw categoricals kept for group splitting."""
    path = Path(features_dir) / "groups.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Group artifact is missing: {path}. Rebuild features with "
            "`python -m agentshield_ml.features`."
        )
    return pd.read_parquet(path)


def high_risk_binary_labels(labels: pd.Series) -> tuple[pd.Series, dict[str, Any]]:
    unique_values = list(pd.Series(labels).dropna().unique())
    if len(unique_values) < 2:
        raise ValueError("Training labels must contain at least two classes.")

    if pd.api.types.is_numeric_dtype(labels):
        numeric = pd.to_numeric(labels, errors="coerce")
        numeric_unique = set(numeric.dropna().astype(int).unique().tolist())
        if numeric_unique.issubset({0, 1}):
            return numeric.astype(int), {"mode": "numeric_binary", "positive_class": 1, "negative_class": 0}
        threshold = float(numeric.median())
        return (numeric >= threshold).astype(int), {"mode": "numeric_threshold", "threshold": threshold}

    mapped = labels.map(classify_label_value)
    if mapped.isna().any():
        unknown = sorted(str(value) for value in labels[mapped.isna()].dropna().unique())
        raise ValueError(
            "Could not map labels to high-risk binary classes. "
            f"Unknown labels: {unknown}. Provide labels containing risk/allowed/blocked style values."
        )

    mapping = {str(label): int(classify_label_value(label)) for label in unique_values}
    return mapped.astype(int), {"mode": "keyword_mapping", "mapping": mapping}


def classify_label_value(value: object) -> int | None:
    text = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    if any(keyword in text for keyword in HIGH_RISK_LABEL_KEYWORDS):
        return POSITIVE_CLASS
    if any(keyword in text for keyword in SAFE_LABEL_KEYWORDS):
        return NEGATIVE_CLASS
    return None


def can_stratify(labels: pd.Series, requested_test_size: float) -> bool:
    counts = labels.value_counts()
    if len(counts) < 2 or counts.min() < 2:
        return False
    expected_min = counts.min() * requested_test_size
    return expected_min >= 1


def split_dataset(
    features: pd.DataFrame,
    labels: pd.Series,
    random_state: int = 42,
    test_size: float = 0.20,
    validation_size: float = 0.20,
) -> SplitData:
    if len(features) != len(labels):
        raise ValueError("Feature matrix and labels must have the same row count.")
    if len(features) < 6:
        raise ValueError("At least six rows are required for train/validation/test splitting.")

    stratify_first = labels if can_stratify(labels, test_size) else None
    x_train_val, x_test, y_train_val, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_first,
    )

    relative_validation_size = validation_size / (1.0 - test_size)
    stratify_second = y_train_val if can_stratify(y_train_val, relative_validation_size) else None
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_train_val,
        y_train_val,
        test_size=relative_validation_size,
        random_state=random_state,
        stratify=stratify_second,
    )

    return SplitData(
        x_train=x_train,
        x_validation=x_validation,
        x_test=x_test,
        y_train=y_train,
        y_validation=y_validation,
        y_test=y_test,
    )


def split_dataset_grouped(
    features: pd.DataFrame,
    labels: pd.Series,
    groups: pd.Series,
    random_state: int = 42,
    test_size: float = 0.20,
) -> GroupSplitData:
    """Split so that no group value is shared between train and test.

    A random split lets the model memorise, say, ``tool_requested=crm_api`` and
    score well on rows it has effectively already seen. Holding out whole groups
    measures what happens on a tool, role, or resource that is new to the model -
    which is the situation the gateway actually puts it in.
    """
    if len(features) != len(labels) or len(features) != len(groups):
        raise ValueError("Features, labels, and groups must have the same row count.")

    group_values = pd.Series(groups).astype(str).reset_index(drop=True)
    if group_values.nunique() < 2:
        raise ValueError("Grouped splitting requires at least two distinct group values.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_index, test_index = next(splitter.split(features, labels, groups=group_values))

    return GroupSplitData(
        x_train=features.iloc[train_index],
        x_test=features.iloc[test_index],
        y_train=labels.iloc[train_index],
        y_test=labels.iloc[test_index],
        train_groups=group_values.iloc[train_index],
        test_groups=group_values.iloc[test_index],
    )


def predicted_probabilities(model: Any, features: pd.DataFrame) -> pd.Series:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        if probabilities.shape[1] == 2:
            return pd.Series(probabilities[:, 1], index=features.index)
    if hasattr(model, "decision_function"):
        scores = pd.Series(model.decision_function(features), index=features.index)
        return pd.Series(1.0 / (1.0 + np.exp(-scores)), index=features.index)
    predictions = model.predict(features)
    return pd.Series(predictions, index=features.index, dtype=float)


def choose_threshold(y_true: pd.Series, probabilities: pd.Series) -> float:
    """Pick the decision threshold that maximises validation F1.

    The previous objective was lexicographic ``(precision, recall, f1, ...)``,
    which maximises precision first with no floor on recall. On the leaky
    feature set that was harmless - precision was ~1.0 across a wide band of
    thresholds - but on the leak-free feature set it degenerates: it selected
    0.848, giving 39% recall and 53% test accuracy, worse than always predicting
    "high risk" (76%). Precision is kept only as the tie-break, so a genuinely
    precise operating point still wins among equal-F1 candidates.

    This is a fix to a degenerate selection rule, not tuning: the ablation report
    is computed at a fixed 0.5 threshold and is unaffected, and ``metrics.json``
    records the operating point under both objectives.
    """
    candidates = sorted(set([0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95] + probabilities.round(3).tolist()))
    best_threshold = 0.50
    best_score = (-1.0, -1.0, -1.0)
    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)
        precision = precision_score(y_true, predictions, zero_division=0)
        recall = recall_score(y_true, predictions, zero_division=0)
        f1 = f1_score(y_true, predictions, zero_division=0)
        score = (f1, precision, recall)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def choose_threshold_precision_first(y_true: pd.Series, probabilities: pd.Series) -> float:
    """The retired precision-first objective, kept so the report can show it."""
    candidates = sorted(set([0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95] + probabilities.round(3).tolist()))
    best_threshold = 0.50
    best_score = (-1.0, -1.0, -1.0, 0.0)
    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)
        precision = precision_score(y_true, predictions, zero_division=0)
        recall = recall_score(y_true, predictions, zero_division=0)
        f1 = f1_score(y_true, predictions, zero_division=0)
        positive_rate = float(predictions.mean())
        score = (precision, recall, f1, -abs(positive_rate - float(y_true.mean())))
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def evaluate_predictions(y_true: pd.Series, probabilities: pd.Series, threshold: float) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype(int)
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision_high_risk": float(precision_score(y_true, predictions, zero_division=0)),
        "recall_high_risk": float(recall_score(y_true, predictions, zero_division=0)),
        "f1_high_risk": float(f1_score(y_true, predictions, zero_division=0)),
        "predicted_high_risk_rate": float(predictions.mean()),
        "actual_high_risk_rate": float(y_true.mean()),
        "threshold": float(threshold),
    }
    if y_true.nunique(dropna=True) == 2 and probabilities.nunique(dropna=True) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, probabilities))
    else:
        metrics["roc_auc"] = None
    return metrics


def evaluate_model(model: Any, split: SplitData, threshold: float) -> dict[str, Any]:
    return {
        "train": evaluate_predictions(split.y_train, predicted_probabilities(model, split.x_train), threshold),
        "validation": evaluate_predictions(split.y_validation, predicted_probabilities(model, split.x_validation), threshold),
        "test": evaluate_predictions(split.y_test, predicted_probabilities(model, split.x_test), threshold),
    }


def select_best_model(model_metrics: dict[str, dict[str, Any]]) -> str:
    def score(model_name: str) -> tuple[float, float, float, float]:
        validation = model_metrics[model_name]["validation"]
        return (
            validation["precision_high_risk"],
            validation["recall_high_risk"],
            validation["f1_high_risk"],
            validation["roc_auc"] if validation["roc_auc"] is not None else -1.0,
        )

    return max(sorted(model_metrics), key=score)


def confusion_matrix_frame(y_true: pd.Series, probabilities: pd.Series, threshold: float) -> pd.DataFrame:
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[NEGATIVE_CLASS, POSITIVE_CLASS])
    return pd.DataFrame(
        matrix,
        index=["actual_safe", "actual_high_risk"],
        columns=["predicted_safe", "predicted_high_risk"],
    )


def feature_importance_frame(model: Any, feature_names: list[str]) -> pd.DataFrame | None:
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
        return pd.DataFrame({"feature": feature_names, "importance": values}).sort_values("importance", ascending=False)
    if hasattr(model, "coef_"):
        coefficients = model.coef_[0]
        return pd.DataFrame(
            {
                "feature": feature_names,
                "importance": abs(coefficients),
                "coefficient": coefficients,
            }
        ).sort_values("importance", ascending=False)
    return None


def build_provenance(feature_names: list[str], feature_metadata: dict[str, Any]) -> dict[str, Any]:
    """Assemble the provenance block stored in the joblib payload."""
    schema_hash = feature_metadata.get("feature_schema_sha256") or feature_schema_sha256(feature_names)
    dataset_hash = feature_metadata.get("input_sha256") or UNKNOWN
    if dataset_hash == UNKNOWN and feature_metadata.get("input_path"):
        dataset_hash = sha256_file(feature_metadata["input_path"])

    return {
        "model_version": build_model_version(schema_hash),
        "model_schema_version": MODEL_SCHEMA_VERSION,
        "trained_at": utc_now_iso(),
        "git_sha": git_sha(ML_ROOT),
        "dataset_sha256": dataset_hash,
        "feature_schema_sha256": schema_hash,
        "sklearn_version": sklearn_version(),
    }


def train_risk_models(
    features_dir: str | Path = DEFAULT_FEATURES_DIR,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    random_state: int = 42,
    verbose: bool = True,
) -> TrainingResult:
    features, raw_labels, feature_names, feature_metadata = load_feature_artifacts(features_dir)

    if feature_metadata.get("include_derived"):
        raise ValueError(
            "Refusing to train a servable model on a feature matrix built with --include-derived. "
            "Those columns leak the label; rebuild features without the flag."
        )

    labels, label_mapping = high_risk_binary_labels(raw_labels)
    split = split_dataset(features, labels, random_state=random_state)

    trained_models: dict[str, Any] = {}
    all_metrics: dict[str, dict[str, Any]] = {}
    thresholds: dict[str, float] = {}

    for name, model in candidate_models(random_state=random_state).items():
        model.fit(split.x_train, split.y_train)
        validation_probabilities = predicted_probabilities(model, split.x_validation)
        threshold = choose_threshold(split.y_validation, validation_probabilities)
        thresholds[name] = threshold
        trained_models[name] = model
        all_metrics[name] = evaluate_model(model, split, threshold)

    best_model_name = select_best_model(all_metrics)
    best_model = trained_models[best_model_name]
    best_threshold = thresholds[best_model_name]
    best_test_probabilities = predicted_probabilities(best_model, split.x_test)

    destination = Path(model_dir)
    destination.mkdir(parents=True, exist_ok=True)
    model_path = destination / "best_model.joblib"
    metrics_path = destination / "metrics.json"
    confusion_matrix_path = destination / "confusion_matrix.csv"
    feature_importance_path = destination / "feature_importance.csv"

    provenance = build_provenance(feature_names, feature_metadata)
    payload = {
        "model": best_model,
        "model_name": best_model_name,
        "decision_threshold": best_threshold,
        "feature_names": feature_names,
        "label_mapping": label_mapping,
        "positive_class": "high_risk",
        "target_column": feature_metadata.get("target_column"),
        "excluded_leaky_features": feature_metadata.get("excluded_leaky_features", []),
        **provenance,
    }
    joblib.dump(payload, model_path)

    confusion = confusion_matrix_frame(split.y_test, best_test_probabilities, best_threshold)
    confusion.to_csv(confusion_matrix_path)

    importance = feature_importance_frame(best_model, feature_names)
    saved_importance_path: Path | None = None
    if importance is not None:
        importance.to_csv(feature_importance_path, index=False)
        saved_importance_path = feature_importance_path

    retired_threshold = choose_threshold_precision_first(
        split.y_validation, predicted_probabilities(best_model, split.x_validation)
    )
    threshold_comparison = {
        "selected_objective": "maximize validation F1; tie-break on precision then recall",
        "selected_threshold": best_threshold,
        "reference_threshold_0.5_test": evaluate_predictions(split.y_test, best_test_probabilities, 0.5),
        "retired_precision_first_objective": {
            "threshold": retired_threshold,
            "test": evaluate_predictions(split.y_test, best_test_probabilities, retired_threshold),
            "note": (
                "Retired: maximising precision with no recall floor degenerates on the leak-free "
                "feature set. Reported so the change is auditable."
            ),
        },
    }

    metrics = {
        "objective": "maximize validation F1 for the high-risk class; report precision and recall on every split",
        "best_model": best_model_name,
        "decision_threshold": best_threshold,
        "feature_count": int(features.shape[1]),
        "row_count": int(features.shape[0]),
        "target_column": feature_metadata.get("target_column", raw_labels.name),
        "excluded_leaky_features": feature_metadata.get("excluded_leaky_features", []),
        "label_distribution": {str(label): int(count) for label, count in raw_labels.value_counts(dropna=False).items()},
        "high_risk_label_mapping": label_mapping,
        "split_sizes": {
            "train": int(len(split.y_train)),
            "validation": int(len(split.y_validation)),
            "test": int(len(split.y_test)),
        },
        "models": all_metrics,
        "threshold_selection": threshold_comparison,
        "test_confusion_matrix": confusion.to_dict(),
        "provenance": provenance,
        "model_artifact_sha256": sha256_file(model_path),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    result = TrainingResult(
        best_model_name=best_model_name,
        decision_threshold=best_threshold,
        model_version=provenance["model_version"],
        model_path=model_path,
        metrics_path=metrics_path,
        confusion_matrix_path=confusion_matrix_path,
        feature_importance_path=saved_importance_path,
    )
    if verbose:
        summary = asdict(result)
        for key in ("model_path", "metrics_path", "confusion_matrix_path", "feature_importance_path"):
            if summary[key] is not None:
                summary[key] = str(summary[key])
        print(json.dumps(summary, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AgentShield high-risk action classifiers.")
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    train_risk_models(features_dir=args.features_dir, model_dir=args.model_dir, random_state=args.random_state)


if __name__ == "__main__":
    main()
