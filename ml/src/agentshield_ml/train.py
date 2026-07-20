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
from sklearn.model_selection import train_test_split

from agentshield_ml.features import (
    DEFAULT_OUTPUT_DIR as DEFAULT_FEATURES_DIR,
    build_training_pipeline,
    split_features_and_target,
    training_frame,
)
from agentshield_ml.ingest import load_training_records
from agentshield_ml.schemas import TrainingRecord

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
class TrainingResult:
    best_model_name: str
    decision_threshold: float
    model_path: Path
    metrics_path: Path
    confusion_matrix_path: Path
    feature_importance_path: Path | None


def build_estimator(prefer_xgboost: bool = True, random_state: int = 42) -> Any:
    """Compatibility estimator used by the starter training helper."""
    if prefer_xgboost:
        xgb = build_xgboost_classifier(random_state=random_state)
        if xgb is not None:
            return xgb
        return RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
        )

    return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)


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
        models["random_forest_classifier"] = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=1,
        )
    return models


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


def load_feature_artifacts(features_dir: str | Path = DEFAULT_FEATURES_DIR) -> tuple[pd.DataFrame, pd.Series, list[str], dict[str, Any]]:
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

    mapping = {
        str(label): int(classify_label_value(label))
        for label in unique_values
    }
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

    return max(model_metrics, key=score)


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


def train_risk_models(
    features_dir: str | Path = DEFAULT_FEATURES_DIR,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    random_state: int = 42,
) -> TrainingResult:
    features, raw_labels, feature_names, feature_metadata = load_feature_artifacts(features_dir)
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

    joblib.dump(
        {
            "model": best_model,
            "model_name": best_model_name,
            "decision_threshold": best_threshold,
            "feature_names": feature_names,
            "label_mapping": label_mapping,
            "positive_class": "high_risk",
        },
        model_path,
    )

    confusion = confusion_matrix_frame(split.y_test, best_test_probabilities, best_threshold)
    confusion.to_csv(confusion_matrix_path)

    importance = feature_importance_frame(best_model, feature_names)
    saved_importance_path: Path | None = None
    if importance is not None:
        importance.to_csv(feature_importance_path, index=False)
        saved_importance_path = feature_importance_path

    metrics = {
        "objective": "maximize high-risk precision on validation split; report high-risk recall on every split",
        "best_model": best_model_name,
        "decision_threshold": best_threshold,
        "feature_count": int(features.shape[1]),
        "row_count": int(features.shape[0]),
        "target_column": feature_metadata.get("target_column", raw_labels.name),
        "label_distribution": {str(label): int(count) for label, count in raw_labels.value_counts(dropna=False).items()},
        "high_risk_label_mapping": label_mapping,
        "split_sizes": {
            "train": int(len(split.y_train)),
            "validation": int(len(split.y_validation)),
            "test": int(len(split.y_test)),
        },
        "models": all_metrics,
        "test_confusion_matrix": confusion.to_dict(),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    result = TrainingResult(
        best_model_name=best_model_name,
        decision_threshold=best_threshold,
        model_path=model_path,
        metrics_path=metrics_path,
        confusion_matrix_path=confusion_matrix_path,
        feature_importance_path=saved_importance_path,
    )
    summary = asdict(result)
    for key in ("model_path", "metrics_path", "confusion_matrix_path", "feature_importance_path"):
        if summary[key] is not None:
            summary[key] = str(summary[key])
    print(json.dumps(summary, indent=2))
    return result


# Compatibility helpers for earlier scaffold tests and direct demo training.
def train_model(records: list[TrainingRecord] | None = None, prefer_xgboost: bool = True) -> Any:
    frame = training_frame(records)
    features, target = split_features_and_target(frame)
    pipeline = build_training_pipeline(build_estimator(prefer_xgboost=prefer_xgboost))
    return pipeline.fit(features, target)


def train_from_path(path: str | Path, prefer_xgboost: bool = True) -> Any:
    return train_model(load_training_records(path), prefer_xgboost=prefer_xgboost)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AgentShield high-risk action classifiers.")
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    train_risk_models(features_dir=args.features_dir, model_dir=args.model_dir, random_state=args.random_state)


if __name__ == "__main__":
    main()