from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

from agentshield_ml.features import FEATURE_COLUMNS, TARGET_COLUMN


def evaluate_model(model: Any, frame: pd.DataFrame) -> dict[str, float | None]:
    y_true = frame[TARGET_COLUMN].astype(int)
    y_pred = model.predict(frame[FEATURE_COLUMNS])
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )

    roc_auc: float | None = None
    if hasattr(model, "predict_proba") and y_true.nunique() > 1:
        probabilities = model.predict_proba(frame[FEATURE_COLUMNS])[:, 1]
        roc_auc = float(roc_auc_score(y_true, probabilities))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": roc_auc,
    }
