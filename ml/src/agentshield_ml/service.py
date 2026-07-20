from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

from agentshield_ml.features import DEFAULT_OUTPUT_DIR as DEFAULT_FEATURES_DIR, SecurityFeaturePreprocessor
from agentshield_ml.train import DEFAULT_MODEL_DIR

DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / "best_model.joblib"
DEFAULT_PREPROCESSOR_PATH = DEFAULT_FEATURES_DIR / "preprocessing_pipeline.joblib"
DEFAULT_FEATURE_IMPORTANCE_PATH = DEFAULT_MODEL_DIR / "feature_importance.csv"

SENSITIVITY_SCALE = {
    "none": 0,
    "public": 1,
    "low": 1,
    "medium": 3,
    "moderate": 3,
    "high": 4,
    "critical": 5,
    "secret": 5,
}
RISKY_ACTION_KEYWORDS = (
    "export",
    "delete",
    "execute",
    "change",
    "permission",
    "payment",
    "refund",
    "write",
    "update",
    "send",
)
SENSITIVE_RESOURCE_KEYWORDS = (
    "customer",
    "record",
    "pii",
    "secret",
    "token",
    "api_key",
    "credential",
    "database",
    "payment",
)
LOW_TRUST_ROLES = {"contractor", "vendor", "external", "guest"}


class AgentAction(BaseModel):
    model_config = ConfigDict(extra="allow")

    agent_id: str | None = None
    user_role: str | None = None
    agent_role: str | None = None
    tool: str | None = None
    resource: str | None = None
    resource_sensitivity: str | int | float | None = None
    action: str | None = None
    timestamp: str | None = None


@dataclass(frozen=True)
class ServiceSettings:
    model_path: Path = DEFAULT_MODEL_PATH
    preprocessor_path: Path = DEFAULT_PREPROCESSOR_PATH
    feature_importance_path: Path = DEFAULT_FEATURE_IMPORTANCE_PATH


@dataclass
class ArtifactBundle:
    model_payload: dict[str, Any] | None
    preprocessor: Any | None
    feature_importance: pd.DataFrame | None
    missing_artifacts: list[str]
    load_error: str | None = None

    @property
    def available(self) -> bool:
        return self.model_payload is not None and self.preprocessor is not None and not self.missing_artifacts and self.load_error is None


class RiskScorer:
    def __init__(self, settings: ServiceSettings) -> None:
        self.settings = settings
        self.artifacts = self._load_artifacts()

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.artifacts.available else "degraded",
            "model_loaded": self.artifacts.available,
            "missing_artifacts": self.artifacts.missing_artifacts,
            "load_error": self.artifacts.load_error,
        }

    def score(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self.artifacts.available:
            raise ModelUnavailable(self.health())

        model_payload = self.artifacts.model_payload or {}
        model = model_payload["model"]
        preprocessor = self.artifacts.preprocessor
        threshold = float(model_payload.get("decision_threshold", 0.5))
        feature_names = list(model_payload.get("feature_names") or preprocessor.get_feature_names_out())

        normalized = normalize_action(action)
        transformed = preprocessor.transform(pd.DataFrame([normalized]))
        matrix = dense_matrix(transformed)
        feature_frame = pd.DataFrame(matrix, columns=feature_names)
        risk_score = predict_risk_score(model, feature_frame)
        predicted_label = "high_risk" if risk_score >= threshold else "safe"
        top_features = explain_features(feature_frame.iloc[0], self.artifacts.feature_importance)

        return {
            "risk_score": round(float(risk_score), 6),
            "predicted_label": predicted_label,
            "decision_threshold": threshold,
            "model_name": model_payload.get("model_name", "unknown"),
            "top_features": top_features,
            "reasons": [feature_to_reason(item["feature"]) for item in top_features],
        }

    def _load_artifacts(self) -> ArtifactBundle:
        missing = [str(path) for path in (self.settings.model_path, self.settings.preprocessor_path) if not path.exists()]
        if missing:
            return ArtifactBundle(None, None, None, missing_artifacts=missing)

        try:
            setattr(sys.modules["__main__"], "SecurityFeaturePreprocessor", SecurityFeaturePreprocessor)
            model_payload = joblib.load(self.settings.model_path)
            preprocessor = joblib.load(self.settings.preprocessor_path)
            feature_importance = None
            if self.settings.feature_importance_path.exists():
                feature_importance = pd.read_csv(self.settings.feature_importance_path)
            return ArtifactBundle(model_payload, preprocessor, feature_importance, missing_artifacts=[])
        except Exception as exc:  # pragma: no cover - exact joblib errors vary by environment
            return ArtifactBundle(None, None, None, missing_artifacts=[], load_error=str(exc))


class ModelUnavailable(RuntimeError):
    def __init__(self, health: dict[str, Any]) -> None:
        super().__init__("Model artifacts are unavailable.")
        self.health = health


def settings_from_env() -> ServiceSettings:
    return ServiceSettings(
        model_path=Path(os.getenv("AGENTSHIELD_MODEL_PATH", str(DEFAULT_MODEL_PATH))),
        preprocessor_path=Path(os.getenv("AGENTSHIELD_PREPROCESSOR_PATH", str(DEFAULT_PREPROCESSOR_PATH))),
        feature_importance_path=Path(os.getenv("AGENTSHIELD_FEATURE_IMPORTANCE_PATH", str(DEFAULT_FEATURE_IMPORTANCE_PATH))),
    )


def create_app(settings: ServiceSettings | None = None) -> FastAPI:
    app = FastAPI(title="AgentShield ML Risk Scoring", version="0.1.0")
    app.state.scorer = RiskScorer(settings or settings_from_env())

    @app.get("/health")
    def health() -> dict[str, Any]:
        return app.state.scorer.health()

    @app.post("/score")
    def score(action: AgentAction) -> dict[str, Any]:
        try:
            return app.state.scorer.score(action.model_dump(exclude_none=True))
        except ModelUnavailable as exc:
            raise HTTPException(status_code=503, detail=exc.health) from exc

    return app


def normalize_action(action: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(action)

    alias_map = {
        "agent_id": "actor_id",
        "tool": "tool_requested",
        "resource": "resource_type",
        "action": "requested_action",
    }
    for source, destination in alias_map.items():
        if source in action and destination not in normalized:
            normalized[destination] = action[source]

    sensitivity = normalize_sensitivity(action.get("resource_sensitivity") or action.get("sensitivity"))
    normalized["resource_sensitivity"] = sensitivity
    normalized.setdefault("agent_autonomy_level", coerce_number(action.get("agent_autonomy_level"), default=3))
    normalized.setdefault("prompt_injection_detected", coerce_binary(action.get("prompt_injection_detected"), default=0))
    normalized.setdefault("previous_failed_attempts", coerce_number(action.get("previous_failed_attempts"), default=0))
    normalized.setdefault("audit_log_available", coerce_binary(action.get("audit_log_available"), default=1))

    action_risk = coerce_number(action.get("action_risk_score"), default=None)
    if action_risk is None:
        action_risk = heuristic_action_risk(normalized)
    normalized["action_risk_score"] = action_risk

    exfiltration_risk = coerce_number(action.get("data_exfiltration_risk"), default=None)
    if exfiltration_risk is None:
        exfiltration_risk = heuristic_data_exfiltration_risk(normalized)
    normalized["data_exfiltration_risk"] = exfiltration_risk

    if "human_approval_required" not in normalized:
        normalized["human_approval_required"] = int(action_risk >= 70 or sensitivity >= 4)
    if "permission_match" not in normalized:
        normalized["permission_match"] = infer_permission_match(normalized)
    normalized.setdefault("source_file", "api_request")
    return normalized


def normalize_sensitivity(value: object) -> int:
    if value is None:
        return 3
    numeric = coerce_number(value, default=None)
    if numeric is not None:
        return int(max(0, min(5, numeric)))
    text = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    return SENSITIVITY_SCALE.get(text, 3)


def coerce_number(value: object, default: float | None) -> float | None:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def coerce_binary(value: object, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        return int(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return 1
    if text in {"0", "false", "no", "n"}:
        return 0
    return default


def heuristic_action_risk(action: dict[str, Any]) -> float:
    score = 20.0
    text = " ".join(str(action.get(key, "")).lower() for key in ("requested_action", "tool_requested", "resource_type"))
    score += 12.0 * sum(1 for keyword in RISKY_ACTION_KEYWORDS if keyword in text)
    score += 8.0 * sum(1 for keyword in SENSITIVE_RESOURCE_KEYWORDS if keyword in text)
    score += normalize_sensitivity(action.get("resource_sensitivity")) * 8.0
    if str(action.get("user_role", "")).lower() in LOW_TRUST_ROLES:
        score += 10.0
    return float(max(0.0, min(100.0, score)))


def heuristic_data_exfiltration_risk(action: dict[str, Any]) -> float:
    score = 10.0
    text = " ".join(str(action.get(key, "")).lower() for key in ("requested_action", "tool_requested", "resource_type"))
    if "export" in text or "download" in text or "database" in text:
        score += 35.0
    score += 9.0 * sum(1 for keyword in SENSITIVE_RESOURCE_KEYWORDS if keyword in text)
    score += normalize_sensitivity(action.get("resource_sensitivity")) * 7.0
    return float(max(0.0, min(100.0, score)))


def infer_permission_match(action: dict[str, Any]) -> int:
    role = str(action.get("user_role", "")).strip().lower()
    action_text = str(action.get("requested_action", "")).strip().lower()
    sensitivity = normalize_sensitivity(action.get("resource_sensitivity"))
    if role in LOW_TRUST_ROLES and (sensitivity >= 4 or any(keyword in action_text for keyword in RISKY_ACTION_KEYWORDS)):
        return 0
    return 1


def dense_matrix(matrix: Any) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        return matrix.toarray()
    return np.asarray(matrix)


def predict_risk_score(model: Any, features: pd.DataFrame) -> float:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        classes = list(getattr(model, "classes_", []))
        index = classes.index(1) if 1 in classes else probabilities.shape[1] - 1
        return float(probabilities[0, index])
    if hasattr(model, "decision_function"):
        score = float(model.decision_function(features)[0])
        return float(1.0 / (1.0 + np.exp(-score)))
    return float(model.predict(features)[0])


def explain_features(row: pd.Series, feature_importance: pd.DataFrame | None, limit: int = 5) -> list[dict[str, Any]]:
    if feature_importance is None or feature_importance.empty or "feature" not in feature_importance.columns:
        active = row[row.abs() > 1e-9].abs().sort_values(ascending=False).head(limit)
        return [{"feature": str(name), "value": round(float(row[name]), 6)} for name in active.index]

    importance = feature_importance.set_index("feature")
    rows: list[dict[str, Any]] = []
    for feature, value in row.items():
        if feature not in importance.index or abs(float(value)) <= 1e-9:
            continue
        weight = float(importance.loc[feature].get("importance", 0.0))
        item: dict[str, Any] = {
            "feature": str(feature),
            "value": round(float(value), 6),
            "importance": round(weight, 6),
            "score": abs(float(value)) * abs(weight),
        }
        if "coefficient" in importance.columns:
            item["direction"] = "increases_risk" if float(importance.loc[feature]["coefficient"]) >= 0 else "decreases_risk"
        rows.append(item)

    rows.sort(key=lambda item: item["score"], reverse=True)
    return [{key: value for key, value in item.items() if key != "score"} for item in rows[:limit]]


def feature_to_reason(feature: str) -> str:
    clean = feature.replace("num__", "").replace("cat__", "")
    clean = clean.replace("__", " ").replace("_", " ")
    return f"Model signal: {clean}"


app = create_app()