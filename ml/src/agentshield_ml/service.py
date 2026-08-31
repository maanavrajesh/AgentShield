"""FastAPI risk-scoring service.

Three things changed after the ML review, and they are the reason this file
looks the way it does:

1. **No fabricated features.** ``normalize_action`` used to invent
   ``action_risk_score``, ``data_exfiltration_risk``, ``human_approval_required``
   and ``permission_match`` from keyword counts. Because none of the gateway's
   vocabulary was in the training data, every one-hot column was zero and those
   four fabricated numbers *were* the production score - the model itself was
   inert. Those heuristics now live in :mod:`agentshield_ml.baselines`, off the
   serving path, and the model no longer consumes the columns at all.
2. **Out-of-vocabulary reporting.** ``handle_unknown="ignore"`` turns an unseen
   category into a silent row of zeros. ``/score`` now reports which categorical
   inputs the model has never seen and what fraction that is, so the gateway can
   refuse to trust a score for an action outside the training distribution.
3. **Honest attribution.** TreeSHAP is used when ``shap`` is importable.
   Otherwise the response says so: ``global_importance_x_active_value`` is a
   ranking of globally important features that happen to be active, not a
   per-action explanation.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from agentshield_ml.features import DEFAULT_OUTPUT_DIR as DEFAULT_FEATURES_DIR, SecurityFeaturePreprocessor
from agentshield_ml.provenance import (
    UNKNOWN,
    VERSION_INCOMPATIBLE,
    VERSION_UNKNOWN,
    compare_sklearn_versions,
    sha256_file,
    sklearn_version,
)
from agentshield_ml.schemas import AgentAction, ScoredAction, ServiceHealth
from agentshield_ml.train import DEFAULT_MODEL_DIR

DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / "best_model.joblib"
DEFAULT_PREPROCESSOR_PATH = DEFAULT_FEATURES_DIR / "preprocessing_pipeline.joblib"
DEFAULT_FEATURE_IMPORTANCE_PATH = DEFAULT_MODEL_DIR / "feature_importance.csv"

TREESHAP_METHOD = "treeshap"
FALLBACK_METHOD = "global_importance_x_active_value"
ACTIVE_VALUE_EPSILON = 1e-9

#: Text sensitivity levels mapped onto the dataset's 1-5 integer scale. Kept
#: because callers legitimately send words; unlike the retired heuristics this
#: only coerces an input the model was trained on.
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
DEFAULT_SENSITIVITY = 3
DEFAULT_AUTONOMY_LEVEL = 3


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
    model_artifact_sha256: str = UNKNOWN
    explainer: Any | None = None
    attribution_method: str = FALLBACK_METHOD
    feature_labels: dict[str, tuple[str, str | None]] = field(default_factory=dict)
    sklearn_version_status: str = VERSION_UNKNOWN
    sklearn_version_message: str | None = None

    @property
    def available(self) -> bool:
        """Whether the service may score.

        A scikit-learn minor-version mismatch counts as unavailable, not as a
        warning: the estimator may have been reconstructed incorrectly, and a
        silently wrong risk score is worse than no score at all.
        """
        return (
            self.model_payload is not None
            and self.preprocessor is not None
            and not self.missing_artifacts
            and self.load_error is None
            and self.sklearn_version_status != VERSION_INCOMPATIBLE
        )


class ModelUnavailable(RuntimeError):
    def __init__(self, health: dict[str, Any]) -> None:
        super().__init__("Model artifacts are unavailable.")
        self.health = health


class RiskScorer:
    def __init__(self, settings: ServiceSettings) -> None:
        self.settings = settings
        self.artifacts = self._load_artifacts()

    def health(self) -> dict[str, Any]:
        payload = self.artifacts.model_payload or {}
        health = ServiceHealth(
            status="ok" if self.artifacts.available else "degraded",
            model_loaded=self.artifacts.available,
            missing_artifacts=self.artifacts.missing_artifacts,
            load_error=self.artifacts.load_error,
            model_version=payload.get("model_version"),
            model_artifact_sha256=self.artifacts.model_artifact_sha256,
            model_name=payload.get("model_name"),
            trained_at=payload.get("trained_at"),
            git_sha=payload.get("git_sha"),
            dataset_sha256=payload.get("dataset_sha256"),
            feature_schema_sha256=payload.get("feature_schema_sha256"),
            sklearn_version=payload.get("sklearn_version"),
            runtime_sklearn_version=sklearn_version(),
            sklearn_version_status=self.artifacts.sklearn_version_status,
            sklearn_version_message=self.artifacts.sklearn_version_message,
            attribution_method=self.artifacts.attribution_method,
            excluded_leaky_features=list(payload.get("excluded_leaky_features") or []),
        )
        return health.model_dump()

    def score(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self.artifacts.available:
            raise ModelUnavailable(self.health())

        model_payload = self.artifacts.model_payload or {}
        model = model_payload["model"]
        preprocessor = self.artifacts.preprocessor
        threshold = float(model_payload.get("decision_threshold", 0.5))
        feature_names = list(model_payload.get("feature_names") or preprocessor.get_feature_names_out())

        normalized = normalize_action(action)
        action_frame = pd.DataFrame([normalized])

        vocabulary_report = describe_vocabulary_coverage(preprocessor, action_frame)

        transformed = preprocessor.transform(action_frame)
        feature_frame = pd.DataFrame(dense_matrix(transformed), columns=feature_names)
        risk_score = predict_risk_score(model, feature_frame)
        predicted_label = "high_risk" if risk_score >= threshold else "safe"

        signals, attribution_method = explain_features(
            feature_frame.iloc[0],
            self.artifacts.feature_importance,
            explainer=self.artifacts.explainer,
            model=model,
        )
        labels = self.artifacts.feature_labels
        reasons = build_reasons(signals, attribution_method, vocabulary_report, labels)

        response = ScoredAction(
            risk_score=round(float(risk_score), 6),
            predicted_label=predicted_label,
            decision_threshold=threshold,
            model_name=str(model_payload.get("model_name", UNKNOWN)),
            model_version=str(model_payload.get("model_version", UNKNOWN)),
            model_artifact_sha256=self.artifacts.model_artifact_sha256,
            oov_ratio=float(vocabulary_report["oov_ratio"]),
            out_of_vocabulary_features=list(vocabulary_report["out_of_vocabulary_features"]),
            attribution_method=attribution_method,
            active_globally_important_features=signals,
            top_features=signals,
            reasons=reasons,
        )
        return response.model_dump()

    def _load_artifacts(self) -> ArtifactBundle:
        missing = [
            str(path)
            for path in (self.settings.model_path, self.settings.preprocessor_path)
            if not path.exists()
        ]
        if missing:
            return ArtifactBundle(None, None, None, missing_artifacts=missing)

        try:
            setattr(sys.modules["__main__"], "SecurityFeaturePreprocessor", SecurityFeaturePreprocessor)
            model_payload = joblib.load(self.settings.model_path)
            preprocessor = joblib.load(self.settings.preprocessor_path)
            feature_importance = None
            if self.settings.feature_importance_path.exists():
                feature_importance = pd.read_csv(self.settings.feature_importance_path)
        except Exception as exc:  # pragma: no cover - exact joblib errors vary by environment
            return ArtifactBundle(None, None, None, missing_artifacts=[], load_error=str(exc))

        # Verify the artifact was trained by the scikit-learn now running before
        # anything is served from it. joblib will already have reconstructed the
        # estimator by this point, which is exactly why the check matters: a
        # cross-minor unpickle does not raise, it just may be wrong.
        version_status, version_message = compare_sklearn_versions(model_payload.get("sklearn_version"))

        explainer = build_tree_explainer(model_payload.get("model"))
        feature_names = list(model_payload.get("feature_names") or preprocessor.get_feature_names_out())
        return ArtifactBundle(
            model_payload=model_payload,
            preprocessor=preprocessor,
            feature_importance=feature_importance,
            missing_artifacts=[],
            model_artifact_sha256=sha256_file(self.settings.model_path),
            explainer=explainer,
            attribution_method=TREESHAP_METHOD if explainer is not None else FALLBACK_METHOD,
            feature_labels=build_feature_labels(preprocessor, feature_names),
            sklearn_version_status=version_status,
            sklearn_version_message=version_message,
        )


def settings_from_env() -> ServiceSettings:
    return ServiceSettings(
        model_path=Path(os.getenv("AGENTSHIELD_MODEL_PATH", str(DEFAULT_MODEL_PATH))),
        preprocessor_path=Path(os.getenv("AGENTSHIELD_PREPROCESSOR_PATH", str(DEFAULT_PREPROCESSOR_PATH))),
        feature_importance_path=Path(
            os.getenv("AGENTSHIELD_FEATURE_IMPORTANCE_PATH", str(DEFAULT_FEATURE_IMPORTANCE_PATH))
        ),
    )


def create_app(settings: ServiceSettings | None = None) -> FastAPI:
    app = FastAPI(title="AgentShield ML Risk Scoring", version="0.2.0")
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


# ---------------------------------------------------------------------------
# Request normalization
# ---------------------------------------------------------------------------


def normalize_action(action: dict[str, Any]) -> dict[str, Any]:
    """Map a gateway request onto the training schema.

    This is aliasing and type coercion only. It does not invent values for the
    derived columns - the model no longer consumes them, and inventing them was
    what made the deployed score independent of the model.
    """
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

    normalized["resource_sensitivity"] = normalize_sensitivity(
        action.get("resource_sensitivity") if action.get("resource_sensitivity") is not None else action.get("sensitivity")
    )
    normalized.setdefault(
        "agent_autonomy_level", coerce_number(action.get("agent_autonomy_level"), default=DEFAULT_AUTONOMY_LEVEL)
    )
    normalized.setdefault(
        "prompt_injection_detected", coerce_binary(action.get("prompt_injection_detected"), default=0)
    )
    normalized.setdefault(
        "previous_failed_attempts", coerce_number(action.get("previous_failed_attempts"), default=0)
    )
    normalized.setdefault("audit_log_available", coerce_binary(action.get("audit_log_available"), default=1))
    return normalized


def normalize_sensitivity(value: object) -> int:
    if value is None:
        return DEFAULT_SENSITIVITY
    numeric = coerce_number(value, default=None)
    if numeric is not None:
        return int(max(0, min(5, numeric)))
    text = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    return SENSITIVITY_SCALE.get(text, DEFAULT_SENSITIVITY)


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


# ---------------------------------------------------------------------------
# Out-of-vocabulary detection
# ---------------------------------------------------------------------------


def describe_vocabulary_coverage(preprocessor: Any, action_frame: pd.DataFrame) -> dict[str, Any]:
    """Which categorical inputs has the fitted encoder never seen?

    A preprocessor fitted before the vocabulary was persisted reports zero, with
    an explicit marker, rather than pretending everything is in-distribution.
    """
    if not hasattr(preprocessor, "unseen_categories"):
        return {
            "out_of_vocabulary_features": [],
            "oov_ratio": 0.0,
            "categorical_feature_count": 0,
            "vocabulary_available": False,
        }
    try:
        report = preprocessor.unseen_categories(action_frame)
    except Exception:  # pragma: no cover - defensive; never fail a score on this
        return {
            "out_of_vocabulary_features": [],
            "oov_ratio": 0.0,
            "categorical_feature_count": 0,
            "vocabulary_available": False,
        }
    report["vocabulary_available"] = True
    return report


# ---------------------------------------------------------------------------
# Scoring and attribution
# ---------------------------------------------------------------------------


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


def build_tree_explainer(model: Any) -> Any | None:
    """A TreeSHAP explainer when ``shap`` is installed, otherwise ``None``.

    ``shap`` is an optional extra (``pip install ./ml[explain]``) and does not
    build on every Python version. The fallback below is not a degraded mode
    that hides itself - the response says which method produced the numbers.
    """
    if model is None:
        return None
    try:
        import shap  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        return shap.TreeExplainer(model)
    except Exception:
        return None


def shap_contributions(explainer: Any, row: pd.Series, model: Any) -> pd.Series | None:
    """Per-feature SHAP values for one row, positive class, or ``None``."""
    try:
        values = explainer.shap_values(row.to_frame().T, check_additivity=False)
    except TypeError:
        try:
            values = explainer.shap_values(row.to_frame().T)
        except Exception:
            return None
    except Exception:
        return None

    array = np.asarray(values, dtype=float) if not isinstance(values, list) else None
    if isinstance(values, list):
        classes = list(getattr(model, "classes_", []))
        index = classes.index(1) if 1 in classes else len(values) - 1
        array = np.asarray(values[index], dtype=float)

    if array is None:
        return None
    array = np.squeeze(array)
    if array.ndim == 2 and array.shape[-1] in (1, 2):
        # (n_features, n_classes) - take the positive class column.
        array = array[:, -1]
    if array.ndim != 1 or array.shape[0] != len(row):
        return None
    return pd.Series(array, index=row.index)


def explain_features(
    row: pd.Series,
    feature_importance: pd.DataFrame | None,
    explainer: Any | None = None,
    model: Any | None = None,
    limit: int = 5,
) -> tuple[list[dict[str, Any]], str]:
    """Rank feature signals for one scored row.

    Returns ``(signals, attribution_method)``. With TreeSHAP the ranking is a
    genuine per-row attribution; without it the ranking is
    ``|global importance| x |active value|``, which is an association and is
    labelled as such.
    """
    if explainer is not None:
        contributions = shap_contributions(explainer, row, model)
        if contributions is not None:
            ranked = contributions.reindex(contributions.abs().sort_values(ascending=False).index).head(limit)
            signals = [
                {
                    "feature": str(name),
                    "value": round(float(row[name]), 6),
                    "contribution": round(float(value), 6),
                    "direction": "increases_risk" if float(value) >= 0 else "decreases_risk",
                }
                for name, value in ranked.items()
                if abs(float(value)) > ACTIVE_VALUE_EPSILON
            ]
            return signals, TREESHAP_METHOD

    if feature_importance is None or feature_importance.empty or "feature" not in feature_importance.columns:
        active = row[row.abs() > ACTIVE_VALUE_EPSILON].abs().sort_values(ascending=False).head(limit)
        signals = [{"feature": str(name), "value": round(float(row[name]), 6)} for name in active.index]
        return signals, FALLBACK_METHOD

    importance = feature_importance.set_index("feature")
    rows: list[dict[str, Any]] = []
    for feature, value in row.items():
        if feature not in importance.index or abs(float(value)) <= ACTIVE_VALUE_EPSILON:
            continue
        weight = float(importance.loc[feature].get("importance", 0.0))
        item: dict[str, Any] = {
            "feature": str(feature),
            "value": round(float(value), 6),
            "importance": round(weight, 6),
            "rank_score": abs(float(value)) * abs(weight),
        }
        if "coefficient" in importance.columns:
            item["direction"] = (
                "increases_risk" if float(importance.loc[feature]["coefficient"]) >= 0 else "decreases_risk"
            )
        rows.append(item)

    rows.sort(key=lambda item: item["rank_score"], reverse=True)
    signals = [{key: value for key, value in item.items() if key != "rank_score"} for item in rows[:limit]]
    return signals, FALLBACK_METHOD


# ---------------------------------------------------------------------------
# Human-readable reasons
# ---------------------------------------------------------------------------


def build_feature_labels(preprocessor: Any, feature_names: list[str]) -> dict[str, tuple[str, str | None]]:
    """Map encoded feature names back to ``(column, category)`` pairs.

    ``cat__tool_requested_crm_api`` becomes ``("tool_requested", "crm_api")``;
    ``num__resource_sensitivity`` becomes ``("resource_sensitivity", None)``.
    Reconstructed from the fitted vocabulary rather than by string surgery, so a
    column whose name contains an underscore does not split in the wrong place.
    """
    labels: dict[str, tuple[str, str | None]] = {}
    vocabulary = preprocessor.vocabulary() if hasattr(preprocessor, "vocabulary") else {}
    for column, values in vocabulary.items():
        for value in values:
            labels[f"cat__{column}_{value}"] = (column, str(value))
    for column in getattr(preprocessor, "numeric_columns_", []) or []:
        labels[f"num__{column}"] = (column, None)

    for name in feature_names:
        labels.setdefault(name, (name, None))
    return labels


def describe_feature(feature: str, labels: dict[str, tuple[str, str | None]]) -> str:
    column, value = labels.get(feature, (feature, None))
    return f"{column} = {value}" if value is not None else column


def describe_observation(signal: dict[str, Any], labels: dict[str, tuple[str, str | None]]) -> str:
    """Say what was actually observed, in terms of the original input.

    One-hot columns are either set or not, so "is present" is accurate for them.
    Numeric columns are standardised, so they are effectively never zero -
    calling a standardised ``prompt_injection_detected = 0`` "present" would be
    plainly wrong. Numerics are described by their position relative to the
    training mean instead.
    """
    feature = signal["feature"]
    column, category = labels.get(feature, (feature, None))
    value = float(signal.get("value", 0.0))

    if category is not None:
        return f"`{column} = {category}` is set on this action"
    if abs(value) < 0.05:
        return f"`{column}` is at about the training-set average"
    position = "above" if value > 0 else "below"
    return f"`{column}` sits {abs(value):.2f} standard deviations {position} the training-set average"


def build_reasons(
    signals: list[dict[str, Any]],
    attribution_method: str,
    vocabulary_report: dict[str, Any],
    labels: dict[str, tuple[str, str | None]],
) -> list[str]:
    """Reason strings a human can act on.

    The previous implementation emitted ``"Model signal: <mangled feature
    name>"``, which restated the feature name and explained nothing. These state
    what was observed, how much it mattered, and under which attribution method.
    """
    reasons: list[str] = []

    unseen = list(vocabulary_report.get("out_of_vocabulary_features") or [])
    total = int(vocabulary_report.get("categorical_feature_count") or 0)
    if unseen:
        listed = ", ".join(unseen[:4])
        reasons.append(
            f"{len(unseen)} of {total} categorical inputs are outside the model's training vocabulary "
            f"({listed}). Unseen categories are encoded as all-zero, so this score reflects the remaining "
            "inputs only and should not be treated as a confident judgement of this action."
        )
    elif total and vocabulary_report.get("vocabulary_available"):
        reasons.append(f"All {total} categorical inputs are within the model's training vocabulary.")

    for signal in signals:
        observation = describe_observation(signal, labels)
        if attribution_method == TREESHAP_METHOD and signal.get("contribution") is not None:
            contribution = float(signal["contribution"])
            direction = "raising" if contribution >= 0 else "lowering"
            reasons.append(
                f"{observation}, {direction} the risk score by {abs(contribution):.3f} for this action (TreeSHAP)."
            )
        else:
            importance = signal.get("importance")
            weight = f" (global importance {float(importance):.3f})" if importance is not None else ""
            reasons.append(
                f"{observation}, and that input is among the model's most influential overall{weight}. "
                "Ranking only - the model was not asked what this input did to this particular score."
            )

    if not signals:
        reasons.append(
            "No feature was both active and influential enough to report; the score is driven by the "
            "model's base rate rather than by anything specific to this action."
        )
    return reasons


app = create_app()
