"""Request and response schemas for the AgentShield scoring service.

This is the single schema module. The earlier ``ToolAction`` / ``TrainingRecord``
pair described a six-row demo dataset with an ``unsafe_label`` / ``payload_size``
shape that no shipped dataset, model, or endpoint ever used; it has been removed
along with the training path that consumed it.

``ScoredAction`` is the ``POST /score`` response contract the gateway decodes.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AgentAction(BaseModel):
    """An action the gateway wants scored.

    ``extra="allow"`` is deliberate: the gateway forwards fields this service
    does not model (``user_id``, ``sequence_id``, ...) and the preprocessor
    ignores anything outside the fitted schema.
    """

    model_config = ConfigDict(extra="allow")

    agent_id: str | None = None
    user_role: str | None = None
    agent_role: str | None = None
    tool: str | None = None
    resource: str | None = None
    resource_sensitivity: str | int | float | None = None
    action: str | None = None
    timestamp: str | None = None


class FeatureSignal(BaseModel):
    """One feature's contribution to a score, under a named attribution method."""

    feature: str
    value: float
    importance: float | None = None
    contribution: float | None = None
    direction: str | None = None


class ScoredAction(BaseModel):
    """The ``POST /score`` response.

    ``top_features`` is a deprecated alias for
    ``active_globally_important_features`` and carries identical content. The
    longer name is the accurate one: unless ``attribution_method`` says
    ``treeshap``, these are globally important features that happen to be active
    on this row, not per-row attributions.
    """

    model_config = ConfigDict(protected_namespaces=())

    risk_score: float = Field(ge=0.0, le=1.0)
    predicted_label: str
    decision_threshold: float
    model_name: str
    model_version: str
    model_artifact_sha256: str
    oov_ratio: float = Field(ge=0.0, le=1.0)
    out_of_vocabulary_features: list[str] = Field(default_factory=list)
    attribution_method: str
    active_globally_important_features: list[FeatureSignal] = Field(default_factory=list)
    top_features: list[FeatureSignal] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class ServiceHealth(BaseModel):
    """The ``GET /health`` response."""

    model_config = ConfigDict(extra="allow", protected_namespaces=())

    status: str
    model_loaded: bool
    missing_artifacts: list[str] = Field(default_factory=list)
    load_error: str | None = None
    model_version: str | None = None
    model_artifact_sha256: str | None = None
    model_name: str | None = None
    trained_at: str | None = None
    git_sha: str | None = None
    dataset_sha256: str | None = None
    feature_schema_sha256: str | None = None
    #: scikit-learn version recorded in the artifact at training time.
    sklearn_version: str | None = None
    #: scikit-learn version actually running in this process.
    runtime_sklearn_version: str | None = None
    #: match | patch_mismatch | incompatible | unknown. "incompatible" means the
    #: service refuses to score, because a cross-minor unpickle can silently
    #: reconstruct a wrong estimator.
    sklearn_version_status: str | None = None
    sklearn_version_message: str | None = None
    attribution_method: str | None = None
    excluded_leaky_features: list[str] = Field(default_factory=list)
