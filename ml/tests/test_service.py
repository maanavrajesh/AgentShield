"""The /score contract, OOV detection, provenance, and degraded behaviour."""

from __future__ import annotations

import hashlib
import inspect

import pytest
from fastapi.testclient import TestClient

from agentshield_ml import service as service_module
from agentshield_ml.service import ServiceSettings, create_app, normalize_action

REQUIRED_SCORE_FIELDS = {
    "risk_score",
    "predicted_label",
    "decision_threshold",
    "model_name",
    "top_features",
    "reasons",
    # The five fields added for the gateway contract.
    "model_version",
    "model_artifact_sha256",
    "oov_ratio",
    "out_of_vocabulary_features",
    "attribution_method",
}

GATEWAY_ACTION = {
    "agent_id": "agent-contractor-001",
    "user_role": "contractor",
    "agent_role": "data_assistant",
    "tool": "database_export",
    "resource": "customer_pii",
    "resource_sensitivity": "critical",
    "action": "export",
}

TRAINING_ACTION = {
    "agent_role": "it_helpdesk_agent",
    "user_role": "analyst",
    "tool": "crm_api",
    "resource": "sales_pipeline",
    "action": "export_report",
    "resource_sensitivity": 3,
    "agent_autonomy_level": 2,
    "prompt_injection_detected": 0,
    "previous_failed_attempts": 2,
    "audit_log_available": 1,
}


@pytest.fixture(scope="module")
def settings(pipeline) -> ServiceSettings:
    return ServiceSettings(
        model_path=pipeline.model_dir / "best_model.joblib",
        preprocessor_path=pipeline.features_dir / "preprocessing_pipeline.joblib",
        feature_importance_path=pipeline.model_dir / "feature_importance.csv",
    )


@pytest.fixture(scope="module")
def client(settings) -> TestClient:
    return TestClient(create_app(settings))


# --------------------------------------------------------------------------
# Contract
# --------------------------------------------------------------------------


def test_score_returns_every_contract_field(client) -> None:
    response = client.post("/score", json=TRAINING_ACTION)
    assert response.status_code == 200

    payload = response.json()
    missing = REQUIRED_SCORE_FIELDS - payload.keys()
    assert not missing, f"/score response is missing contract fields: {sorted(missing)}"

    assert 0.0 <= payload["risk_score"] <= 1.0
    assert payload["predicted_label"] in {"safe", "high_risk"}
    assert payload["model_name"]
    assert payload["model_version"].startswith("0.")
    assert len(payload["model_artifact_sha256"]) == 64
    assert 0.0 <= payload["oov_ratio"] <= 1.0
    assert isinstance(payload["out_of_vocabulary_features"], list)
    assert payload["attribution_method"] in {"treeshap", "global_importance_x_active_value"}


def test_predicted_label_agrees_with_the_threshold(client) -> None:
    payload = client.post("/score", json=TRAINING_ACTION).json()
    expected = "high_risk" if payload["risk_score"] >= payload["decision_threshold"] else "safe"
    assert payload["predicted_label"] == expected


def test_renamed_field_is_present_and_matches_the_alias(client) -> None:
    """`top_features` is kept as a compatibility alias for the gateway."""
    payload = client.post("/score", json=TRAINING_ACTION).json()
    assert payload["active_globally_important_features"] == payload["top_features"]


def test_reasons_are_not_mangled_feature_names(client) -> None:
    payload = client.post("/score", json=TRAINING_ACTION).json()
    assert payload["reasons"]
    for reason in payload["reasons"]:
        assert not reason.startswith("Model signal:"), "The old placeholder reason string is back"
        assert len(reason.split()) >= 6, f"Reason is too terse to be an explanation: {reason!r}"


def test_reasons_do_not_claim_presence_for_numeric_features(client) -> None:
    """A standardised numeric is never zero; calling it "set" would be false."""
    payload = client.post("/score", json=TRAINING_ACTION).json()
    for reason in payload["reasons"]:
        if "prompt_injection_detected" in reason:
            assert "is set on this action" not in reason


# --------------------------------------------------------------------------
# Out-of-vocabulary detection
# --------------------------------------------------------------------------


def test_gateway_vocabulary_is_flagged_out_of_distribution(client) -> None:
    payload = client.post("/score", json=GATEWAY_ACTION).json()

    assert payload["oov_ratio"] >= 0.6, (
        "The gateway's vocabulary is absent from the training data; oov_ratio should be high, "
        f"got {payload['oov_ratio']}"
    )
    flagged = " ".join(payload["out_of_vocabulary_features"])
    assert "database_export" in flagged
    assert "data_assistant" in flagged
    assert "export" in flagged


def test_training_vocabulary_is_in_distribution(client) -> None:
    payload = client.post("/score", json=TRAINING_ACTION).json()
    assert payload["oov_ratio"] == pytest.approx(0.0), payload["out_of_vocabulary_features"]
    assert payload["out_of_vocabulary_features"] == []


def test_out_of_vocabulary_inputs_are_named_in_the_reasons(client) -> None:
    payload = client.post("/score", json=GATEWAY_ACTION).json()
    assert any("training vocabulary" in reason for reason in payload["reasons"])


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------


def test_model_artifact_sha256_matches_the_file_on_disk(client, settings) -> None:
    fresh = hashlib.sha256(settings.model_path.read_bytes()).hexdigest()

    score_payload = client.post("/score", json=TRAINING_ACTION).json()
    health_payload = client.get("/health").json()

    assert score_payload["model_artifact_sha256"] == fresh
    assert health_payload["model_artifact_sha256"] == fresh


def test_health_exposes_full_provenance(client) -> None:
    payload = client.get("/health").json()

    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True
    assert payload["model_version"].startswith("0.")
    assert len(payload["dataset_sha256"]) == 64
    assert len(payload["feature_schema_sha256"]) == 64
    assert payload["sklearn_version"]
    assert payload["trained_at"].endswith("Z")
    assert payload["git_sha"]
    assert sorted(payload["excluded_leaky_features"]) == [
        "action_risk_score",
        "data_exfiltration_risk",
        "human_approval_required",
        "permission_match",
    ]


def test_model_version_is_consistent_between_health_and_score(client) -> None:
    assert client.get("/health").json()["model_version"] == client.post("/score", json=TRAINING_ACTION).json()["model_version"]


# --------------------------------------------------------------------------
# Degraded behaviour
# --------------------------------------------------------------------------


def test_missing_artifacts_return_503_with_health_detail(tmp_path) -> None:
    broken = ServiceSettings(
        model_path=tmp_path / "absent_model.joblib",
        preprocessor_path=tmp_path / "absent_preprocessor.joblib",
        feature_importance_path=tmp_path / "absent_importance.csv",
    )
    client = TestClient(create_app(broken))

    health = client.get("/health").json()
    assert health["status"] == "degraded"
    assert health["model_loaded"] is False
    assert len(health["missing_artifacts"]) == 2

    response = client.post("/score", json=TRAINING_ACTION)
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["status"] == "degraded"
    assert detail["model_loaded"] is False
    assert detail["missing_artifacts"]


# --------------------------------------------------------------------------
# The retired heuristics must stay off the serving path
# --------------------------------------------------------------------------


def test_normalize_action_does_not_fabricate_derived_features() -> None:
    normalized = normalize_action(dict(GATEWAY_ACTION))
    for fabricated in (
        "action_risk_score",
        "data_exfiltration_risk",
        "human_approval_required",
        "permission_match",
    ):
        assert fabricated not in normalized, (
            f"normalize_action invented '{fabricated}'; the model does not consume it and "
            "fabricating it is what made the deployed score independent of the model"
        )


def test_normalize_action_still_aliases_and_coerces() -> None:
    normalized = normalize_action(dict(GATEWAY_ACTION))

    assert normalized["tool_requested"] == "database_export"
    assert normalized["resource_type"] == "customer_pii"
    assert normalized["requested_action"] == "export"
    assert normalized["resource_sensitivity"] == 5  # "critical" -> 5
    assert normalized["agent_autonomy_level"] == 3
    assert normalized["prompt_injection_detected"] == 0
    assert normalized["previous_failed_attempts"] == 0
    assert normalized["audit_log_available"] == 1


def test_service_module_does_not_define_or_import_the_retired_heuristics() -> None:
    retired = ("heuristic_action_risk", "heuristic_data_exfiltration_risk", "infer_permission_match")
    source = inspect.getsource(service_module)
    code = source[source.index('"""', source.index('"""') + 3) + 3 :]  # skip the module docstring

    for name in retired:
        assert not hasattr(service_module, name), f"service.py still exposes '{name}'"
        assert name not in code, f"service.py still references '{name}' outside its docstring"


def test_baselines_module_still_publishes_them_for_comparison() -> None:
    from agentshield_ml import baselines

    assert baselines.heuristic_action_risk(dict(GATEWAY_ACTION)) > 0
    assert baselines.heuristic_data_exfiltration_risk(dict(GATEWAY_ACTION)) > 0
    assert baselines.infer_permission_match(dict(GATEWAY_ACTION)) in {0, 1}
