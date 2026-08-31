"""A fixed seed must produce the same features, the same model, the same score."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from agentshield_ml.features import build_feature_artifacts
from agentshield_ml.provenance import build_model_version, feature_schema_sha256, sha256_json
from agentshield_ml.service import ServiceSettings, create_app
from agentshield_ml.train import train_risk_models

ACTION = {
    "agent_role": "sales_crm_agent",
    "user_role": "manager",
    "tool": "finance_erp_api",
    "resource": "invoice",
    "action": "approve_payment",
    "resource_sensitivity": 4,
}


def test_feature_build_is_deterministic(pipeline, tmp_path) -> None:
    first = build_feature_artifacts(
        input_path=pipeline.processed_path,
        output_dir=tmp_path / "a",
        metadata_path=pipeline.metadata_path,
        verbose=False,
    )
    second = build_feature_artifacts(
        input_path=pipeline.processed_path,
        output_dir=tmp_path / "b",
        metadata_path=pipeline.metadata_path,
        verbose=False,
    )

    assert first.feature_schema_sha256 == second.feature_schema_sha256
    assert first.feature_count == second.feature_count

    matrix_a = pd.read_parquet(first.feature_matrix_path)
    matrix_b = pd.read_parquet(second.feature_matrix_path)
    pd.testing.assert_frame_equal(matrix_a, matrix_b)


@pytest.fixture(scope="module")
def seeded_runs(pipeline, tmp_path_factory):
    """Two runs at seed 42 and one at seed 7, trained once and shared."""
    root = tmp_path_factory.mktemp("determinism")
    return {
        "first": train_risk_models(features_dir=pipeline.features_dir, model_dir=root / "a", random_state=42, verbose=False),
        "second": train_risk_models(features_dir=pipeline.features_dir, model_dir=root / "b", random_state=42, verbose=False),
        "other_seed": train_risk_models(features_dir=pipeline.features_dir, model_dir=root / "c", random_state=7, verbose=False),
    }


def test_training_is_deterministic_at_a_fixed_seed(seeded_runs) -> None:
    first = seeded_runs["first"]
    second = seeded_runs["second"]

    assert first.best_model_name == second.best_model_name
    assert first.decision_threshold == second.decision_threshold
    assert first.model_version == second.model_version

    metrics_a = json.loads(first.metrics_path.read_text(encoding="utf-8"))
    metrics_b = json.loads(second.metrics_path.read_text(encoding="utf-8"))
    assert metrics_a["models"] == metrics_b["models"]
    assert metrics_a["test_confusion_matrix"] == metrics_b["test_confusion_matrix"]


def test_a_different_seed_is_allowed_to_differ(seeded_runs) -> None:
    """Guards against a seed that is silently ignored."""
    baseline = seeded_runs["first"]
    other = seeded_runs["other_seed"]

    metrics_a = json.loads(baseline.metrics_path.read_text(encoding="utf-8"))
    metrics_b = json.loads(other.metrics_path.read_text(encoding="utf-8"))
    assert metrics_a["split_sizes"] == metrics_b["split_sizes"]
    assert metrics_a["models"] != metrics_b["models"], "random_state appears to have no effect"


def test_scoring_the_same_action_twice_gives_the_same_answer(pipeline) -> None:
    settings = ServiceSettings(
        model_path=pipeline.model_dir / "best_model.joblib",
        preprocessor_path=pipeline.features_dir / "preprocessing_pipeline.joblib",
        feature_importance_path=pipeline.model_dir / "feature_importance.csv",
    )
    client = TestClient(create_app(settings))

    first = client.post("/score", json=ACTION).json()
    second = client.post("/score", json=ACTION).json()
    assert first == second


def test_model_version_derives_from_the_feature_schema() -> None:
    """Same schema, same version; changed schema, changed version."""
    names = ["cat__tool_requested_crm_api", "num__resource_sensitivity"]
    schema_hash = feature_schema_sha256(names)

    assert feature_schema_sha256(names) == schema_hash
    assert feature_schema_sha256(list(reversed(names))) != schema_hash, "Feature order must matter"
    assert build_model_version(schema_hash) == build_model_version(schema_hash)
    assert build_model_version(schema_hash).endswith(schema_hash[:12])


def test_json_hashing_is_key_order_independent() -> None:
    assert sha256_json({"a": 1, "b": 2}) == sha256_json({"b": 2, "a": 1})
