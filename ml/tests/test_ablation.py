"""The leakage gap must reproduce, or the leak claim is unsupported.

Bounds here are deliberately loose. They are wide enough to survive a
scikit-learn upgrade or a tree-count change, and tight enough that removing the
leak-free default (or quietly re-admitting a derived column) fails the suite.
"""

from __future__ import annotations

import json

import pytest

from agentshield_ml.ablation import metric_for, run_ablation
from agentshield_ml.baselines import rule_baseline_predictions


@pytest.fixture(scope="module")
def ablation(pipeline, tmp_path_factory, n_estimators):
    output_dir = tmp_path_factory.mktemp("ablation")
    return run_ablation(
        input_path=pipeline.processed_path,
        output_dir=output_dir,
        metadata_path=pipeline.metadata_path,
        n_estimators=n_estimators,
        verbose=False,
    )


def test_report_contains_every_required_configuration(ablation) -> None:
    names = {row["configuration"] for row in ablation["results"]}
    assert {"heuristic_rule_baseline", "primary_leak_free", "full_features_upper_bound"} <= names


def test_every_configuration_reports_the_full_metric_set(ablation) -> None:
    for row in ablation["results"]:
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            assert metric in row["metrics"], f"{row['configuration']} is missing {metric}"
        for metric in ("accuracy", "precision", "recall", "f1"):
            assert 0.0 <= row["metrics"][metric] <= 1.0


def test_leak_free_model_is_materially_worse_than_full_features(ablation) -> None:
    full = metric_for(ablation["results"], "full_features_upper_bound", "accuracy")
    primary = metric_for(ablation["results"], "primary_leak_free", "accuracy")

    assert full > 0.95, f"Full-feature model should be near-perfect on leaky data, got {full}"
    assert primary < 0.85, f"Leak-free model should be materially worse, got {primary}"
    assert full - primary > 0.10, f"Expected a large leakage gap, got {full - primary}"


def test_rule_baseline_is_close_to_the_full_feature_model(ablation) -> None:
    """A three-rule list nearly matches the model - the model earns little here."""
    full = metric_for(ablation["results"], "full_features_upper_bound", "accuracy")
    rules = metric_for(ablation["results"], "heuristic_rule_baseline", "accuracy")

    assert rules > 0.88, f"Rule baseline should be strong on leaky columns, got {rules}"
    assert full - rules < 0.12, f"Rule baseline should be close to the full model, got a gap of {full - rules}"


def test_leak_free_model_still_ranks_better_than_chance(ablation) -> None:
    auc = metric_for(ablation["results"], "primary_leak_free", "roc_auc")
    assert auc is not None
    assert auc > 0.70, f"Leak-free ROC-AUC should be clearly above chance, got {auc}"


def test_majority_class_floor_is_reported(ablation) -> None:
    """Accuracy is meaningless here without the class-balance floor beside it."""
    majority = metric_for(ablation["results"], "majority_class_baseline", "accuracy")
    assert majority is not None
    assert 0.70 < majority < 0.80


def test_reports_are_written_to_disk(pipeline, tmp_path, n_estimators) -> None:
    run_ablation(
        input_path=pipeline.processed_path,
        output_dir=tmp_path,
        metadata_path=pipeline.metadata_path,
        n_estimators=n_estimators,
        verbose=False,
    )
    payload = json.loads((tmp_path / "ablation_report.json").read_text(encoding="utf-8"))
    markdown = (tmp_path / "ablation_report.md").read_text(encoding="utf-8")

    assert payload["target_column"] == "access_decision"
    assert "primary_leak_free" in markdown
    assert "| configuration |" in markdown


def test_rule_baseline_requires_the_derived_columns(raw_frame) -> None:
    with pytest.raises(ValueError):
        rule_baseline_predictions(raw_frame.drop(columns=["permission_match"]))


def test_rule_baseline_is_a_pure_function_of_the_three_rules(raw_frame) -> None:
    predictions = rule_baseline_predictions(raw_frame)
    expected = (
        (raw_frame["permission_match"] == 0)
        | (raw_frame["human_approval_required"] == 1)
        | (raw_frame["action_risk_score"] >= 70)
    ).astype(int)
    assert predictions.equals(expected)
