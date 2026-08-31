"""Group / out-of-distribution evaluation must run and report every key."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from agentshield_ml.features import GROUP_KEYS
from agentshield_ml.group_eval import run_group_evaluation
from agentshield_ml.train import (
    high_risk_binary_labels,
    load_feature_artifacts,
    load_group_frame,
    split_dataset_grouped,
)

FAST_SPLITS = 2
FAST_TREES = 25


@pytest.fixture(scope="module")
def group_report(pipeline, tmp_path_factory):
    output_dir = tmp_path_factory.mktemp("group-eval")
    return run_group_evaluation(
        features_dir=pipeline.features_dir,
        output_dir=output_dir,
        n_splits=FAST_SPLITS,
        n_estimators=FAST_TREES,
        verbose=False,
    )


def test_every_group_key_is_evaluated(group_report) -> None:
    for key in GROUP_KEYS:
        assert key in group_report["evaluations"], f"No evaluation produced for group key '{key}'"
    assert group_report["missing_group_keys"] == []


def test_each_evaluation_reports_grouped_and_random_side_by_side(group_report) -> None:
    for key, evaluation in group_report["evaluations"].items():
        for block in ("grouped_cv", "random_cv", "single_held_out_group_split"):
            assert block in evaluation, f"'{key}' is missing the '{block}' block"
            for metric in ("accuracy", "precision", "recall", "f1"):
                value = evaluation[block][metric]
                assert 0.0 <= value <= 1.0, f"{key}/{block}/{metric} out of range: {value}"
        assert evaluation["group_count"] >= 2
        assert "accuracy_drop" in evaluation


def test_grouped_evaluation_scores_every_row(group_report) -> None:
    """Out-of-fold coverage must be complete, or the metric is over a subset."""
    for key, evaluation in group_report["evaluations"].items():
        assert evaluation["grouped_cv"]["scored_rows"] == group_report["row_count"], (
            f"'{key}' left rows unscored"
        )


def test_majority_class_floor_is_published(group_report) -> None:
    assert 0.70 < group_report["majority_class_accuracy"] < 0.80
    assert isinstance(group_report["group_keys_below_majority_class"], list)


def test_reports_are_written_to_disk(pipeline, tmp_path) -> None:
    run_group_evaluation(
        features_dir=pipeline.features_dir,
        output_dir=tmp_path,
        group_keys=["tool_requested"],
        n_splits=FAST_SPLITS,
        n_estimators=FAST_TREES,
        verbose=False,
    )
    payload = json.loads((tmp_path / "group_evaluation.json").read_text(encoding="utf-8"))
    markdown = (tmp_path / "group_evaluation.md").read_text(encoding="utf-8")

    assert "tool_requested" in payload["evaluations"]
    assert "| group key |" in markdown


def test_split_dataset_grouped_shares_no_group_between_sides(pipeline) -> None:
    features, raw_labels, _names, _metadata = load_feature_artifacts(pipeline.features_dir)
    labels, _mapping = high_risk_binary_labels(raw_labels)
    groups = load_group_frame(pipeline.features_dir)["tool_requested"]

    split = split_dataset_grouped(
        features.reset_index(drop=True),
        labels.reset_index(drop=True),
        groups.reset_index(drop=True),
    )

    overlap = set(split.train_groups) & set(split.test_groups)
    assert not overlap, f"Groups leaked across the split: {sorted(overlap)}"
    assert len(split.x_train) + len(split.x_test) == len(features)
    assert split.held_out_groups


def test_split_dataset_grouped_rejects_a_single_group(pipeline) -> None:
    features, raw_labels, _names, _metadata = load_feature_artifacts(pipeline.features_dir)
    labels, _mapping = high_risk_binary_labels(raw_labels)
    constant = pd.Series(["only_one"] * len(features))

    with pytest.raises(ValueError):
        split_dataset_grouped(features.reset_index(drop=True), labels.reset_index(drop=True), constant)


def test_missing_groups_artifact_is_reported_clearly(tmp_path) -> None:
    with pytest.raises(FileNotFoundError) as excinfo:
        load_group_frame(tmp_path)
    assert "groups.parquet" in str(excinfo.value)
