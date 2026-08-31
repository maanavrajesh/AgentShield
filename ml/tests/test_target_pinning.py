"""The training target is pinned, not discovered by keyword accident.

``access_decision`` appears nowhere in the codebase except the CSV header. Before
these guards, adding a column whose name contained "label", "outcome", or
"decision" with few distinct values could silently retarget the model.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from agentshield_ml.features import (
    DEFAULT_TARGET_COLUMN,
    TargetColumnMismatch,
    infer_target_column,
    resolve_target_column,
)


def test_pinned_target_resolves_for_the_shipped_dataset(pipeline) -> None:
    frame = pd.read_parquet(pipeline.processed_path)
    resolved = resolve_target_column(frame, metadata_path=pipeline.metadata_path)
    assert resolved == DEFAULT_TARGET_COLUMN == "access_decision"


def test_trained_artifacts_record_the_pinned_target(pipeline) -> None:
    metadata = json.loads((pipeline.features_dir / "feature_metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((pipeline.model_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metadata["target_column"] == DEFAULT_TARGET_COLUMN
    assert metadata["pinned_target_column"] == DEFAULT_TARGET_COLUMN
    assert metrics["target_column"] == DEFAULT_TARGET_COLUMN


def decoy_frame(raw_frame: pd.DataFrame) -> pd.DataFrame:
    """The shipped frame with a decoy column inserted ahead of the real target.

    ``outcome_label`` matches TARGET_PREFERRED_KEYWORDS and has few distinct
    values, and sits earlier in column order, so keyword inference prefers it.
    """
    frame = raw_frame.copy()
    frame.insert(0, "outcome_label", ["ok", "not_ok"] * (len(frame) // 2))
    return frame


def test_decoy_column_hijacks_naive_inference(raw_frame) -> None:
    """Establishes that the hazard is real before asserting the guard catches it."""
    frame = decoy_frame(raw_frame)
    assert infer_target_column(frame, metadata_path="does-not-exist.json") == "outcome_label"


def test_decoy_column_does_not_hijack_the_pinned_target(raw_frame) -> None:
    frame = decoy_frame(raw_frame)
    with pytest.raises(TargetColumnMismatch) as excinfo:
        resolve_target_column(frame, metadata_path="does-not-exist.json")

    message = str(excinfo.value)
    assert "outcome_label" in message
    assert DEFAULT_TARGET_COLUMN in message


def test_explicit_target_override_still_wins(raw_frame) -> None:
    """The documented escape hatch keeps working on a frame that would otherwise fail."""
    frame = decoy_frame(raw_frame)
    resolved = resolve_target_column(
        frame,
        target=DEFAULT_TARGET_COLUMN,
        metadata_path="does-not-exist.json",
    )
    assert resolved == DEFAULT_TARGET_COLUMN


def test_unknown_target_override_is_rejected(raw_frame) -> None:
    with pytest.raises(ValueError):
        resolve_target_column(raw_frame, target="not_a_column")


def test_inference_still_works_when_the_pinned_column_is_absent(raw_frame) -> None:
    """Other datasets are not blocked - inference remains the documented fallback."""
    frame = raw_frame.drop(columns=[DEFAULT_TARGET_COLUMN])
    frame["outcome_label"] = ["ok", "not_ok"] * (len(frame) // 2)
    assert resolve_target_column(frame, metadata_path="does-not-exist.json") == "outcome_label"
