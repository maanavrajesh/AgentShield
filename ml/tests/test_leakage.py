"""The primary feature matrix must not contain the leaky derived columns."""

from __future__ import annotations

import json

import pandas as pd

from agentshield_ml.features import (
    GROUP_KEYS,
    LEAKY_DERIVED_FEATURES,
    PRIMARY_FEATURE_COLUMNS,
    build_feature_artifacts,
)


def test_no_leaky_feature_reaches_the_primary_matrix(pipeline) -> None:
    """Assert by name over feature_names.json - the artifact the model trains on."""
    feature_names = json.loads((pipeline.features_dir / "feature_names.json").read_text(encoding="utf-8"))
    assert feature_names, "feature_names.json is empty"

    for leaked in LEAKY_DERIVED_FEATURES:
        offenders = [name for name in feature_names if leaked in name]
        assert not offenders, f"Leaky feature '{leaked}' reached the feature matrix as: {offenders}"


def test_feature_matrix_columns_match_feature_names(pipeline) -> None:
    feature_names = json.loads((pipeline.features_dir / "feature_names.json").read_text(encoding="utf-8"))
    matrix = pd.read_parquet(pipeline.features_dir / "feature_matrix.parquet")
    assert list(matrix.columns) == feature_names


def test_metadata_records_the_exclusion(pipeline) -> None:
    metadata = json.loads((pipeline.features_dir / "feature_metadata.json").read_text(encoding="utf-8"))
    assert metadata["include_derived"] is False
    assert sorted(metadata["excluded_leaky_features"]) == sorted(LEAKY_DERIVED_FEATURES)


def test_every_primary_column_is_represented(pipeline) -> None:
    """The ten allowed columns should all survive into the encoded matrix.

    Categorical values that the privacy policy hashes appear as
    ``cat__<column>_hash_NNN``, so match on the column name prefix.
    """
    feature_names = json.loads((pipeline.features_dir / "feature_names.json").read_text(encoding="utf-8"))
    for column in PRIMARY_FEATURE_COLUMNS:
        assert any(column in name for name in feature_names), f"Primary column '{column}' is missing"


def test_include_derived_reproduces_the_leaky_matrix(pipeline, tmp_path) -> None:
    """--include-derived exists for the ablation report and must still work."""
    result = build_feature_artifacts(
        input_path=pipeline.processed_path,
        output_dir=tmp_path / "leaky",
        metadata_path=pipeline.metadata_path,
        include_derived=True,
        verbose=False,
    )
    feature_names = json.loads(result.feature_names_path.read_text(encoding="utf-8"))
    for leaked in LEAKY_DERIVED_FEATURES:
        assert any(leaked in name for name in feature_names), f"--include-derived did not re-admit '{leaked}'"
    assert result.excluded_leaky_features == []
    assert result.feature_count > 0


def test_groups_parquet_is_written_with_the_group_keys(pipeline) -> None:
    """The one-hot matrix cannot be grouped after the fact; groups.parquet can."""
    groups = pd.read_parquet(pipeline.features_dir / "groups.parquet")
    matrix = pd.read_parquet(pipeline.features_dir / "feature_matrix.parquet")

    assert len(groups) == len(matrix)
    for key in GROUP_KEYS:
        assert key in groups.columns, f"Group key '{key}' missing from groups.parquet"
        assert groups[key].nunique() >= 2, f"Group key '{key}' has fewer than two groups"
