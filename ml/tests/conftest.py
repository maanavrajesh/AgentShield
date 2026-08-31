"""Shared fixtures: one real end-to-end pipeline run per test session.

The tests assert on measured behaviour of the shipped dataset, so they run the
actual ingest -> features -> train pipeline rather than mocking it. It is built
once per session into a temporary directory and reused.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

ML_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ML_ROOT.parent
RAW_CSV = ML_ROOT / "data" / "raw" / "agent_security_risk_scores.csv"
SIMULATOR_PATH = REPO_ROOT / "scripts" / "simulate_agent_actions.py"

# Small forests keep the suite fast. Every assertion below is a loose bound or a
# structural check, so tree count does not change any outcome.
TEST_N_ESTIMATORS = 60


@dataclass(frozen=True)
class Pipeline:
    root: Path
    processed_path: Path
    metadata_path: Path
    features_dir: Path
    model_dir: Path


@pytest.fixture(scope="session")
def n_estimators() -> int:
    """Forest size for report-generating tests. Not an assertion input."""
    return TEST_N_ESTIMATORS


@pytest.fixture(scope="session")
def raw_frame() -> pd.DataFrame:
    return pd.read_csv(RAW_CSV)


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory: pytest.TempPathFactory) -> Pipeline:
    """Run ingest -> features -> train over the shipped dataset."""
    from agentshield_ml.features import build_feature_artifacts
    from agentshield_ml.ingest import run_ingestion
    from agentshield_ml.train import train_risk_models

    root = tmp_path_factory.mktemp("agentshield-pipeline")
    processed_path = root / "agent_actions.parquet"
    metadata_path = root / "ingestion_metadata.json"
    features_dir = root / "features"
    model_dir = root / "models"

    run_ingestion(
        raw_dir=RAW_CSV.parent,
        processed_path=processed_path,
        report_path=root / "dataset_report.md",
        metadata_path=metadata_path,
    )
    build_feature_artifacts(
        input_path=processed_path,
        output_dir=features_dir,
        metadata_path=metadata_path,
        verbose=False,
    )
    train_risk_models(features_dir=features_dir, model_dir=model_dir, verbose=False)

    return Pipeline(
        root=root,
        processed_path=processed_path,
        metadata_path=metadata_path,
        features_dir=features_dir,
        model_dir=model_dir,
    )


@pytest.fixture(scope="session")
def simulator() -> ModuleType:
    """Load ``scripts/simulate_agent_actions.py`` by path (it is not a package)."""
    spec = importlib.util.spec_from_file_location("agentshield_simulator", SIMULATOR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["agentshield_simulator"] = module
    spec.loader.exec_module(module)
    return module
