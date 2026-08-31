"""Artifacts must be loaded by the scikit-learn that trained them.

scikit-learn does not support unpickling an estimator across a minor version. It
emits ``InconsistentVersionWarning`` and the reconstructed object may be subtly
wrong rather than failing outright - a mis-loaded tree ensemble keeps returning
risk scores, just wrong ones. An open ``scikit-learn>=1.4`` floor let a fresh
install resolve a newer minor than the artifacts were trained with.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import joblib
import pytest
import sklearn
from fastapi.testclient import TestClient

from agentshield_ml.provenance import (
    VERSION_INCOMPATIBLE,
    VERSION_MATCH,
    VERSION_PATCH_MISMATCH,
    VERSION_UNKNOWN,
    compare_sklearn_versions,
    parse_version,
    sklearn_version,
)
from agentshield_ml.service import ServiceSettings, create_app

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


# --------------------------------------------------------------------------
# The recorded version must be the truth
# --------------------------------------------------------------------------


def test_freshly_trained_artifact_records_the_running_sklearn(pipeline) -> None:
    payload = joblib.load(pipeline.model_dir / "best_model.joblib")
    assert payload["sklearn_version"] == sklearn.__version__ == sklearn_version()


def test_a_fresh_artifact_is_classified_as_a_match(pipeline) -> None:
    payload = joblib.load(pipeline.model_dir / "best_model.joblib")
    status, _message = compare_sklearn_versions(payload["sklearn_version"])
    assert status == VERSION_MATCH


def test_health_reports_a_matching_version(pipeline) -> None:
    client = TestClient(create_app(_settings(pipeline)))
    health = client.get("/health").json()

    assert health["sklearn_version_status"] == VERSION_MATCH
    assert health["sklearn_version"] == health["runtime_sklearn_version"] == sklearn.__version__
    assert health["status"] == "ok"


# --------------------------------------------------------------------------
# The pin must cover the version actually running
# --------------------------------------------------------------------------


def test_pyproject_pins_scikit_learn_to_a_minor_range() -> None:
    """An open floor is what allowed the skew; assert the bound exists."""
    metadata = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    requirements = metadata["project"]["dependencies"]
    pin = next(item for item in requirements if item.startswith("scikit-learn"))

    assert "<" in pin, f"scikit-learn must carry an upper bound, got {pin!r}"

    lower = parse_version(re.search(r">=\s*([0-9.]+)", pin).group(1))
    upper = parse_version(re.search(r"<\s*([0-9.]+)", pin).group(1))
    running = parse_version(sklearn.__version__)

    assert lower <= running < upper, (
        f"Installed scikit-learn {sklearn.__version__} is outside the pinned range {pin!r}. "
        "Artifacts and runtime would disagree."
    )
    assert upper[:2] > lower[:2], f"Upper bound should exclude the next minor, got {pin!r}"


def test_artifact_affecting_dependencies_are_bounded() -> None:
    """joblib serialises the artifact and numpy arrays live inside it."""
    metadata = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    requirements = metadata["project"]["dependencies"]

    for package in ("joblib", "numpy", "pandas"):
        pin = next((item for item in requirements if item.startswith(package)), None)
        assert pin is not None, f"{package} should be a declared direct dependency"
        assert "<" in pin, f"{package} needs an upper bound, got {pin!r}"


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("recorded", "running", "expected"),
    [
        ("1.8.0", "1.8.0", VERSION_MATCH),
        ("1.8.0", "1.8.3", VERSION_PATCH_MISMATCH),
        ("1.8.3", "1.8.0", VERSION_PATCH_MISMATCH),
        ("1.8.0", "1.9.0", VERSION_INCOMPATIBLE),
        ("1.9.0", "1.8.0", VERSION_INCOMPATIBLE),
        ("1.8.0", "2.0.0", VERSION_INCOMPATIBLE),
        ("1.4.2", "1.8.0", VERSION_INCOMPATIBLE),
        (None, "1.8.0", VERSION_UNKNOWN),
        ("unknown", "1.8.0", VERSION_UNKNOWN),
        ("not-a-version", "1.8.0", VERSION_UNKNOWN),
    ],
)
def test_version_comparison_classification(recorded, running, expected) -> None:
    status, message = compare_sklearn_versions(recorded, running)
    assert status == expected
    assert message


def test_incompatible_message_names_both_versions_and_the_fix() -> None:
    _status, message = compare_sklearn_versions("1.8.0", "1.9.0")
    assert "1.8.0" in message and "1.9.0" in message
    assert "refuses to score" in message
    assert "Retrain" in message


def test_parse_version_handles_release_candidates_and_junk() -> None:
    assert parse_version("1.8.0") == (1, 8, 0)
    assert parse_version("1.8") == (1, 8, 0)
    assert parse_version("1.9.0rc1") == (1, 9, 0)
    assert parse_version("1.8.0.dev0") == (1, 8, 0)
    assert parse_version("") is None
    assert parse_version(None) is None
    assert parse_version("unknown") is None


# --------------------------------------------------------------------------
# The mismatch path: refuse to serve
# --------------------------------------------------------------------------


def _settings(pipeline, model_path: Path | None = None) -> ServiceSettings:
    return ServiceSettings(
        model_path=model_path or (pipeline.model_dir / "best_model.joblib"),
        preprocessor_path=pipeline.features_dir / "preprocessing_pipeline.joblib",
        feature_importance_path=pipeline.model_dir / "feature_importance.csv",
    )


@pytest.fixture
def skewed_model_path(pipeline, tmp_path) -> Path:
    """A real artifact whose recorded training version claims a different minor.

    Only the recorded field is altered - the pickle itself is written by the
    running scikit-learn, so this exercises the version check rather than an
    actual cross-version unpickle (which cannot be produced in one environment).
    """
    payload = joblib.load(pipeline.model_dir / "best_model.joblib")
    running = parse_version(sklearn.__version__)
    payload["sklearn_version"] = f"{running[0]}.{running[1] + 1}.0"

    destination = tmp_path / "skewed_model.joblib"
    joblib.dump(payload, destination)
    return destination


def test_version_mismatch_makes_the_service_degraded(pipeline, skewed_model_path) -> None:
    client = TestClient(create_app(_settings(pipeline, skewed_model_path)))
    health = client.get("/health").json()

    assert health["status"] == "degraded"
    assert health["model_loaded"] is False
    assert health["sklearn_version_status"] == VERSION_INCOMPATIBLE
    assert health["missing_artifacts"] == [], "The artifact exists; it is the version that is wrong"
    assert sklearn.__version__ in health["sklearn_version_message"]


def test_version_mismatch_refuses_to_score(pipeline, skewed_model_path) -> None:
    """A silently wrong risk score is worse than no score."""
    client = TestClient(create_app(_settings(pipeline, skewed_model_path)))
    response = client.post("/score", json={"tool": "crm_api", "action": "read_record"})

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["sklearn_version_status"] == VERSION_INCOMPATIBLE
    assert detail["model_loaded"] is False
    assert "refuses to score" in detail["sklearn_version_message"]


def test_patch_level_difference_is_tolerated(pipeline, tmp_path) -> None:
    """Patch releases do not change pickle layout; blocking them would be noise."""
    payload = joblib.load(pipeline.model_dir / "best_model.joblib")
    running = parse_version(sklearn.__version__)
    payload["sklearn_version"] = f"{running[0]}.{running[1]}.{running[2] + 7}"

    destination = tmp_path / "patch_skew_model.joblib"
    joblib.dump(payload, destination)

    client = TestClient(create_app(_settings(pipeline, destination)))
    health = client.get("/health").json()

    assert health["sklearn_version_status"] == VERSION_PATCH_MISMATCH
    assert health["status"] == "ok"
    assert health["model_loaded"] is True
    assert client.post("/score", json={"tool": "crm_api", "action": "read_record"}).status_code == 200


def test_artifact_without_a_recorded_version_still_serves(pipeline, tmp_path) -> None:
    """An artifact predating provenance capture is unknown, not incompatible."""
    payload = joblib.load(pipeline.model_dir / "best_model.joblib")
    payload.pop("sklearn_version", None)

    destination = tmp_path / "unstamped_model.joblib"
    joblib.dump(payload, destination)

    client = TestClient(create_app(_settings(pipeline, destination)))
    health = client.get("/health").json()

    assert health["sklearn_version_status"] == VERSION_UNKNOWN
    assert health["model_loaded"] is True
    assert client.post("/score", json={"tool": "crm_api", "action": "read_record"}).status_code == 200
