"""Provenance helpers shared by the feature, training, and serving paths.

Every artifact AgentShield writes should be traceable back to the data and the
code that produced it. These helpers deliberately fail soft: a missing git
checkout or an unreadable file yields ``"unknown"`` rather than an exception, so
provenance capture can never break a training run.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

UNKNOWN = "unknown"

#: Bumped by hand whenever the feature contract or the serving payload changes
#: shape. Combined with the feature-schema hash to form ``model_version``.
MODEL_SCHEMA_VERSION = "0.2.0"


def utc_now_iso() -> str:
    """Current UTC time as an ISO 8601 string with a ``Z`` suffix."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file's bytes, or ``"unknown"`` when it cannot be read."""
    source = Path(path)
    if not source.exists() or not source.is_file():
        return UNKNOWN
    digest = hashlib.sha256()
    try:
        with source.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return UNKNOWN
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(payload: Any) -> str:
    """Stable hash of a JSON-serialisable payload (sorted keys, no whitespace)."""
    return sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str))


def feature_schema_sha256(feature_names: list[str]) -> str:
    """Hash of the ordered feature schema the model was trained against."""
    return sha256_json({"feature_names": list(feature_names)})


def git_sha(repo_dir: str | Path | None = None) -> str:
    """Short-circuiting ``git rev-parse HEAD``; ``"unknown"`` outside a checkout."""
    directory = Path(repo_dir) if repo_dir else Path(__file__).resolve().parent
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(directory),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return UNKNOWN
    if completed.returncode != 0:
        return UNKNOWN
    return completed.stdout.strip() or UNKNOWN


def build_model_version(feature_schema_hash: str, schema_version: str = MODEL_SCHEMA_VERSION) -> str:
    """Deterministic model version: schema version + feature-schema fingerprint.

    Deterministic on purpose - two runs over the same data and code produce the
    same version string, so the determinism tests can assert on it.
    """
    fingerprint = (feature_schema_hash or UNKNOWN)[:12]
    return f"{schema_version}+{fingerprint}"


def sklearn_version() -> str:
    try:
        import sklearn

        return str(sklearn.__version__)
    except Exception:  # pragma: no cover - sklearn is a hard dependency
        return UNKNOWN


# --- scikit-learn artifact compatibility -----------------------------------
#
# Estimators are unpickled at service start. scikit-learn does not support
# unpickling across a minor version: it emits InconsistentVersionWarning and the
# reconstructed object may be subtly wrong rather than failing outright. A
# mis-loaded tree ensemble would keep returning scores - just wrong ones. The
# training version is recorded in the artifact, so the mismatch is detectable;
# these helpers are what turn it into a refusal instead of a warning.

VERSION_MATCH = "match"
VERSION_PATCH_MISMATCH = "patch_mismatch"
VERSION_INCOMPATIBLE = "incompatible"
VERSION_UNKNOWN = "unknown"


def parse_version(text: str | None) -> tuple[int, int, int] | None:
    """Parse ``major.minor.patch`` leniently. Returns ``None`` if unparseable."""
    if not text or text == UNKNOWN:
        return None
    parts: list[int] = []
    for chunk in str(text).split(".")[:3]:
        digits = ""
        for character in chunk:
            if not character.isdigit():
                break
            digits += character
        if not digits:
            break
        parts.append(int(digits))
    if not parts:
        return None
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def compare_sklearn_versions(recorded: str | None, running: str | None = None) -> tuple[str, str]:
    """Classify an artifact's training version against the running one.

    Returns ``(status, message)`` where status is one of ``match``,
    ``patch_mismatch`` (tolerated - patch releases do not change pickle
    layout), ``incompatible`` (major/minor differ - refuse to serve), or
    ``unknown`` (a version could not be parsed, e.g. an artifact predating
    provenance capture).
    """
    running = running if running is not None else sklearn_version()

    recorded_parts = parse_version(recorded)
    running_parts = parse_version(running)
    if recorded_parts is None or running_parts is None:
        return (
            VERSION_UNKNOWN,
            f"Could not determine scikit-learn compatibility (artifact recorded {recorded!r}, "
            f"runtime reports {running!r}). Retrain to stamp a version into the artifact.",
        )

    if recorded_parts == running_parts:
        return VERSION_MATCH, f"Artifact and runtime both use scikit-learn {running}."

    if recorded_parts[:2] == running_parts[:2]:
        return (
            VERSION_PATCH_MISMATCH,
            f"Artifact was trained with scikit-learn {recorded} but the runtime has {running}. "
            "Patch releases do not change the pickle layout, so this is tolerated.",
        )

    return (
        VERSION_INCOMPATIBLE,
        f"Artifact was trained with scikit-learn {recorded} but the runtime has {running}. "
        "Unpickling an estimator across a minor version is unsupported and can load a "
        "silently wrong model, so this service refuses to score. Retrain the artifacts with "
        f"{running}, or install scikit-learn {recorded}.",
    )
