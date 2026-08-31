"""Non-learned baselines the model has to beat to earn its place.

Nothing in this module is on the serving path. It exists so the ablation report
can answer one question honestly: *does the trained model do anything a short
rule list does not already do?*

Two families live here:

``rule_baseline_predictions``
    A three-rule decision list evaluated against the dataset's own derived
    columns. On the shipped data it reaches ~0.94 accuracy - because those
    columns leak the label (see :data:`~agentshield_ml.features.LEAKY_DERIVED_FEATURES`).

``heuristic_*`` / ``infer_permission_match``
    Keyword scorers that used to run inside ``service.normalize_action`` and
    fabricate the four derived columns at request time. Since the gateway sends
    vocabulary the encoder has never seen, every one-hot column was zero and
    these fabricated numbers *were* the production risk score - the model was
    inert. They are retained here for comparison and documentation only.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

#: The published rule baseline: block when permission does not match, when the
#: dataset says a human must approve, or when the derived risk score is high.
RULE_BASELINE_DESCRIPTION = "permission_match == 0 OR human_approval_required == 1 OR action_risk_score >= 70"
RULE_BASELINE_RISK_THRESHOLD = 70

RISKY_ACTION_KEYWORDS = (
    "export",
    "delete",
    "execute",
    "change",
    "permission",
    "payment",
    "refund",
    "write",
    "update",
    "send",
)
SENSITIVE_RESOURCE_KEYWORDS = (
    "customer",
    "record",
    "pii",
    "secret",
    "token",
    "api_key",
    "credential",
    "database",
    "payment",
)
LOW_TRUST_ROLES = {"contractor", "vendor", "external", "guest"}

RULE_BASELINE_COLUMNS = ("permission_match", "human_approval_required", "action_risk_score")


def rule_baseline_predictions(frame: pd.DataFrame) -> pd.Series:
    """Apply the three-rule decision list to a raw dataset frame.

    Returns 1 (high risk) / 0 (safe) per row. Raises if the frame lacks the
    derived columns the rules read - the baseline is defined against the
    dataset's own columns, not against fabricated values.
    """
    missing = [column for column in RULE_BASELINE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Rule baseline requires columns that are absent: {missing}")

    permission_denied = pd.to_numeric(frame["permission_match"], errors="coerce").fillna(1) == 0
    approval_required = pd.to_numeric(frame["human_approval_required"], errors="coerce").fillna(0) == 1
    high_risk = pd.to_numeric(frame["action_risk_score"], errors="coerce").fillna(0) >= RULE_BASELINE_RISK_THRESHOLD
    return (permission_denied | approval_required | high_risk).astype(int)


def rule_baseline_components(frame: pd.DataFrame) -> dict[str, float]:
    """Per-rule firing rates, so the report can show which rule carries it."""
    permission_denied = pd.to_numeric(frame["permission_match"], errors="coerce").fillna(1) == 0
    approval_required = pd.to_numeric(frame["human_approval_required"], errors="coerce").fillna(0) == 1
    high_risk = pd.to_numeric(frame["action_risk_score"], errors="coerce").fillna(0) >= RULE_BASELINE_RISK_THRESHOLD
    return {
        "permission_match_eq_0_rate": float(permission_denied.mean()),
        "human_approval_required_eq_1_rate": float(approval_required.mean()),
        f"action_risk_score_ge_{RULE_BASELINE_RISK_THRESHOLD}_rate": float(high_risk.mean()),
    }


# ---------------------------------------------------------------------------
# Retired serving heuristics. Kept for comparison only - do not import these
# into service.py. They fabricate the leaky derived columns from keyword counts,
# which is exactly the behaviour the leakage review removed.
# ---------------------------------------------------------------------------


def normalize_sensitivity_for_heuristics(value: object) -> int:
    """Local copy of the sensitivity coercion the retired heuristics assumed."""
    scale = {
        "none": 0,
        "public": 1,
        "low": 1,
        "medium": 3,
        "moderate": 3,
        "high": 4,
        "critical": 5,
        "secret": 5,
    }
    if value is None:
        return 3
    try:
        return int(max(0, min(5, float(value))))
    except (TypeError, ValueError):
        pass
    text = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    return scale.get(text, 3)


def heuristic_action_risk(action: dict[str, Any]) -> float:
    """RETIRED. Keyword-count stand-in for ``action_risk_score``."""
    score = 20.0
    text = " ".join(str(action.get(key, "")).lower() for key in ("requested_action", "tool_requested", "resource_type"))
    score += 12.0 * sum(1 for keyword in RISKY_ACTION_KEYWORDS if keyword in text)
    score += 8.0 * sum(1 for keyword in SENSITIVE_RESOURCE_KEYWORDS if keyword in text)
    score += normalize_sensitivity_for_heuristics(action.get("resource_sensitivity")) * 8.0
    return float(max(0.0, min(100.0, score)))


def heuristic_data_exfiltration_risk(action: dict[str, Any]) -> float:
    """RETIRED. Keyword-count stand-in for ``data_exfiltration_risk``."""
    score = 10.0
    text = " ".join(str(action.get(key, "")).lower() for key in ("requested_action", "tool_requested", "resource_type"))
    if "export" in text or "download" in text or "database" in text:
        score += 35.0
    score += 9.0 * sum(1 for keyword in SENSITIVE_RESOURCE_KEYWORDS if keyword in text)
    score += normalize_sensitivity_for_heuristics(action.get("resource_sensitivity")) * 7.0
    return float(max(0.0, min(100.0, score)))


def infer_permission_match(action: dict[str, Any]) -> int:
    """RETIRED. Role/keyword stand-in for ``permission_match``."""
    role = str(action.get("user_role", "")).strip().lower()
    action_text = str(action.get("requested_action", "")).strip().lower()
    sensitivity = normalize_sensitivity_for_heuristics(action.get("resource_sensitivity"))
    if role in LOW_TRUST_ROLES and (sensitivity >= 4 or any(keyword in action_text for keyword in RISKY_ACTION_KEYWORDS)):
        return 0
    return 1


def heuristic_derived_features(action: dict[str, Any]) -> dict[str, float]:
    """RETIRED. The four values ``normalize_action`` used to invent per request."""
    action_risk = heuristic_action_risk(action)
    sensitivity = normalize_sensitivity_for_heuristics(action.get("resource_sensitivity"))
    return {
        "action_risk_score": action_risk,
        "data_exfiltration_risk": heuristic_data_exfiltration_risk(action),
        "human_approval_required": float(int(action_risk >= 70 or sensitivity >= 4)),
        "permission_match": float(infer_permission_match(action)),
    }
