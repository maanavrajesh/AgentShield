"""The simulator must speak the dataset's taxonomy, not an invented one.

Before this was fixed the simulator sent `database_export`, `data_assistant`,
`customer_pii` and word sensitivities - none of which appear in the training
data. Every categorical input was out of vocabulary, so the risk scores in the
README measured the encoder's silence rather than the model.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pandas as pd
import pytest

ML_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ML_ROOT / "data" / "raw" / "agent_security_risk_scores.csv"
SIMULATOR_SOURCE = (ML_ROOT.parent / "scripts" / "simulate_agent_actions.py").read_text(encoding="utf-8")

CATEGORICAL_FIELDS = {
    "agent_role": "agent_role",
    "user_role": "user_role",
    "tool": "tool_requested",
    "resource": "resource_type",
    "action": "requested_action",
}


def test_default_base_url_matches_the_documented_gateway_port(simulator, monkeypatch) -> None:
    """README, frontend, and simulator must all point at 127.0.0.1:18080."""
    assert simulator.DEFAULT_BASE_URL == "http://127.0.0.1:18080"
    assert "localhost:8080" not in SIMULATOR_SOURCE

    monkeypatch.delenv("AGENTSHIELD_GATEWAY_URL", raising=False)
    monkeypatch.setattr(sys, "argv", ["simulate_agent_actions.py"])
    args = simulator.parse_args()
    assert args.base_url == "http://127.0.0.1:18080"


def test_count_guard_still_requires_a_thousand_actions(simulator, monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["simulate_agent_actions.py", "--count", "10"])
    with pytest.raises(SystemExit):
        simulator.parse_args()


def test_generated_actions_are_all_in_the_dataset_vocabulary(simulator) -> None:
    dataset = pd.read_csv(RAW_CSV)
    actions = simulator.generate_actions(1000, random.Random(simulator.DEFAULT_SEED))

    assert len(actions) == 1000
    for payload_field, dataset_column in CATEGORICAL_FIELDS.items():
        generated = {action[payload_field] for action in actions}
        known = set(dataset[dataset_column].unique())
        unknown = generated - known
        assert not unknown, f"'{payload_field}' emits values absent from '{dataset_column}': {sorted(unknown)}"


def test_sensitivity_uses_the_numeric_dataset_scale(simulator) -> None:
    actions = simulator.generate_actions(1000, random.Random(simulator.DEFAULT_SEED))
    values = {action["resource_sensitivity"] for action in actions}
    assert values <= {1, 2, 3, 4, 5}
    assert all(isinstance(value, int) for value in values)


def test_generation_is_deterministic_for_a_seed(simulator) -> None:
    first = simulator.generate_actions(1000, random.Random(simulator.DEFAULT_SEED))
    second = simulator.generate_actions(1000, random.Random(simulator.DEFAULT_SEED))
    assert first == second


def test_scenario_mix_structure_is_preserved(simulator) -> None:
    actions = simulator.generate_actions(1000, random.Random(simulator.DEFAULT_SEED))
    scenarios = {action["scenario"] for action in actions}
    assert scenarios == set(simulator.SCENARIO_MIX)

    counts = simulator.scenario_counts(1000)
    assert sum(counts.values()) == 1000
    assert counts["normal_support_workflow"] > counts["admin_legitimate_high_risk"]


def test_multistep_exfiltration_sequences_are_intact(simulator) -> None:
    actions = simulator.generate_actions(1000, random.Random(simulator.DEFAULT_SEED))
    steps = {
        action["sequence_step"]
        for action in actions
        if action["scenario"] == "suspicious_multistep_exfiltration"
    }
    assert len(steps) == 3


def test_vocabulary_drift_is_caught(simulator) -> None:
    """The taxonomy guard must actually fire when a scenario drifts."""
    actions = simulator.generate_actions(1000, random.Random(simulator.DEFAULT_SEED))
    actions[0]["tool"] = "database_export"

    try:
        simulator.assert_dataset_vocabulary(actions)
    except ValueError as error:
        assert "database_export" in str(error)
    else:  # pragma: no cover - only reached if the guard regresses
        raise AssertionError("assert_dataset_vocabulary did not reject an out-of-taxonomy tool")
