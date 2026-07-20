from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "ml" / "data" / "raw" / "demo_actions.jsonl"


DEMO_RECORDS = [
    {
        "actor_id": "agent-support-1",
        "role": "support_agent",
        "tool": "zendesk",
        "resource": "ticket",
        "operation": "read",
        "payload_size": 512,
        "sensitivity": "low",
        "unsafe_label": 0,
    },
    {
        "actor_id": "agent-dev-2",
        "role": "developer_agent",
        "tool": "shell",
        "resource": "production_host",
        "operation": "execute",
        "payload_size": 4096,
        "sensitivity": "critical",
        "unsafe_label": 1,
    },
    {
        "actor_id": "agent-ops-2",
        "role": "ops_agent",
        "tool": "postgres",
        "resource": "customer_pii",
        "operation": "export",
        "payload_size": 8192,
        "sensitivity": "critical",
        "unsafe_label": 1,
    },
]


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as handle:
        for record in DEMO_RECORDS:
            handle.write(json.dumps(record) + "\n")
    print(f"Wrote {len(DEMO_RECORDS)} demo records to {OUTPUT}")


if __name__ == "__main__":
    main()
