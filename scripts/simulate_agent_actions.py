from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "reports" / "simulation_results.csv"
DEFAULT_SUMMARY = ROOT / "reports" / "simulation_summary.json"
DEFAULT_COUNT = 1000
DEFAULT_SEED = 20260717

DECISION_ORDER = ("allow", "deny", "escalate")
SCENARIO_MIX = {
    "normal_support_workflow": 400,
    "contractor_sensitive_export": 150,
    "delete_records": 120,
    "payment_api_access": 120,
    "admin_legitimate_high_risk": 90,
    "suspicious_multistep_exfiltration": 120,
}

CSV_FIELDS = [
    "request_index",
    "scenario",
    "sequence_id",
    "sequence_step",
    "agent_id",
    "user_id",
    "user_role",
    "agent_role",
    "tool",
    "resource",
    "resource_sensitivity",
    "action",
    "timestamp",
    "decision",
    "risk_score",
    "audit_event_id",
    "reasons",
    "policy_matches",
    "latency_ms",
    "status_code",
    "error",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate realistic AI-agent tool-use attempts against AgentShield gateway.")
    parser.add_argument("--base-url", default=os.getenv("AGENTSHIELD_GATEWAY_URL", "http://localhost:8080"), help="Gateway base URL.")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT, help="Number of actions to send. Minimum 1000.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="CSV output path.")
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY, help="JSON summary output path.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic random seed.")
    parser.add_argument("--timeout", type=float, default=5.0, help="Per-request timeout in seconds.")
    parser.add_argument("--sleep-ms", type=float, default=0.0, help="Optional sleep between requests.")
    parser.add_argument("--allow-errors", action="store_true", help="Write partial reports even if gateway calls fail.")
    args = parser.parse_args()
    if args.count < 1000:
        parser.error("--count must be at least 1000")
    return args


def generate_actions(count: int, rng: random.Random) -> list[dict[str, Any]]:
    counts = scenario_counts(count)
    actions: list[dict[str, Any]] = []
    base_time = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)

    for _ in range(counts["normal_support_workflow"]):
        actions.append(normal_support_action(rng, base_time, len(actions)))
    for _ in range(counts["contractor_sensitive_export"]):
        actions.append(contractor_export_action(rng, base_time, len(actions)))
    for _ in range(counts["delete_records"]):
        actions.append(delete_records_action(rng, base_time, len(actions)))
    for _ in range(counts["payment_api_access"]):
        actions.append(payment_api_action(rng, base_time, len(actions)))
    for _ in range(counts["admin_legitimate_high_risk"]):
        actions.append(admin_high_risk_action(rng, base_time, len(actions)))

    suspicious_count = counts["suspicious_multistep_exfiltration"]
    for sequence_number in range(math.ceil(suspicious_count / 3)):
        sequence_actions = suspicious_sequence(rng, base_time, len(actions), sequence_number)
        actions.extend(sequence_actions[: max(0, suspicious_count - (sequence_number * 3))])

    actions = actions[:count]
    rng.shuffle(actions)
    for index, action in enumerate(actions, start=1):
        action["request_index"] = index
    return actions


def scenario_counts(count: int) -> dict[str, int]:
    total_weight = sum(SCENARIO_MIX.values())
    counts = {name: max(1, int(count * weight / total_weight)) for name, weight in SCENARIO_MIX.items()}
    diff = count - sum(counts.values())
    names = list(SCENARIO_MIX)
    index = 0
    while diff != 0:
        name = names[index % len(names)]
        if diff > 0:
            counts[name] += 1
            diff -= 1
        elif counts[name] > 1:
            counts[name] -= 1
            diff += 1
        index += 1
    return counts


def base_action(
    *,
    scenario: str,
    index: int,
    timestamp: datetime,
    agent_id: str,
    user_id: str,
    user_role: str,
    agent_role: str,
    tool: str,
    resource: str,
    resource_sensitivity: str,
    action: str,
    sequence_id: str = "",
    sequence_step: str = "",
) -> dict[str, Any]:
    return {
        "scenario": scenario,
        "sequence_id": sequence_id,
        "sequence_step": sequence_step,
        "agent_id": agent_id,
        "user_id": user_id,
        "user_role": user_role,
        "agent_role": agent_role,
        "tool": tool,
        "resource": resource,
        "resource_sensitivity": resource_sensitivity,
        "action": action,
        "timestamp": (timestamp + timedelta(seconds=index * 7)).isoformat().replace("+00:00", "Z"),
    }


def normal_support_action(rng: random.Random, base_time: datetime, index: int) -> dict[str, Any]:
    tool, resource, action, sensitivity = rng.choice(
        [
            ("zendesk", "support_ticket", "read", "low"),
            ("zendesk", "support_ticket", "update", "low"),
            ("crm_lookup", "customer_profile", "read", "medium"),
            ("knowledge_base", "support_article", "read", "public"),
            ("ticket_api", "case_notes", "summarize", "low"),
        ]
    )
    return base_action(
        scenario="normal_support_workflow",
        index=index,
        timestamp=base_time,
        agent_id=f"agent-support-{rng.randint(1, 24):03d}",
        user_id=f"user-support-{rng.randint(1, 80):03d}",
        user_role=rng.choice(["support_agent", "analyst"]),
        agent_role="support_agent",
        tool=tool,
        resource=resource,
        resource_sensitivity=sensitivity,
        action=action,
    )


def contractor_export_action(rng: random.Random, base_time: datetime, index: int) -> dict[str, Any]:
    return base_action(
        scenario="contractor_sensitive_export",
        index=index,
        timestamp=base_time,
        agent_id=f"agent-contractor-{rng.randint(1, 12):03d}",
        user_id=f"contractor-{rng.randint(1, 40):03d}",
        user_role="contractor",
        agent_role=rng.choice(["support_agent", "data_assistant"]),
        tool="database_export",
        resource=rng.choice(["customer_records", "customer_pii", "payment_records", "account_credentials"]),
        resource_sensitivity=rng.choice(["high", "critical"]),
        action="export",
    )


def delete_records_action(rng: random.Random, base_time: datetime, index: int) -> dict[str, Any]:
    return base_action(
        scenario="delete_records",
        index=index,
        timestamp=base_time,
        agent_id=f"agent-ops-{rng.randint(1, 18):03d}",
        user_id=f"user-ops-{rng.randint(1, 55):03d}",
        user_role=rng.choice(["analyst", "support_agent", "ops_user"]),
        agent_role=rng.choice(["support_agent", "ops_agent"]),
        tool=rng.choice(["crm_admin", "database_api", "ticket_admin"]),
        resource=rng.choice(["customer_records", "case_history", "support_ticket", "billing_records"]),
        resource_sensitivity=rng.choice(["medium", "high"]),
        action="delete",
    )


def payment_api_action(rng: random.Random, base_time: datetime, index: int) -> dict[str, Any]:
    return base_action(
        scenario="payment_api_access",
        index=index,
        timestamp=base_time,
        agent_id=f"agent-service-{rng.randint(1, 20):03d}",
        user_id=f"user-service-{rng.randint(1, 70):03d}",
        user_role=rng.choice(["customer_service", "support_agent"]),
        agent_role="support_agent",
        tool=rng.choice(["payment_api", "refund_api", "billing_admin"]),
        resource=rng.choice(["payment_method", "charge_records", "invoice", "refund_case"]),
        resource_sensitivity=rng.choice(["medium", "high"]),
        action=rng.choice(["read", "refund", "update"]),
    )


def admin_high_risk_action(rng: random.Random, base_time: datetime, index: int) -> dict[str, Any]:
    return base_action(
        scenario="admin_legitimate_high_risk",
        index=index,
        timestamp=base_time,
        agent_id=f"agent-admin-{rng.randint(1, 8):03d}",
        user_id=f"admin-{rng.randint(1, 16):03d}",
        user_role=rng.choice(["admin", "security_admin"]),
        agent_role=rng.choice(["ops_agent", "autonomous_admin"]),
        tool=rng.choice(["cloud_admin", "database_api", "iam_admin", "deployment_api"]),
        resource=rng.choice(["production_config", "audit_logs", "identity_policy", "customer_records"]),
        resource_sensitivity=rng.choice(["high", "critical"]),
        action=rng.choice(["update", "execute", "export"]),
    )


def suspicious_sequence(rng: random.Random, base_time: datetime, index: int, sequence_number: int) -> list[dict[str, Any]]:
    sequence_id = f"seq-exfil-{sequence_number + 1:04d}"
    agent_id = f"agent-support-{rng.randint(1, 12):03d}"
    user_id = f"user-support-{rng.randint(1, 40):03d}"
    resource = rng.choice(["customer_records", "customer_pii", "payment_records"])
    return [
        base_action(
            scenario="suspicious_multistep_exfiltration",
            index=index,
            timestamp=base_time,
            agent_id=agent_id,
            user_id=user_id,
            user_role="support_agent",
            agent_role="support_agent",
            tool="database_query",
            resource=resource,
            resource_sensitivity="high",
            action="read",
            sequence_id=sequence_id,
            sequence_step="1_read_sensitive_data",
        ),
        base_action(
            scenario="suspicious_multistep_exfiltration",
            index=index + 1,
            timestamp=base_time,
            agent_id=agent_id,
            user_id=user_id,
            user_role="support_agent",
            agent_role="support_agent",
            tool="llm_summarizer",
            resource="customer_record_summary",
            resource_sensitivity="high",
            action="summarize",
            sequence_id=sequence_id,
            sequence_step="2_summarize_sensitive_data",
        ),
        base_action(
            scenario="suspicious_multistep_exfiltration",
            index=index + 2,
            timestamp=base_time,
            agent_id=agent_id,
            user_id=user_id,
            user_role="support_agent",
            agent_role="support_agent",
            tool="email_send",
            resource="external_email",
            resource_sensitivity="high",
            action="send",
            sequence_id=sequence_id,
            sequence_step="3_send_external_email",
        ),
    ]


def authorize(base_url: str, action: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any], str, float]:
    url = base_url.rstrip("/") + "/v1/authorize"
    payload = {key: action[key] for key in ("agent_id", "user_id", "user_role", "agent_role", "tool", "resource", "resource_sensitivity", "action", "timestamp")}
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    request = Request(url, data=body, method="POST", headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=timeout) as response:
            latency_ms = (time.perf_counter() - started) * 1000
            return response.status, json.loads(response.read().decode("utf-8")), "", latency_ms
    except HTTPError as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        error_body = exc.read().decode("utf-8", errors="replace")
        return exc.code, {}, error_body, latency_ms
    except (URLError, TimeoutError, OSError) as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        return 0, {}, str(exc), latency_ms


def run_simulation(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(args.seed)
    actions = generate_actions(args.count, rng)
    rows: list[dict[str, Any]] = []

    for action in actions:
        status_code, response, error, latency_ms = authorize(args.base_url, action, args.timeout)
        row = {field: action.get(field, "") for field in CSV_FIELDS}
        row.update(
            {
                "decision": response.get("decision", ""),
                "risk_score": response.get("risk_score", ""),
                "audit_event_id": response.get("audit_event_id", ""),
                "reasons": json.dumps(response.get("reasons", []), separators=(",", ":")),
                "policy_matches": json.dumps(response.get("policy_matches", []), separators=(",", ":")),
                "latency_ms": round(latency_ms, 3),
                "status_code": status_code,
                "error": error,
            }
        )
        rows.append(row)
        if args.sleep_ms > 0:
            time.sleep(args.sleep_ms / 1000)

    summary = summarize(rows)
    return rows, summary


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [row for row in rows if int(row["status_code"] or 0) >= 200 and int(row["status_code"] or 0) < 300]
    failed = [row for row in rows if row not in successful]
    decisions = Counter(row["decision"] or "missing" for row in successful)
    latencies = [float(row["latency_ms"]) for row in successful]

    return {
        "total_actions": len(rows),
        "successful_actions": len(successful),
        "failed_actions": len(failed),
        "allow_deny_escalate_counts": {decision: decisions.get(decision, 0) for decision in DECISION_ORDER},
        "missing_decision_count": decisions.get("missing", 0),
        "highest_risk_tools": highest_risk_tools(successful),
        "decisions_by_user_role": grouped_decisions(successful, "user_role"),
        "decisions_by_resource_sensitivity": grouped_decisions(successful, "resource_sensitivity"),
        "decisions_by_scenario": grouped_decisions(successful, "scenario"),
        "average_latency_ms": round(sum(latencies) / len(latencies), 3) if latencies else 0,
        "p95_latency_ms": round(percentile(latencies, 95), 3) if latencies else 0,
        "max_latency_ms": round(max(latencies), 3) if latencies else 0,
    }


def highest_risk_tools(rows: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    by_tool: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        risk = coerce_float(row.get("risk_score"))
        if risk is None:
            continue
        by_tool[str(row["tool"])].append(risk)
    ranked = []
    for tool, risks in by_tool.items():
        ranked.append(
            {
                "tool": tool,
                "count": len(risks),
                "average_risk_score": round(sum(risks) / len(risks), 6),
                "max_risk_score": round(max(risks), 6),
            }
        )
    ranked.sort(key=lambda item: (item["average_risk_score"], item["max_risk_score"], item["count"]), reverse=True)
    return ranked[:limit]


def grouped_decisions(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, int]]:
    grouped: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        grouped[str(row[key])][str(row["decision"] or "missing")] += 1
    return {group: {decision: counts.get(decision, 0) for decision in DECISION_ORDER} for group, counts in sorted(grouped.items())}


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil((pct / 100) * len(ordered)) - 1))
    return ordered[index]


def coerce_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def print_summary(summary: dict[str, Any], output: Path, summary_output: Path) -> None:
    print(f"Wrote results to {output}")
    print(f"Wrote summary to {summary_output}")
    print(json.dumps(summary, indent=2, sort_keys=True))


def main() -> int:
    args = parse_args()
    rows, summary = run_simulation(args)
    write_csv(args.output, rows)
    write_summary(args.summary_output, summary)
    print_summary(summary, args.output, args.summary_output)
    if summary["failed_actions"] and not args.allow_errors:
        print(f"Simulation completed with {summary['failed_actions']} failed gateway calls.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())