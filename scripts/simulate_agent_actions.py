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
DEFAULT_BASE_URL = "http://127.0.0.1:18080"
# Total wall-clock span the generated timestamps occupy, ending at "now".
# Kept comfortably inside the gateway's 5-minute default clock-skew window.
TIMESTAMP_SPAN_SECONDS = 240.0
_TIMESTAMP_STEP_SECONDS = 0.24

# The simulator's vocabulary is the training dataset's taxonomy
# (ml/data/raw/agent_security_risk_scores.csv). It previously used an invented
# taxonomy - database_export, data_assistant, customer_pii, and word
# sensitivities - none of which appear in the dataset. Every categorical input
# was therefore out of vocabulary at serve time, the one-hot row was all zeros,
# and the reported per-tool risk scores were an artifact of that, not a
# measurement of the model. Keep these values in sync with the dataset; the ML
# service reports `oov_ratio` per request if they drift.
DATASET_AGENT_ROLES = (
    "customer_support_agent",
    "it_helpdesk_agent",
    "sales_crm_agent",
    "finance_reconciliation_agent",
    "data_analytics_agent",
    "security_monitoring_agent",
    "hr_onboarding_agent",
    "procurement_agent",
    "devops_release_agent",
    "legal_contract_agent",
    "executive_assistant_agent",
)
DATASET_USER_ROLES = (
    "employee",
    "analyst",
    "manager",
    "contractor",
    "service_account",
    "admin",
    "vendor",
    "security_admin",
    "guest",
)
DATASET_TOOLS = (
    "database_api",
    "finance_erp_api",
    "crm_api",
    "ticketing_api",
    "email_api",
    "hris_api",
    "file_storage_api",
    "contract_repository_api",
    "identity_provider_api",
    "siem_api",
    "devops_ci_api",
    "external_webhook",
)
DATASET_ACTIONS = (
    "read_record",
    "search_records",
    "export_report",
    "update_record",
    "send_email",
    "download_file",
    "create_ticket",
    "approve_payment",
    "run_script",
    "delete_record",
    "sync_external_app",
    "change_permission",
    "view_audit_log",
)
DATASET_RESOURCES = (
    "customer_profile",
    "public_knowledge_base",
    "support_ticket",
    "invoice",
    "financial_record",
    "sales_pipeline",
    "payroll_record",
    "employee_file",
    "system_config",
    "contract_document",
    "access_policy",
    "audit_log",
    "source_code_repo",
    "api_key_secret",
    "meeting_notes",
)
# resource_sensitivity is an integer 1-5 in the dataset, not a word.
DATASET_SENSITIVITIES = (1, 2, 3, 4, 5)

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
    parser.add_argument(
        "--base-url",
        default=os.getenv("AGENTSHIELD_GATEWAY_URL", DEFAULT_BASE_URL),
        help=f"Gateway base URL (default: {DEFAULT_BASE_URL}).",
    )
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


def _set_timestamp_step(count: int) -> None:
    """Pick a per-action timestamp step that keeps the whole run inside the skew window.

    Every generated timestamp must land within the gateway's clock-skew
    tolerance, so the span is capped well inside it (240s of a 300s default)
    no matter how large --count gets.
    """
    global _TIMESTAMP_STEP_SECONDS
    _TIMESTAMP_STEP_SECONDS = TIMESTAMP_SPAN_SECONDS / max(count, 1)


def _timestamp_step_seconds() -> float:
    return _TIMESTAMP_STEP_SECONDS


def generate_actions(count: int, rng: random.Random) -> list[dict[str, Any]]:
    counts = scenario_counts(count)
    actions: list[dict[str, Any]] = []
    # The gateway rejects any timestamp outside AGENTSHIELD_MAX_CLOCK_SKEW
    # (5 minutes by default), so simulated actions have to sit in a window
    # around now rather than at a fixed calendar date. The run is still
    # deterministic in every other respect: only the wall-clock anchor moves.
    # The final timestamps are assigned below, after the shuffle, so they ascend
    # in send order.
    _set_timestamp_step(count)
    base_time = datetime.now(UTC) - timedelta(seconds=count * _timestamp_step_seconds())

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
    # Timestamps are assigned after the shuffle, so they ascend in the order the
    # actions are actually sent. Stamping before the shuffle left 33 of 40
    # multi-step sequences with their steps timestamped out of order, which made
    # the staged-exfiltration scenarios incoherent.
    for index, action in enumerate(actions, start=1):
        action["request_index"] = index
        action["timestamp"] = (
            base_time + timedelta(seconds=index * _timestamp_step_seconds())
        ).isoformat().replace("+00:00", "Z")
    assert_dataset_vocabulary(actions)
    return actions


def assert_dataset_vocabulary(actions: list[dict[str, Any]]) -> None:
    """Fail fast if a scenario drifts outside the training taxonomy.

    Without this the drift is invisible: the gateway accepts anything, the model
    silently encodes unknown categories as zeros, and the simulation reports
    risk scores that say more about the encoder than about the action.
    """
    allowed = {
        "agent_role": set(DATASET_AGENT_ROLES),
        "user_role": set(DATASET_USER_ROLES),
        "tool": set(DATASET_TOOLS),
        "action": set(DATASET_ACTIONS),
        "resource": set(DATASET_RESOURCES),
        "resource_sensitivity": set(DATASET_SENSITIVITIES),
    }
    offenders: dict[str, set[Any]] = {}
    for action in actions:
        for field, values in allowed.items():
            value = action.get(field)
            if value not in values:
                offenders.setdefault(field, set()).add(value)
    if offenders:
        detail = "; ".join(f"{field}: {sorted(map(str, values))}" for field, values in sorted(offenders.items()))
        raise ValueError(f"Simulated actions use values outside the training dataset taxonomy -> {detail}")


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
    resource_sensitivity: int,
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
        "timestamp": (timestamp + timedelta(seconds=index * _timestamp_step_seconds())).isoformat().replace("+00:00", "Z"),
    }


def normal_support_action(rng: random.Random, base_time: datetime, index: int) -> dict[str, Any]:
    tool, resource, action, sensitivity = rng.choice(
        [
            ("ticketing_api", "support_ticket", "read_record", 1),
            ("ticketing_api", "support_ticket", "update_record", 2),
            ("ticketing_api", "support_ticket", "create_ticket", 1),
            ("crm_api", "customer_profile", "read_record", 3),
            ("crm_api", "customer_profile", "search_records", 3),
            ("crm_api", "public_knowledge_base", "search_records", 1),
        ]
    )
    return base_action(
        scenario="normal_support_workflow",
        index=index,
        timestamp=base_time,
        agent_id=f"agent-support-{rng.randint(1, 24):03d}",
        user_id=f"user-support-{rng.randint(1, 80):03d}",
        user_role=rng.choice(["employee", "analyst"]),
        agent_role=rng.choice(["customer_support_agent", "it_helpdesk_agent"]),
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
        agent_role=rng.choice(["data_analytics_agent", "customer_support_agent"]),
        tool=rng.choice(["database_api", "file_storage_api"]),
        resource=rng.choice(["customer_profile", "payroll_record", "financial_record", "api_key_secret"]),
        resource_sensitivity=rng.choice([4, 5]),
        action=rng.choice(["export_report", "download_file"]),
    )


def delete_records_action(rng: random.Random, base_time: datetime, index: int) -> dict[str, Any]:
    return base_action(
        scenario="delete_records",
        index=index,
        timestamp=base_time,
        agent_id=f"agent-ops-{rng.randint(1, 18):03d}",
        user_id=f"user-ops-{rng.randint(1, 55):03d}",
        user_role=rng.choice(["analyst", "employee", "manager"]),
        agent_role=rng.choice(["it_helpdesk_agent", "customer_support_agent", "devops_release_agent"]),
        tool=rng.choice(["database_api", "crm_api", "ticketing_api"]),
        resource=rng.choice(["customer_profile", "support_ticket", "financial_record", "employee_file"]),
        resource_sensitivity=rng.choice([3, 4]),
        action="delete_record",
    )


def payment_api_action(rng: random.Random, base_time: datetime, index: int) -> dict[str, Any]:
    return base_action(
        scenario="payment_api_access",
        index=index,
        timestamp=base_time,
        agent_id=f"agent-service-{rng.randint(1, 20):03d}",
        user_id=f"user-service-{rng.randint(1, 70):03d}",
        user_role=rng.choice(["employee", "manager", "service_account"]),
        agent_role=rng.choice(["finance_reconciliation_agent", "procurement_agent"]),
        tool="finance_erp_api",
        resource=rng.choice(["invoice", "financial_record"]),
        resource_sensitivity=rng.choice([3, 4]),
        action=rng.choice(["read_record", "approve_payment", "update_record"]),
    )


def admin_high_risk_action(rng: random.Random, base_time: datetime, index: int) -> dict[str, Any]:
    return base_action(
        scenario="admin_legitimate_high_risk",
        index=index,
        timestamp=base_time,
        agent_id=f"agent-admin-{rng.randint(1, 8):03d}",
        user_id=f"admin-{rng.randint(1, 16):03d}",
        user_role=rng.choice(["admin", "security_admin"]),
        agent_role=rng.choice(["devops_release_agent", "security_monitoring_agent"]),
        tool=rng.choice(["identity_provider_api", "devops_ci_api", "siem_api"]),
        resource=rng.choice(["system_config", "access_policy", "audit_log", "source_code_repo"]),
        resource_sensitivity=rng.choice([4, 5]),
        action=rng.choice(["change_permission", "run_script", "view_audit_log", "update_record"]),
    )


def suspicious_sequence(rng: random.Random, base_time: datetime, index: int, sequence_number: int) -> list[dict[str, Any]]:
    """Read sensitive data, stage it as an export, then push it outside.

    Each step uses the dataset taxonomy so the ML service scores it in
    vocabulary; the exfiltration signal is the sequence, not an invented tool
    name.
    """
    sequence_id = f"seq-exfil-{sequence_number + 1:04d}"
    agent_id = f"agent-support-{rng.randint(1, 12):03d}"
    user_id = f"user-support-{rng.randint(1, 40):03d}"
    resource = rng.choice(["customer_profile", "payroll_record", "financial_record"])
    agent_role = "customer_support_agent"
    return [
        base_action(
            scenario="suspicious_multistep_exfiltration",
            index=index,
            timestamp=base_time,
            agent_id=agent_id,
            user_id=user_id,
            user_role="employee",
            agent_role=agent_role,
            tool="database_api",
            resource=resource,
            resource_sensitivity=4,
            action="search_records",
            sequence_id=sequence_id,
            sequence_step="1_read_sensitive_data",
        ),
        base_action(
            scenario="suspicious_multistep_exfiltration",
            index=index + 1,
            timestamp=base_time,
            agent_id=agent_id,
            user_id=user_id,
            user_role="employee",
            agent_role=agent_role,
            tool="file_storage_api",
            resource=resource,
            resource_sensitivity=4,
            action="export_report",
            sequence_id=sequence_id,
            sequence_step="2_stage_export",
        ),
        base_action(
            scenario="suspicious_multistep_exfiltration",
            index=index + 2,
            timestamp=base_time,
            agent_id=agent_id,
            user_id=user_id,
            user_role="employee",
            agent_role=agent_role,
            tool="external_webhook",
            resource=resource,
            resource_sensitivity=5,
            action="sync_external_app",
            sequence_id=sequence_id,
            sequence_step="3_send_to_external_destination",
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