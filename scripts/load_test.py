from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from simulate_agent_actions import DEFAULT_BASE_URL, DEFAULT_SEED, generate_actions

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "reports" / "load_test_results.json"
DEFAULT_REQUESTS = 1000
DEFAULT_CONCURRENCY = 20
PAYLOAD_FIELDS = (
    "agent_id",
    "user_id",
    "user_role",
    "agent_role",
    "tool",
    "resource",
    "resource_sensitivity",
    "action",
    "timestamp",
)


@dataclass(frozen=True)
class RequestResult:
    status_code: int
    latency_ms: float
    decision: str
    risk_score: float | None
    tool: str
    scenario: str
    error: str = ""


async def main() -> int:
    args = parse_args()
    payloads = build_payloads(args.requests, args.seed)
    started = time.perf_counter()
    results = await run_load_test(
        base_url=args.base_url,
        payloads=payloads,
        concurrency=args.concurrency,
        timeout=args.timeout,
    )
    duration_seconds = time.perf_counter() - started
    report = build_report(args, results, duration_seconds)
    write_report(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["error_rate"] == 0 else 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Concurrent load test for AgentShield /v1/authorize.")
    parser.add_argument("--base-url", default=os.getenv("AGENTSHIELD_GATEWAY_URL", DEFAULT_BASE_URL), help="Gateway base URL.")
    parser.add_argument("--requests", type=int, default=DEFAULT_REQUESTS, help="Total requests to send.")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="Concurrent workers.")
    parser.add_argument("--timeout", type=float, default=10.0, help="Per-request timeout in seconds.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic payload seed.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="JSON report output path.")
    args = parser.parse_args()
    if args.requests <= 0:
        parser.error("--requests must be positive")
    if args.concurrency <= 0:
        parser.error("--concurrency must be positive")
    return args


def build_payloads(total: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    actions = generate_actions(max(total, 1000), rng)[:total]
    payloads: list[dict[str, Any]] = []
    for action in actions:
        payloads.append(
            {
                "scenario": action["scenario"],
                "payload": {field: action[field] for field in PAYLOAD_FIELDS},
            }
        )
    return payloads


async def run_load_test(base_url: str, payloads: list[dict[str, Any]], concurrency: int, timeout: float) -> list[RequestResult]:
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    for payload in payloads:
        await queue.put(payload)
    for _ in range(concurrency):
        await queue.put(None)

    results: list[RequestResult] = []
    lock = asyncio.Lock()

    # asyncio.to_thread() dispatches to the event loop's default executor, which
    # caps at min(32, os.cpu_count() + 4) threads. Below that cap the requested
    # concurrency is nominal rather than achieved, which silently understates
    # contention. Size the pool to the request explicitly so "concurrency N"
    # means N in-flight requests.
    executor = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="agentshield-load")
    loop = asyncio.get_running_loop()

    async def worker() -> None:
        while True:
            item = await queue.get()
            if item is None:
                queue.task_done()
                return
            result = await loop.run_in_executor(executor, send_authorize_request, base_url, item, timeout)
            async with lock:
                results.append(result)
            queue.task_done()

    try:
        workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
        await queue.join()
        await asyncio.gather(*workers)
    finally:
        executor.shutdown(wait=True)
    return results


def send_authorize_request(base_url: str, item: dict[str, Any], timeout: float) -> RequestResult:
    payload = item["payload"]
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    request = Request(
        base_url.rstrip("/") + "/v1/authorize",
        data=body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=timeout) as response:
            body_text = response.read().decode("utf-8")
            latency_ms = (time.perf_counter() - started) * 1000
            parsed = json.loads(body_text)
            return RequestResult(
                status_code=response.status,
                latency_ms=latency_ms,
                decision=str(parsed.get("decision", "")),
                risk_score=coerce_float(parsed.get("risk_score")),
                tool=str(payload["tool"]),
                scenario=str(item["scenario"]),
            )
    except HTTPError as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        return RequestResult(exc.code, latency_ms, "", None, str(payload["tool"]), str(item["scenario"]), exc.read().decode("utf-8", errors="replace"))
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        return RequestResult(0, latency_ms, "", None, str(payload["tool"]), str(item["scenario"]), str(exc))


def build_report(args: argparse.Namespace, results: list[RequestResult], duration_seconds: float) -> dict[str, Any]:
    total = len(results)
    successes = [result for result in results if 200 <= result.status_code < 300]
    errors = [result for result in results if result not in successes]
    latencies = [result.latency_ms for result in results]
    successful_latencies = [result.latency_ms for result in successes]
    status_codes = Counter(str(result.status_code) for result in results)
    decisions = Counter(result.decision or "missing" for result in successes)

    return {
        "base_url": args.base_url,
        "requests": args.requests,
        "concurrency": args.concurrency,
        "timeout_seconds": args.timeout,
        "duration_seconds": round(duration_seconds, 3),
        "requests_per_sec": round(total / duration_seconds, 3) if duration_seconds > 0 else 0,
        "successful_requests": len(successes),
        "failed_requests": len(errors),
        "error_rate": round(len(errors) / total, 6) if total else 0,
        "average_latency_ms": round(statistics.mean(latencies), 3) if latencies else 0,
        "successful_average_latency_ms": round(statistics.mean(successful_latencies), 3) if successful_latencies else 0,
        "p50_latency_ms": round(percentile(latencies, 50), 3),
        "p95_latency_ms": round(percentile(latencies, 95), 3),
        "p99_latency_ms": round(percentile(latencies, 99), 3),
        "max_latency_ms": round(max(latencies), 3) if latencies else 0,
        "status_codes": dict(sorted(status_codes.items())),
        "decisions": {key: decisions.get(key, 0) for key in ("allow", "deny", "escalate", "missing")},
        "highest_risk_tools": highest_risk_tools(successes),
        "scenarios": dict(sorted(Counter(result.scenario for result in results).items())),
        "errors_sample": [result.error for result in errors[:5]],
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil((pct / 100) * len(ordered)) - 1))
    return ordered[index]


def highest_risk_tools(results: list[RequestResult], limit: int = 5) -> list[dict[str, Any]]:
    by_tool: dict[str, list[float]] = {}
    for result in results:
        if result.risk_score is None:
            continue
        by_tool.setdefault(result.tool, []).append(result.risk_score)
    ranked = [
        {
            "tool": tool,
            "count": len(risks),
            "average_risk_score": round(sum(risks) / len(risks), 6),
            "max_risk_score": round(max(risks), 6),
        }
        for tool, risks in by_tool.items()
    ]
    ranked.sort(key=lambda item: (item["average_risk_score"], item["max_risk_score"], item["count"]), reverse=True)
    return ranked[:limit]


def coerce_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))