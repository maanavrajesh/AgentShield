# AgentShield Measured Metrics

Every number in this file was produced by running the commands shown against the
committed code. Nothing here is estimated or carried over from an earlier run.

**Measured:** 2026-08-31
**Host:** AMD Ryzen 9 6900HS Creator Edition, 16 logical cores, Windows 11 (10.0.22000)
**Toolchain:** Go 1.26.4 · Python 3.14.6 · Node 22.23.2 · Docker 29.4.2 · PostgreSQL 16.14
**Topology:** all four services under `docker compose`, gateway published on host port 18080

A note on reading these: the three groups below measure *different things* and are
not comparable to one another. The hash-chain benchmark is pure in-memory
recomputation with no I/O. The simulation is sequential end-to-end HTTP including
a model call and a database write. The load test is the same path under
concurrency. Quoting any one of them as "AgentShield's throughput" would be wrong.

---

## 1. Hash-chain verification (in-memory, no database or API I/O)

```
cd gateway && go test ./internal/audit/ -run '^$' -bench BenchmarkVerifyChainRecords -benchmem -benchtime=10x -count=3
```

`VerifyChainRecords` is a pure function over a `[]types.AuditEventRecord` already
in memory. It recomputes every event hash and checks each link. **It performs no
database access**, so this measures hashing speed, not audit throughput.

| Events | Time/op | Throughput | Memory/op | Allocs/op |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 3.40–3.78 ms | 265K–294K events/sec | 1.75 MB | 10,005 |
| 10,000 | 36.4–52.4 ms | 191K–275K events/sec | 17.5 MB | 100,054 |
| 100,000 | 401–415 ms | 241K–249K events/sec | 174 MB | 1,000,073 |

Three runs of 10 iterations each; ranges are the spread across runs.

**Memory scales linearly with chain length** — 174 MB to verify 100K events. This
is why full-chain verification is an administrative operation and why
`/v1/audit/verify` streams in batches rather than materializing the table.

## 2. End-to-end authorization, sequential (concurrency 1)

```
python scripts/simulate_agent_actions.py --base-url http://127.0.0.1:18080 --count 1000
```

1,000 actions issued one at a time, each a full round trip: HTTP → model scoring →
policy evaluation → hash-chained PostgreSQL insert.

| Metric | 1 scoring worker, empty chain | 4 workers (shipped), ~765-event chain |
| --- | ---: | ---: |
| Total actions | 1,000 | 1,000 |
| Successful / failed | 1,000 / 0 | 1,000 / 0 |
| Average latency | 45.4 ms | 87.4 ms |
| P95 latency | 64.2 ms | 115.5 ms |
| Max latency | 117.3 ms | 185.6 ms |
| Effective throughput | ~22 req/s | ~11 req/s |

Both columns are real runs; the right-hand one is the shipped configuration.
Sequential traffic gains nothing from multiple scoring workers — only one is busy
at a time — while the extra worker processes compete for CPU with the load
generator on the same 16-core host, so per-request latency rises. The workers pay
off under concurrency (§3), which is what they exist for.

**Decision distribution** (shipped policy, 4 workers):

| Decision | Count |
| --- | ---: |
| allow | 208 |
| deny | 150 |
| escalate | 642 |

The 150 denies are all `contractor-database-export-deny` and are model-independent —
they come from the deterministic policy rule, not the risk score. Before the
policy rules were rewritten this run produced **zero** denies, because three of
six rules keyed on vocabulary the system never emits.

## 3. End-to-end authorization, concurrent

```
python scripts/load_test.py --base-url http://127.0.0.1:18080 --requests 1000 --concurrency 20 --timeout 10
```

The load generator sizes its own thread pool to the requested concurrency, so
"concurrency 20" means 20 genuinely in-flight requests. (It previously relied on
`asyncio.to_thread`, whose default executor caps at `min(32, cpu_count + 4)` —
below that cap the requested concurrency was nominal rather than achieved.)

| Metric | 1 scoring worker | 4 scoring workers |
| --- | ---: | ---: |
| Requests/sec | 16.3 | **41.0** |
| Average latency | 1222.2 ms | **482.4 ms** |
| P50 latency | 1204.0 ms | 482.9 ms |
| P95 latency | 1549.7 ms | 893.3 ms |
| P99 latency | 1785.5 ms | 996.2 ms |
| Max latency | 2004.1 ms | 1182.4 ms |
| Error rate | 0.0 | 0.0 |
| Status codes | 200 × 1000 | 200 × 1000 |

### Where the ceiling actually is

The obvious suspect was the audit append path: every insert takes a single global
`pg_advisory_xact_lock` before reading the chain tail. Measuring it directly says
otherwise:

```
cd gateway && go test ./internal/audit/ -run '^$' -bench BenchmarkInsertAuditEvent -benchtime=10x -count=3
```

| Concurrency | Inserts/sec |
| ---: | ---: |
| 1 | 222–233 |
| 8 | 223–238 |
| 32 | 244–247 |

Throughput is **flat** from 1 to 32 — the serialization is real, and concurrency
buys nothing — but the ceiling sits at ~220–250 inserts/sec, roughly 5× above the
end-to-end rate. The audit lock was not the binding constraint.

The scoring service was. Measured directly against `/score`:

| Concurrency | 1 worker | 4 workers |
| ---: | ---: | ---: |
| 1 | 25.3 score/s | 24.7 score/s |
| 20 | **17.1 score/s** | **49.7 score/s** |

With one worker, throughput *fell* as concurrency rose: scoring is CPU-bound
scikit-learn inference behind a synchronous endpoint, so requests serialize on the
GIL and simply queue. Going 20-wide was worse than going one at a time (16.3 req/s
against 22 req/s sequential). Workers are separate processes, so
`AGENTSHIELD_ML_WORKERS=4` lifts the ceiling; end-to-end throughput follows it
almost exactly (49.7 score/s → 41.0 req/s).

Both limits are still real and worth stating plainly: **the audit chain is
globally serialized at ~220–250 appends/sec, and scoring costs ~40 ms of CPU per
request.** Whichever is lower for a given deployment is the ceiling.

## 4. Audit integrity

Against the 1,000-event chain produced by the simulation:

| Check | Result |
| --- | --- |
| `GET /v1/audit/verify` | `valid: true`, 1,000 events, 36 ms |
| `GET /v1/audit/verify` (deeper chain) | `valid: true`, 1,765 events, 130 ms |
| Chain head | position 1000, first position 1 |
| Tamper detection | `UPDATE audit_events SET decision='allow' WHERE chain_position=2` → `valid: false`, `first_invalid_event_id` names that exact event |

Tail truncation is **not** detected — see the limits in
[`threat_model.md`](threat_model.md).

## 5. Model metrics

Full protocol, per-configuration detail and caveats live in
[`dataset_card.md`](dataset_card.md); the generated reports
(`ablation_report.md`, `group_evaluation.md`) are written to
`ml/data/processed/models/` by `make train`. Summary:

| Configuration | Features | Accuracy | ROC-AUC |
| --- | ---: | ---: | ---: |
| Majority-class baseline | 0 | 0.7614 | n/a |
| Three-rule heuristic baseline | 4 | 0.9409 | n/a |
| **Primary model (served, leakage-free)** | 65 | **0.7659** | **0.8275** |
| Full-feature upper bound (not servable) | 69 | 0.9932 | 0.9999 |

The served model clears the majority-class floor by 0.0045 accuracy; its ROC-AUC
of 0.8275 is the threshold-independent evidence that it ranks risk rather than
echoing the class balance. The 0.9932 figure is not reproducible in production —
it depends on columns that are consequences of the access decision.

## 6. Test suite

| Suite | Result |
| --- | --- |
| Go (`go test ./... -race -cover`) | 160 test/benchmark functions, 360 passing cases, 0 failures, 0 skips |
| Python (`pytest ml/tests -q`) | 81 passed, 0 warnings (also passes under `-W error`) |
| Frontend | `lint`, `typecheck`, `build` all pass |

Go coverage: api 96.8% · audit 88.1% · authz 92.6% · config 100% · db 15.1% ·
modelclient 84.8% · policy 94.0% · types 87.5% — 86.4% total with `-coverpkg=./...`
(which includes the untested `cmd/server` entrypoint).

Integration tests require `AGENTSHIELD_TEST_DATABASE_URL`; they skip cleanly
without it and run in CI against a `postgres:16` service container. `-race`
requires cgo, so on Windows hosts the suite runs in a Linux container.
