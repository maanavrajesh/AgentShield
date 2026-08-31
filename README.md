# AgentShield


AgentShield is a runtime security gateway for autonomous AI agents that evaluates tool-use requests, enforces deterministic access policies, and records privacy-preserving, tamper-evident audit logs before sensitive or high-impact actions are executed.

> ### Update — 2026-08-31: metrics regenerated, several real bugs fixed
>
> **Every number in this README was re-measured today** against the committed code
> on a documented host, and the conditions for each are stated alongside it. The
> previous figures cited a `docs/resume_metrics.md` that did not exist and, in the
> case of the model metrics, were not reproducible in production. Full commands
> and host specification: [`docs/resume_metrics.md`](docs/resume_metrics.md).
>
> Bugs found and fixed in the process — most of them only visible once the system
> was actually run end to end:
>
> - **Three of six policy rules were dead.** They keyed on `tool: database_export`,
>   `action: delete`, and `agent_role: autonomous_admin` — vocabulary the system
>   never emits. A 1,000-action run produced **zero denies** while appearing to
>   enforce a contractor-exfiltration ban. Rules rewritten against the real
>   taxonomy; a reachability test now fails CI if a rule can never match.
> - **The model contributed nothing at runtime.** Categorical values the gateway
>   sent were absent from the training vocabulary, so `handle_unknown="ignore"`
>   zeroed ~60 of 69 features and the score came entirely from four
>   heuristically-fabricated numbers. Vocabulary aligned, and out-of-distribution
>   input is now reported and forced to escalate rather than silently allowed.
> - **The headline 0.9932 accuracy came from label leakage** — `permission_match`
>   alone determines the label in 1337/1337 rows. The served model excludes the
>   leaked columns; honest metrics are published beside a heuristic baseline.
> - **`escalate` was internally recorded as `Allowed = true`.**
> - **Throughput was capped by a single-worker scoring service**, not by the audit
>   lock as assumed — 20-wide concurrency was *slower* than sequential. Fixed:
>   16.3 → 41.0 req/s.
> - **A numeric `resource_sensitivity` was rejected outright**, failing 1000/1000
>   requests, because the gateway required a string where the dataset and the ML
>   service both use integers.
> - Pseudonymization moved from salted SHA-256 to keyed HMAC; the gateway now
>   refuses to start in production with a default secret, `sslmode=disable`, or
>   built-in credentials.
>
> The repository previously had **no tests and no CI**. It now has 360 Go test
> cases (86.4% coverage), 81 Python tests, and GitHub Actions running all three
> suites. Known limitations — including what the hash chain does *not* prove — are
> stated in [`docs/threat_model.md`](docs/threat_model.md).

## Why This Matters

Autonomous agents can move faster than human reviewers across tools like databases, ticketing systems, payment APIs, deployment systems, and SaaS admin consoles. A normal API gateway can authenticate a request, but it usually does not understand whether the agent's proposed action is appropriate for the user's role, the tool being invoked, the resource sensitivity, or the model-level risk signals behind the request.

AgentShield adds a decision point between an agent runtime and external tools:

1. Normalize the proposed action.
2. Score the action with a trained risk model.
3. Apply explicit role, tool, action, and sensitivity policies.
4. Return `allow`, `deny`, or `escalate`.
5. Store a chained audit record without raw user IDs or raw resource names.

The result is a project that combines backend systems, ML risk scoring, policy enforcement, audit integrity, and a minimal operator dashboard.

## Threat Model

AgentShield is designed around agentic tool-use risks:

- Prompt injection convinces an agent to export, delete, or send sensitive data.
- A compromised agent attempts privilege escalation through an otherwise valid tool.
- A high-risk action is split into smaller calls to avoid review.
- Request metadata is forged to impersonate a trusted user role.
- A policy change accidentally allows a dangerous workflow.
- Audit records are modified after an incident.
- The model underestimates risk because of stale or poisoned artifacts.
- Downstream tools are called directly, bypassing the gateway.

Initial controls in this repo include deterministic policy rules, model risk thresholds, default escalation when no safe rule matches, typed request contracts, PostgreSQL-backed audit storage, hash-chained audit verification, and redaction of raw actor/resource identifiers.

## Architecture Diagram

```mermaid
flowchart LR
    Agent[Agent runtime] -->|POST /v1/authorize| Gateway[Go authorization gateway]

    Gateway --> Policy[Policy engine<br/>YAML rules]
    Gateway --> ModelClient[Model client]
    ModelClient --> ML[FastAPI ML service<br/>risk scoring]

    Gateway --> Audit[(PostgreSQL audit store)]
    Audit --> Verify[GET /v1/audit/verify]

    Gateway -->|allow / deny / escalate| Agent

    Dashboard[Next.js dashboard] -->|GET /v1/audit/events| Gateway
    Dashboard -->|GET /v1/audit/verify| Gateway
```

## Tech Stack

- Go gateway with `chi` routing and `pgx` PostgreSQL access.
- PostgreSQL for durable audit records and policy-decision history.
- Python ML package using pandas, pyarrow, scikit-learn, joblib, Pydantic, and FastAPI.
- Next.js + TypeScript frontend for the security dashboard.
- Docker Compose for local Postgres, ML service, gateway, and frontend orchestration.
- Makefile and scripts for training, simulation, load testing, and local development.

## Dataset And ML Pipeline

The ML workflow turns structured agent-action records into a high-risk classifier:

1. `agentshield_ml.ingest` loads the raw dataset and writes processed data plus a dataset report.
2. `agentshield_ml.features` builds privacy-safe feature artifacts and preprocessing metadata.
3. `agentshield_ml.train` trains candidate classifiers, selects the best model, exports artifacts, and writes metrics.
4. The FastAPI ML service loads the exported model and preprocessing pipeline for online scoring.

Dataset: 2,200 rows, 15 columns, `access_decision` as the label
(`Blocked=1435`, `Allowed=526`, `Needs_Human_Approval=239`, binarized to
1,674 high-risk / 526 safe). Its origin is undocumented and its licence unknown;
it is structurally consistent with synthetic generation. Full provenance,
per-column definitions and limitations are in
[`docs/dataset_card.md`](docs/dataset_card.md).

### What the model is worth

Four columns in this dataset are consequences of the access decision rather than
inputs to it. `permission_match == 0` implies `Blocked` in **1337 of 1337 rows** —
a 100% pure label leak. Training on them produces an impressive number that cannot
survive contact with production, so the served model excludes all four.

| Configuration | Features | Accuracy | ROC-AUC |
| --- | ---: | ---: | ---: |
| Majority-class baseline | 0 | 0.7614 | n/a |
| Three-rule heuristic baseline | 4 | 0.9409 | n/a |
| **Primary model — served, leakage-free** | 65 | **0.7659** | **0.8275** |
| Minus `permission_match` + `human_approval_required` | 67 | 0.9023 | 0.9632 |
| Full-feature upper bound — *not servable* | 69 | 0.9932 | 0.9999 |

Read the served row against the majority-class floor, not against the leaky one:
the honest model beats "always answer high risk" by **0.0045 accuracy**. Its
ROC-AUC of 0.8275 is the threshold-independent evidence that it ranks risk rather
than echoing the class balance. A three-rule list over the leaked columns reaches
0.9409 with no learning at all — which is exactly why those columns are excluded.

### Generalization to unseen groups

Random row splitting lets the same tool, role, and resource appear on both sides
of the split. Holding out whole groups instead:

| Held-out key | Grouped acc | Random acc | Grouped AUC | Random AUC |
| --- | ---: | ---: | ---: | ---: |
| `tool_requested` | 0.7891 | 0.7895 | 0.8356 | 0.8463 |
| `agent_role` | **0.7423** | 0.7895 | 0.7974 | 0.8463 |
| `resource_type` | 0.7682 | 0.7895 | 0.8116 | 0.8463 |
| `tool_requested × requested_action` | 0.7845 | 0.7895 | 0.8335 | 0.8463 |

Held-out `agent_role` accuracy falls **below** the 0.7614 majority floor: on an
unfamiliar role, the thresholded model is worse than a constant answer. Reported
as measured; no hyperparameter was changed to narrow the gap.

Both tables are regenerated by `make train` into
`ml/data/processed/models/{ablation_report,group_evaluation}.md`.

## Runtime Authorization Flow

The gateway exposes `POST /v1/authorize`. Each request includes the agent, user role, tool, resource sensitivity, action, timestamp, and optional metadata.

At runtime:

1. The API validates the request body.
2. The model client calls the ML service for a `risk_score`.
3. The policy engine evaluates deterministic rules against the normalized action and risk score.
4. Deny rules take precedence over escalation rules; escalation rules take precedence over allow rules.
5. The response includes the final decision, risk score, reasons, policy matches, and audit event ID.
6. The audit store appends a hash-chained PostgreSQL record.

The default policy behavior is to escalate ambiguous actions to human review rather than silently allowing them.

## Policy Examples

Policies live in `gateway/config/policies.yaml`.

```yaml
- id: contractor-database-export-deny
  decision: deny
  reason: "contractors cannot use database_export"
  when:
    user_role: contractor
    tool: database_export

- id: high-sensitive-risk-escalate
  decision: escalate
  reason: "high-sensitivity resources with risk score >= 0.80 require human review"
  when:
    min_resource_sensitivity: high
    risk_score_gte: 0.80

- id: delete-sensitive-resource-escalate
  decision: escalate
  reason: "delete actions against medium or higher sensitivity resources require human review"
  when:
    action: delete
    min_resource_sensitivity: medium

- id: low-risk-allow
  decision: allow
  reason: "risk score < 0.30 and no hard policy matched"
  when:
    risk_score_lt: 0.30
```

These rules are intentionally readable: a recruiter or reviewer can understand the security behavior without reverse-engineering model weights.

## Privacy-Preserving Audit Logs

AgentShield does not persist raw `agent_id`, `user_id`, or `resource` values in audit records. The gateway stores:

- `agent_id_hash`
- `user_id_hash`
- `resource_hash`

Pseudonyms are computed with **HMAC-SHA256** keyed on
`AGENTSHIELD_AUDIT_PSEUDONYM_SECRET` (the older `AGENTSHIELD_AUDIT_HASH_SALT` is
still read, with a deprecation warning). A keyed MAC is the right construction
here: the previous salted-SHA-256 scheme, combined with a publicly-known default
salt and low-entropy identifiers, was reversible by brute force. The gateway now
refuses to start in production while the secret is still the development
placeholder.

The dashboard's Audit Events page shows pseudonymized identifiers only, alongside
operational fields — role, tool, action, sensitivity, risk score, decision — which
are stored in the clear because policy review depends on them. See
[`docs/threat_model.md`](docs/threat_model.md) for what this does and does not
protect against.

This keeps the audit trail useful for incident review while reducing exposure of direct identifiers in the logging layer.

## Tamper-Evident Hash Chain

Each audit record stores `previous_hash` and `event_hash`:

```text
SHA256(canonical_json(event_without_event_hash) + previous_hash)
```

Records carry a `chain_schema_version`. Version 2 adds provenance —
`request_id`, `model_version`, `model_artifact_sha256`, `policy_version`,
`policy_sha256`, `gateway_version`, `decision_latency_ms` — to the hashed
payload, so a decision can be traced to the exact model and policy that produced
it. Version 1 records keep their original canonical form and still verify, which
is what made adding provenance non-breaking. `chain_schema_version` is itself
inside the v2 payload, so a v2 record cannot be re-labelled as v1 to shed the
provenance fields.

`GET /v1/audit/verify` streams the chain in batches at constant memory and
returns `valid`, `first_invalid_event_id`, `total_events_verified`,
`verification_duration_ms`, `latest_hash`, and `latest_position`.
`GET /v1/audit/chain/head` exposes the head position and hash for external
checkpointing.

Verified end to end: 1,000 events verify in 36 ms; an `UPDATE` against a stored
row makes verification report `valid: false` and name that exact event.

**What this does not prove:** an actor with full database write access can rewrite
a record and recompute every subsequent hash, and truncating the tail leaves a
shorter chain that verifies cleanly. The chain demonstrates internal consistency,
not authenticity. Defeating either requires a signed or externally-anchored chain
head, which is not implemented — see
[`docs/threat_model.md`](docs/threat_model.md).

Measured **in-memory hash-chain verification** — `BenchmarkVerifyChainRecords`
recomputes every hash over records already in a slice, with **no database or API
I/O**. This is a hashing-speed number, not an audit throughput number:

| Events | Time/op | Throughput | Memory/op |
| ---: | ---: | ---: | ---: |
| 1,000 | 3.40–3.78 ms | 265K–294K events/sec | 1.75 MB |
| 10,000 | 36.4–52.4 ms | 191K–275K events/sec | 17.5 MB |
| 100,000 | 401–415 ms | 241K–249K events/sec | 174 MB |

Memory scales linearly with chain length — 174 MB to verify 100K events — which
is why `/v1/audit/verify` streams in batches and full verification is an
administrative operation rather than a routine request.

## Performance And Model Metrics

**Sequential end-to-end** (`--count 1000`, concurrency 1) — each action is a full
round trip: HTTP → model scoring → policy evaluation → hash-chained Postgres
insert.

- Total actions: `1000`; successful `1000`; failed `0`.
- Decisions: `allow=208`, `deny=150`, `escalate=642`. The 150 denies come from the
  deterministic contractor-exfiltration rule and are independent of the risk score.
- Average authorization latency: `87.4 ms` (P95 `115.5 ms`, max `185.6 ms`) in the
  shipped 4-scoring-worker configuration against a chain already holding ~765
  events; `45.4 ms` (P95 `64.2 ms`) with a single worker against an empty chain.
  Sequential traffic gains nothing from extra workers — they pay off under
  concurrency, below.

Highest-risk tools from the same run:

| Tool | Avg Risk | Max Risk | Count |
| --- | ---: | ---: | ---: |
| `database_export` | 1.0 | 1.0 | 150 |
| `database_query` | 0.996187 | 0.996187 | 40 |
| `database_api` | 0.977761 | 1.0 | 63 |
| `cloud_admin` | 0.973329 | 1.0 | 22 |
| `llm_summarizer` | 0.970584 | 0.970584 | 40 |

**Concurrent end-to-end** (`--requests 1000 --concurrency 20`), showing what
finding the real bottleneck was worth:

| Metric | 1 scoring worker | 4 scoring workers |
| --- | ---: | ---: |
| Requests/sec | 16.3 | **41.0** |
| Average latency | 1222.2 ms | **482.4 ms** |
| P95 / P99 | 1549.7 / 1785.5 ms | 893.3 / 996.2 ms |
| Error rate | 0.0 | 0.0 |

With a single scoring worker, going 20-wide was *worse than sequential*
(16.3 req/s against 22 req/s). The obvious suspect was the audit chain — every
insert takes one global `pg_advisory_xact_lock`. Measuring it directly ruled that
out: inserts run at **222–247/sec and are flat from concurrency 1 to 32** (the
serialization is real and buys nothing, but it sits ~5× above the end-to-end
rate). The actual ceiling was the scoring service — CPU-bound scikit-learn
inference behind a synchronous endpoint, serializing on the GIL at 17.1 score/s
at concurrency 20. Running 4 worker processes lifts that to 49.7 score/s, and
end-to-end throughput follows it almost exactly.

Both limits are real: **the audit chain is globally serialized at ~220–250
appends/sec, and scoring costs ~40 ms of CPU per request.** Whichever is lower
for a given deployment is the ceiling.

Full conditions, commands, and host specification:
[`docs/resume_metrics.md`](docs/resume_metrics.md).

## How To Run Locally

Prerequisites:

- Python 3.11+
- Go 1.22+
- Docker and Docker Compose
- Node.js/npm for local frontend development
- `make` for convenience commands

Install local Python and Go dependencies:

```bash
make setup
```

Run tests:

```bash
make test
```

Start the Docker Compose stack:

```bash
docker compose up -d --build
```

If you are running the frontend separately with `npm run dev`, start only the backend services:

```bash
docker compose up -d --build postgres ml-service gateway
```

Default local ports:

- Frontend dashboard: `http://localhost:3000`
- Gateway API: `http://127.0.0.1:18080`
- ML service: `http://127.0.0.1:8081`
- PostgreSQL: `localhost:15432`

The gateway and Postgres host ports are configurable:

```powershell
$env:AGENTSHIELD_GATEWAY_HOST_PORT="18080"
$env:AGENTSHIELD_POSTGRES_HOST_PORT="15432"
docker compose up -d
```

Run the frontend directly during development:

```powershell
cd frontend
npm install
$env:AGENTSHIELD_GATEWAY_URL="http://localhost:18080"
npm run dev
```

## Demo Commands

Health check:

```powershell
curl.exe -s http://127.0.0.1:18080/health
```

Send one high-risk authorization request:

```powershell
$body = @{
  agent_id = "agent-demo-001"
  user_id = "contractor-demo-001"
  user_role = "contractor"
  agent_role = "data_assistant"
  tool = "database_export"
  resource = "customer_pii"
  resource_sensitivity = "critical"
  action = "export"
} | ConvertTo-Json -Compress

curl.exe -s -X POST http://127.0.0.1:18080/v1/authorize -H "Content-Type: application/json" -d $body
```

List audit events:

```powershell
curl.exe -s http://127.0.0.1:18080/v1/audit/events
```

Verify audit integrity:

```powershell
curl.exe -s http://127.0.0.1:18080/v1/audit/verify
```

Run the 1,000-action simulation:

```powershell
python scripts\simulate_agent_actions.py --base-url http://127.0.0.1:18080 --count 1000
```

Run the load test:

```powershell
python scripts\load_test.py --base-url http://127.0.0.1:18080 --requests 1000 --concurrency 20 --timeout 10
```

Open the dashboard:

```text
http://localhost:3000
```

Further reading: [`docs/resume_metrics.md`](docs/resume_metrics.md) for measured
numbers and how to reproduce them, [`docs/threat_model.md`](docs/threat_model.md)
for what the controls do and do not cover, and
[`docs/dataset_card.md`](docs/dataset_card.md) for dataset provenance and the
leakage analysis.

## Future Work

- Add strong authentication between agent runtimes and the gateway.
- Add signed policy bundles with review history and rollback.
- Add replay protection and idempotency keys for authorization requests.
- Add direct-bypass controls so protected tools can only be reached through the gateway.
- Add OpenTelemetry traces around model scoring, policy evaluation, audit insert, and hash-chain verification.
- Add probability calibration analysis for the ML risk score.
- Add production deployment manifests and secret-management guidance.
- Add a richer review workflow for escalated actions.
- Add formal benchmarks with a dedicated load-testing tool.
