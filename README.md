# AgentShield


AgentShield is a runtime security gateway for autonomous AI agents that evaluates tool-use requests, enforces deterministic access policies, and records privacy-preserving, tamper-evident audit logs before sensitive or high-impact actions are executed.

## Why This Matters

Autonomous agents can move faster than human reviewers across tools like databases, ticketing systems, payment APIs, deployment systems, and SaaS admin consoles. A normal API gateway can authenticate a request, but it usually does not understand whether the agent's proposed action is appropriate for the user's role, the tool being invoked, the resource sensitivity, or the model-level risk signals behind the request.

AgentShield adds a decision point between an agent runtime and external tools:

1. Normalize the proposed action.
2. Score the action with a trained risk model.
3. Apply explicit role, tool, action, and sensitivity policies.
4. Return `allow`, `deny`, or `escalate`.
5. Store a chained audit record without raw user IDs or raw resource names.

The result is a portfolio-scale security engineering project that combines backend systems, ML risk scoring, policy enforcement, audit integrity, and a minimal operator dashboard.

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

Measured dataset/model values:

- Dataset rows: 2,200.
- Feature count: 69.
- Target distribution: `Blocked=1435`, `Allowed=526`, `Needs_Human_Approval=239`.
- Best model: `random_forest_classifier`.
- Decision threshold: `0.585`.
- Test accuracy: `0.9932`.
- Test high-risk precision: `0.9911`.
- Test high-risk recall: `1`.
- Test high-risk F1: `0.9955`.
- Test ROC-AUC: `0.9999`.
- False block rate on test safe actions: `0.0286`.
- Calibration error: TBD after probability calibration analysis.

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

Hashes are computed with SHA-256 and `AGENTSHIELD_AUDIT_HASH_SALT`. The dashboard's Audit Events page shows hashed identifiers only, along with operational fields such as role, tool, action, sensitivity, risk score, and decision.

This keeps the audit trail useful for incident review while reducing exposure of direct identifiers in the logging layer.

## Tamper-Evident Hash Chain

Each audit record stores `previous_hash` and `event_hash`. The hash formula recorded in `docs/resume_metrics.md` is:

```text
SHA256(canonical_json(event_without_event_hash) + previous_hash)
```

`GET /v1/audit/verify` recomputes the chain and returns:

- `valid`
- `first_invalid_event_id`
- `total_events_verified`
- `verification_duration_ms`
- `latest_hash`

The integration coverage in `docs/resume_metrics.md` inserts 3 valid PostgreSQL audit events, mutates one stored row, and verifies that the first invalid event ID is returned.

Measured audit verification benchmarks:

| Events | Time | Throughput | Memory |
| ---: | ---: | ---: | ---: |
| 1,000 | 2.75 ms/op | about 363k events/sec | 1.31 MB/op |
| 10,000 | 26.86 ms/op | about 372k events/sec | 13.05 MB/op |
| 100,000 | 251.14 ms/op | about 398k events/sec | 130.41 MB/op |

## Performance And Model Metrics

Simulation metrics from `docs/resume_metrics.md`, generated with `python scripts/simulate_agent_actions.py --base-url http://127.0.0.1:18080 --count 1000`:

- Total actions: `1000`.
- Successful gateway responses: `1000`.
- Failed gateway responses: `0`.
- Decisions: `allow=419`, `deny=150`, `escalate=431`.
- Average authorization latency: `46.903 ms`.
- P95 authorization latency: `65.505 ms`.
- Max authorization latency: `246.253 ms`.

Highest-risk tools from the same run:

| Tool | Avg Risk | Max Risk | Count |
| --- | ---: | ---: | ---: |
| `database_export` | 1.0 | 1.0 | 150 |
| `database_query` | 0.996187 | 0.996187 | 40 |
| `database_api` | 0.977761 | 1.0 | 63 |
| `cloud_admin` | 0.973329 | 1.0 | 22 |
| `llm_summarizer` | 0.970584 | 0.970584 | 40 |

Load test metrics from `docs/resume_metrics.md`, generated with `python scripts/load_test.py --base-url http://127.0.0.1:18080 --requests 1000 --concurrency 20 --timeout 10`:

- Total requests: `1000`.
- Successful gateway responses: `1000`.
- Failed gateway responses: `0`.
- Requests/sec: `22.991`.
- Error rate: `0.000000`.
- Average authorization latency: `864.068 ms`.
- P50 authorization latency: `852.455 ms`.
- P95 authorization latency: `1126.723 ms`.
- P99 authorization latency: `1277.972 ms`.
- Max authorization latency: `1585.304 ms`.
- Status codes: `200=1000`.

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

For a timed walkthrough, see `docs/demo_script.md`.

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
