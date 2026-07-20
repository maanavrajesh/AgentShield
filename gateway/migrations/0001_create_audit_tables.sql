CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS audit_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    chain_position BIGSERIAL UNIQUE,
    "timestamp" TIMESTAMPTZ NOT NULL DEFAULT now(),
    agent_id_hash TEXT NOT NULL,
    user_id_hash TEXT NOT NULL,
    user_role TEXT NOT NULL,
    agent_role TEXT NOT NULL,
    tool TEXT NOT NULL,
    resource_hash TEXT NOT NULL,
    resource_sensitivity TEXT NOT NULL,
    action TEXT NOT NULL,
    risk_score DOUBLE PRECISION NOT NULL CHECK (risk_score >= 0 AND risk_score <= 1),
    decision TEXT NOT NULL CHECK (decision IN ('allow', 'deny', 'escalate')),
    reasons JSONB NOT NULL DEFAULT '[]'::jsonb,
    previous_hash TEXT NOT NULL DEFAULT '',
    event_hash TEXT NOT NULL UNIQUE
);

CREATE INDEX IF NOT EXISTS audit_events_chain_position_idx ON audit_events (chain_position ASC);
CREATE INDEX IF NOT EXISTS audit_events_timestamp_idx ON audit_events ("timestamp" ASC, id ASC);
CREATE INDEX IF NOT EXISTS audit_events_decision_idx ON audit_events (decision);
CREATE INDEX IF NOT EXISTS audit_events_tool_idx ON audit_events (tool);
CREATE INDEX IF NOT EXISTS audit_events_user_role_idx ON audit_events (user_role);

CREATE TABLE IF NOT EXISTS policy_decisions (
    id BIGSERIAL PRIMARY KEY,
    audit_event_id UUID NOT NULL REFERENCES audit_events(id) ON DELETE CASCADE,
    policy_id TEXT NOT NULL,
    decision TEXT NOT NULL CHECK (decision IN ('allow', 'deny', 'escalate')),
    reason TEXT NOT NULL,
    position INTEGER NOT NULL CHECK (position >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (audit_event_id, position)
);

CREATE INDEX IF NOT EXISTS policy_decisions_audit_event_id_idx ON policy_decisions (audit_event_id);
CREATE INDEX IF NOT EXISTS policy_decisions_policy_id_idx ON policy_decisions (policy_id);