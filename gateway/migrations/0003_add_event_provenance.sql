-- Provenance columns and chain schema versioning.
-- NOTE: the migration runner splits this file on semicolons, so no statement
-- may contain a semicolon inside a string literal or a function body.

ALTER TABLE audit_events ADD COLUMN IF NOT EXISTS chain_schema_version SMALLINT NOT NULL DEFAULT 1;

ALTER TABLE audit_events ADD COLUMN IF NOT EXISTS request_id TEXT;

ALTER TABLE audit_events ADD COLUMN IF NOT EXISTS model_version TEXT;

ALTER TABLE audit_events ADD COLUMN IF NOT EXISTS model_artifact_sha256 TEXT;

ALTER TABLE audit_events ADD COLUMN IF NOT EXISTS policy_version TEXT;

ALTER TABLE audit_events ADD COLUMN IF NOT EXISTS policy_sha256 TEXT;

ALTER TABLE audit_events ADD COLUMN IF NOT EXISTS gateway_version TEXT;

ALTER TABLE audit_events ADD COLUMN IF NOT EXISTS decision_latency_ms INTEGER;

CREATE INDEX IF NOT EXISTS audit_events_request_id_idx ON audit_events (request_id);

CREATE TABLE IF NOT EXISTS authorization_requests (
    request_id TEXT PRIMARY KEY,
    audit_event_id UUID NOT NULL REFERENCES audit_events(id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS authorization_requests_audit_event_id_idx ON authorization_requests (audit_event_id);
