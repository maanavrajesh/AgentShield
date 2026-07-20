ALTER TABLE audit_events ADD COLUMN IF NOT EXISTS chain_position BIGINT;

CREATE SEQUENCE IF NOT EXISTS audit_events_chain_position_seq;

ALTER SEQUENCE audit_events_chain_position_seq OWNED BY audit_events.chain_position;

WITH ordered_events AS (
    SELECT id, row_number() OVER (ORDER BY "timestamp" ASC, id ASC) AS position
    FROM audit_events
    WHERE chain_position IS NULL
)
UPDATE audit_events
SET chain_position = ordered_events.position
FROM ordered_events
WHERE audit_events.id = ordered_events.id;

SELECT setval(
    'audit_events_chain_position_seq',
    GREATEST(COALESCE((SELECT max(chain_position) FROM audit_events), 0) + 1, 1),
    false
);

ALTER TABLE audit_events ALTER COLUMN chain_position SET DEFAULT nextval('audit_events_chain_position_seq');

CREATE UNIQUE INDEX IF NOT EXISTS audit_events_chain_position_unique_idx ON audit_events (chain_position ASC);
CREATE INDEX IF NOT EXISTS audit_events_chain_position_idx ON audit_events (chain_position ASC);