package audit

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/agent-shield/agent-shield/gateway/internal/types"
)

const auditChainLockKey int64 = 42001001

type Store interface {
	InsertAuditEvent(ctx context.Context, event types.AuditEvent) (types.AuditEvent, error)
	ListAuditEvents(ctx context.Context) ([]types.AuditEventRecord, error)
	VerifyAuditChain(ctx context.Context) (types.AuditVerification, error)
}

type PostgresStore struct {
	pool *pgxpool.Pool
	salt string
}

func NewPostgresStore(pool *pgxpool.Pool, salt string) *PostgresStore {
	return &PostgresStore{pool: pool, salt: salt}
}

func (s *PostgresStore) InsertAuditEvent(ctx context.Context, event types.AuditEvent) (types.AuditEvent, error) {
	tx, err := s.pool.BeginTx(ctx, pgx.TxOptions{})
	if err != nil {
		return types.AuditEvent{}, fmt.Errorf("begin audit insert transaction: %w", err)
	}
	defer func() { _ = tx.Rollback(ctx) }()

	if _, err := tx.Exec(ctx, `SELECT pg_advisory_xact_lock($1)`, auditChainLockKey); err != nil {
		return types.AuditEvent{}, fmt.Errorf("lock audit chain: %w", err)
	}

	var id string
	var timestamp time.Time
	if err := tx.QueryRow(ctx, `SELECT gen_random_uuid()::text, now()`).Scan(&id, &timestamp); err != nil {
		return types.AuditEvent{}, fmt.Errorf("allocate audit event id: %w", err)
	}

	previousHash, err := latestEventHash(ctx, tx)
	if err != nil {
		return types.AuditEvent{}, err
	}

	record := s.recordFromEvent(event, id, timestamp.UTC(), previousHash)
	record.EventHash = ComputeEventHash(record)
	reasonsJSON, err := json.Marshal(record.Reasons)
	if err != nil {
		return types.AuditEvent{}, fmt.Errorf("marshal audit reasons: %w", err)
	}

	_, err = tx.Exec(ctx, `
		INSERT INTO audit_events (
			id,
			"timestamp",
			agent_id_hash,
			user_id_hash,
			user_role,
			agent_role,
			tool,
			resource_hash,
			resource_sensitivity,
			action,
			risk_score,
			decision,
			reasons,
			previous_hash,
			event_hash
		) VALUES ($1::uuid, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13::jsonb, $14, $15)
	`,
		record.ID,
		record.Timestamp,
		record.AgentIDHash,
		record.UserIDHash,
		record.UserRole,
		record.AgentRole,
		record.Tool,
		record.ResourceHash,
		record.ResourceSensitivity,
		record.Action,
		record.RiskScore,
		record.Decision,
		reasonsJSON,
		record.PreviousHash,
		record.EventHash,
	)
	if err != nil {
		return types.AuditEvent{}, fmt.Errorf("insert audit event: %w", err)
	}

	for index, decision := range record.PolicyDecisions {
		_, err = tx.Exec(ctx, `
			INSERT INTO policy_decisions (audit_event_id, policy_id, decision, reason, position)
			VALUES ($1::uuid, $2, $3, $4, $5)
		`, record.ID, decision.PolicyID, decision.Decision, decision.Reason, index)
		if err != nil {
			return types.AuditEvent{}, fmt.Errorf("insert policy decision %s: %w", decision.PolicyID, err)
		}
	}

	if err := tx.Commit(ctx); err != nil {
		return types.AuditEvent{}, fmt.Errorf("commit audit event: %w", err)
	}

	event.ID = record.ID
	event.Timestamp = record.Timestamp
	event.PrevHash = record.PreviousHash
	event.Hash = record.EventHash
	event.Response.AuditEventID = record.ID
	return event, nil
}

func (s *PostgresStore) ListAuditEvents(ctx context.Context) ([]types.AuditEventRecord, error) {
	rows, err := s.pool.Query(ctx, `
		SELECT
			id::text,
			"timestamp",
			agent_id_hash,
			user_id_hash,
			user_role,
			agent_role,
			tool,
			resource_hash,
			resource_sensitivity,
			action,
			risk_score,
			decision,
			reasons,
			previous_hash,
			event_hash
		FROM audit_events
		ORDER BY chain_position ASC
	`)
	if err != nil {
		return nil, fmt.Errorf("list audit events: %w", err)
	}
	defer rows.Close()

	events := make([]types.AuditEventRecord, 0)
	for rows.Next() {
		record, err := scanAuditEventRecord(rows)
		if err != nil {
			return nil, err
		}
		events = append(events, record)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterate audit events: %w", err)
	}

	if err := s.attachPolicyDecisions(ctx, events); err != nil {
		return nil, err
	}
	return events, nil
}

func (s *PostgresStore) VerifyAuditChain(ctx context.Context) (types.AuditVerification, error) {
	started := time.Now()
	events, err := s.ListAuditEvents(ctx)
	if err != nil {
		return types.AuditVerification{}, err
	}
	return verifyAuditChainRecords(events, started), nil
}

func VerifyAuditChainRecords(events []types.AuditEventRecord) types.AuditVerification {
	return verifyAuditChainRecords(events, time.Now())
}

func verifyAuditChainRecords(events []types.AuditEventRecord, started time.Time) types.AuditVerification {
	verification := types.AuditVerification{Valid: true, TotalEventsVerified: len(events)}
	previousHash := ""
	for index, event := range events {
		if event.PreviousHash != previousHash {
			markInvalid(&verification, event.ID, fmt.Sprintf("event %s has invalid previous hash at index %d", event.ID, index))
		}
		expected := computeEventHashWithPrevious(event, previousHash)
		if event.EventHash != expected {
			markInvalid(&verification, event.ID, fmt.Sprintf("event %s hash mismatch at index %d", event.ID, index))
		}
		previousHash = event.EventHash
	}
	verification.LatestHash = previousHash
	verification.VerificationDurationMS = time.Since(started).Milliseconds()
	return verification
}

func markInvalid(verification *types.AuditVerification, eventID string, message string) {
	verification.Valid = false
	if verification.FirstInvalidEventID == "" {
		verification.FirstInvalidEventID = eventID
	}
	verification.Errors = append(verification.Errors, message)
}

func (s *PostgresStore) recordFromEvent(event types.AuditEvent, id string, timestamp time.Time, previousHash string) types.AuditEventRecord {
	return types.AuditEventRecord{
		ID:                  id,
		Timestamp:           timestamp.UTC(),
		AgentIDHash:         HashIdentifier(event.Action.AgentID, s.salt),
		UserIDHash:          HashIdentifier(event.Action.UserID, s.salt),
		UserRole:            event.Action.UserRole,
		AgentRole:           event.Action.AgentRole,
		Tool:                event.Action.Tool,
		ResourceHash:        HashIdentifier(event.Action.Resource, s.salt),
		ResourceSensitivity: event.Action.ResourceSensitivity,
		Action:              event.Action.Action,
		RiskScore:           event.Model.RiskScore,
		Decision:            event.Response.Decision,
		Reasons:             append([]string{}, event.Response.Reasons...),
		PolicyDecisions:     policyDecisionRecords(event.Policy),
		PreviousHash:        previousHash,
	}
}

func latestEventHash(ctx context.Context, tx pgx.Tx) (string, error) {
	var previousHash string
	err := tx.QueryRow(ctx, `
		SELECT COALESCE((
			SELECT event_hash
			FROM audit_events
			ORDER BY chain_position DESC
			LIMIT 1
		), '')
	`).Scan(&previousHash)
	if err != nil {
		return "", fmt.Errorf("load latest audit hash: %w", err)
	}
	return previousHash, nil
}

type auditRows interface {
	Scan(dest ...any) error
}

func scanAuditEventRecord(row auditRows) (types.AuditEventRecord, error) {
	var record types.AuditEventRecord
	var reasonsJSON []byte
	if err := row.Scan(
		&record.ID,
		&record.Timestamp,
		&record.AgentIDHash,
		&record.UserIDHash,
		&record.UserRole,
		&record.AgentRole,
		&record.Tool,
		&record.ResourceHash,
		&record.ResourceSensitivity,
		&record.Action,
		&record.RiskScore,
		&record.Decision,
		&reasonsJSON,
		&record.PreviousHash,
		&record.EventHash,
	); err != nil {
		return types.AuditEventRecord{}, fmt.Errorf("scan audit event: %w", err)
	}
	if len(reasonsJSON) > 0 {
		if err := json.Unmarshal(reasonsJSON, &record.Reasons); err != nil {
			return types.AuditEventRecord{}, fmt.Errorf("decode audit reasons for %s: %w", record.ID, err)
		}
	}
	record.Timestamp = record.Timestamp.UTC()
	return record, nil
}

func (s *PostgresStore) attachPolicyDecisions(ctx context.Context, events []types.AuditEventRecord) error {
	if len(events) == 0 {
		return nil
	}

	byID := make(map[string]*types.AuditEventRecord, len(events))
	for index := range events {
		byID[events[index].ID] = &events[index]
	}

	rows, err := s.pool.Query(ctx, `
		SELECT audit_event_id::text, policy_id, decision, reason
		FROM policy_decisions
		ORDER BY audit_event_id ASC, position ASC
	`)
	if err != nil {
		return fmt.Errorf("list policy decisions: %w", err)
	}
	defer rows.Close()

	for rows.Next() {
		var eventID string
		var decision types.PolicyDecisionRecord
		if err := rows.Scan(&eventID, &decision.PolicyID, &decision.Decision, &decision.Reason); err != nil {
			return fmt.Errorf("scan policy decision: %w", err)
		}
		if event := byID[eventID]; event != nil {
			event.PolicyDecisions = append(event.PolicyDecisions, decision)
		}
	}
	if err := rows.Err(); err != nil {
		return fmt.Errorf("iterate policy decisions: %w", err)
	}
	return nil
}

func policyDecisionRecords(result types.PolicyResult) []types.PolicyDecisionRecord {
	records := make([]types.PolicyDecisionRecord, 0, len(result.Matches))
	for index, match := range result.Matches {
		reason := ""
		if index < len(result.Reasons) {
			reason = result.Reasons[index]
		}
		records = append(records, types.PolicyDecisionRecord{
			PolicyID: match,
			Decision: result.Decision,
			Reason:   reason,
		})
	}
	return records
}

func HashIdentifier(value string, salt string) string {
	sum := sha256.Sum256([]byte(salt + ":" + value))
	return hex.EncodeToString(sum[:])
}

func CanonicalEventJSON(record types.AuditEventRecord) []byte {
	payload := struct {
		ID                  string                       `json:"id"`
		Timestamp           string                       `json:"timestamp"`
		AgentIDHash         string                       `json:"agent_id_hash"`
		UserIDHash          string                       `json:"user_id_hash"`
		UserRole            string                       `json:"user_role"`
		AgentRole           string                       `json:"agent_role"`
		Tool                string                       `json:"tool"`
		ResourceHash        string                       `json:"resource_hash"`
		ResourceSensitivity string                       `json:"resource_sensitivity"`
		Action              string                       `json:"action"`
		RiskScore           float64                      `json:"risk_score"`
		Decision            string                       `json:"decision"`
		Reasons             []string                     `json:"reasons"`
		PolicyDecisions     []types.PolicyDecisionRecord `json:"policy_decisions"`
	}{
		ID:                  record.ID,
		Timestamp:           record.Timestamp.UTC().Format(time.RFC3339Nano),
		AgentIDHash:         record.AgentIDHash,
		UserIDHash:          record.UserIDHash,
		UserRole:            record.UserRole,
		AgentRole:           record.AgentRole,
		Tool:                record.Tool,
		ResourceHash:        record.ResourceHash,
		ResourceSensitivity: record.ResourceSensitivity,
		Action:              record.Action,
		RiskScore:           record.RiskScore,
		Decision:            record.Decision,
		Reasons:             append([]string{}, record.Reasons...),
		PolicyDecisions:     append([]types.PolicyDecisionRecord{}, record.PolicyDecisions...),
	}

	var buffer bytes.Buffer
	encoder := json.NewEncoder(&buffer)
	encoder.SetEscapeHTML(false)
	_ = encoder.Encode(payload)
	return bytes.TrimSpace(buffer.Bytes())
}

func ComputeEventHash(record types.AuditEventRecord) string {
	return computeEventHashWithPrevious(record, record.PreviousHash)
}

func computeEventHashWithPrevious(record types.AuditEventRecord, previousHash string) string {
	canonical := CanonicalEventJSON(record)
	hasher := sha256.New()
	_, _ = hasher.Write(canonical)
	_, _ = hasher.Write([]byte(previousHash))
	return hex.EncodeToString(hasher.Sum(nil))
}

func ContainsRawSensitiveValue(record types.AuditEventRecord, rawValue string) bool {
	if rawValue == "" {
		return false
	}
	serialized, err := json.Marshal(record)
	if err != nil {
		return false
	}
	return strings.Contains(string(serialized), rawValue)
}
