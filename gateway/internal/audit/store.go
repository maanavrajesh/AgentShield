package audit

import (
	"bytes"
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/maanavrajesh/AgentShield/gateway/internal/types"
)

const auditChainLockKey int64 = 42001001

const (
	// DefaultListLimit is used when a caller does not ask for a page size.
	DefaultListLimit = 100
	// MaxListLimit caps a single page of audit events.
	MaxListLimit = 500
	// verifyBatchSize bounds the memory used while verifying the chain: the
	// verifier holds at most this many records at a time regardless of table
	// size.
	verifyBatchSize = 1000
)

// ErrDuplicateRequest signals that the request_id has already been authorized.
// The caller must return the original decision instead of creating a second
// audit event.
var ErrDuplicateRequest = errors.New("duplicate authorization request_id")

// ListOrder is the sort direction of a page of audit events.
type ListOrder string

const (
	// OrderAscending walks the chain oldest first. It is the default and the
	// order a chain walk or export wants.
	OrderAscending ListOrder = "asc"
	// OrderDescending walks the chain newest first, which is what an operator
	// dashboard wants.
	OrderDescending ListOrder = "desc"
)

// Valid reports whether the order is one the store understands. The empty
// order is valid and means OrderAscending.
func (o ListOrder) Valid() bool {
	switch o {
	case "", OrderAscending, OrderDescending:
		return true
	default:
		return false
	}
}

func (o ListOrder) descending() bool {
	return o == OrderDescending
}

// ListOptions controls keyset pagination over the audit chain. AfterPosition
// and BeforePosition are an exclusive range window that means the same thing in
// both directions; Order only decides which end of that window the page starts
// from and how rows are sorted.
type ListOptions struct {
	// Limit is the maximum number of events to return (1..MaxListLimit).
	Limit int
	// AfterPosition is an exclusive lower bound: only events with
	// chain_position strictly greater than this value are returned. Zero means
	// unbounded (the start of the chain). It is the cursor for OrderAscending.
	AfterPosition int64
	// BeforePosition is an exclusive upper bound: only events with
	// chain_position strictly less than this value are returned. Zero means
	// unbounded (the head of the chain). It is the cursor for OrderDescending.
	BeforePosition int64
	// Order sorts the page. The zero value is OrderAscending.
	Order ListOrder
}

func (o ListOptions) normalized() ListOptions {
	if o.Limit <= 0 {
		o.Limit = DefaultListLimit
	}
	if o.Limit > MaxListLimit {
		o.Limit = MaxListLimit
	}
	if o.AfterPosition < 0 {
		o.AfterPosition = 0
	}
	if o.BeforePosition < 0 {
		o.BeforePosition = 0
	}
	if !o.Order.Valid() {
		// Defensive: the API layer rejects unknown orders with 400, so this
		// only guards direct callers.
		o.Order = OrderAscending
	}
	if o.Order == "" {
		o.Order = OrderAscending
	}
	return o
}

// VerifyOptions controls incremental chain verification.
type VerifyOptions struct {
	// From is the first chain_position to verify. Zero verifies the whole
	// chain. When non-zero the record immediately preceding From is loaded to
	// seed the expected previous hash.
	From int64
}

type Store interface {
	InsertAuditEvent(ctx context.Context, event types.AuditEvent) (types.AuditEvent, error)
	ListAuditEvents(ctx context.Context, opts ListOptions) ([]types.AuditEventRecord, error)
	VerifyAuditChain(ctx context.Context, opts VerifyOptions) (types.AuditVerification, error)
	ChainHead(ctx context.Context) (types.ChainHead, error)
	// LookupAuthorizationRequest returns the decision originally recorded for
	// a request_id, if one exists.
	LookupAuthorizationRequest(ctx context.Context, requestID string) (types.AuthorizeResponse, bool, error)
}

type PostgresStore struct {
	pool   *pgxpool.Pool
	secret string
}

// NewPostgresStore builds a store that pseudonymizes identifiers with an
// HMAC-SHA256 keyed on secret.
func NewPostgresStore(pool *pgxpool.Pool, secret string) *PostgresStore {
	return &PostgresStore{pool: pool, secret: secret}
}

const auditEventColumns = `
		id::text,
		chain_position,
		chain_schema_version,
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
		request_id,
		model_version,
		model_artifact_sha256,
		policy_version,
		policy_sha256,
		gateway_version,
		decision_latency_ms,
		previous_hash,
		event_hash`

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

	var chainPosition int64
	err = tx.QueryRow(ctx, `
		INSERT INTO audit_events (
			id,
			chain_schema_version,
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
			request_id,
			model_version,
			model_artifact_sha256,
			policy_version,
			policy_sha256,
			gateway_version,
			decision_latency_ms,
			previous_hash,
			event_hash
		) VALUES (
			$1::uuid, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14::jsonb,
			$15, $16, $17, $18, $19, $20, $21, $22, $23
		)
		RETURNING chain_position
	`,
		record.ID,
		record.ChainSchemaVersion,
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
		nullableText(record.RequestID),
		nullableText(record.ModelVersion),
		nullableText(record.ModelArtifactSHA256),
		nullableText(record.PolicyVersion),
		nullableText(record.PolicySHA256),
		nullableText(record.GatewayVersion),
		record.DecisionLatencyMS,
		record.PreviousHash,
		record.EventHash,
	).Scan(&chainPosition)
	if err != nil {
		return types.AuditEvent{}, fmt.Errorf("insert audit event: %w", err)
	}
	record.ChainPosition = chainPosition

	for index, decision := range record.PolicyDecisions {
		_, err = tx.Exec(ctx, `
			INSERT INTO policy_decisions (audit_event_id, policy_id, decision, reason, position)
			VALUES ($1::uuid, $2, $3, $4, $5)
		`, record.ID, decision.PolicyID, decision.Decision, decision.Reason, index)
		if err != nil {
			return types.AuditEvent{}, fmt.Errorf("insert policy decision %s: %w", decision.PolicyID, err)
		}
	}

	if record.RequestID != "" {
		tag, err := tx.Exec(ctx, `
			INSERT INTO authorization_requests (request_id, audit_event_id)
			VALUES ($1, $2::uuid)
			ON CONFLICT (request_id) DO NOTHING
		`, record.RequestID, record.ID)
		if err != nil {
			return types.AuditEvent{}, fmt.Errorf("record authorization request: %w", err)
		}
		if tag.RowsAffected() == 0 {
			// Another request already claimed this id. Abandon this event (the
			// deferred rollback discards it) so the caller replays the
			// original decision instead of writing a second event.
			return types.AuditEvent{}, ErrDuplicateRequest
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
	if record.RequestID != "" {
		event.Response.RequestID = record.RequestID
	}
	return event, nil
}

func (s *PostgresStore) ListAuditEvents(ctx context.Context, opts ListOptions) ([]types.AuditEventRecord, error) {
	return s.listAuditEvents(ctx, opts.normalized())
}

// listAuditEvents is the unclamped internal page fetch. Verification uses a
// larger batch than the API is allowed to request. Callers must pass
// normalized options.
func (s *PostgresStore) listAuditEvents(ctx context.Context, opts ListOptions) ([]types.AuditEventRecord, error) {
	// The direction is a validated enum, never user text spliced into SQL.
	direction := "ASC"
	if opts.Order.descending() {
		direction = "DESC"
	}

	rows, err := s.pool.Query(ctx, `
		SELECT`+auditEventColumns+`
		FROM audit_events
		WHERE chain_position > $1
		  AND ($2 = 0 OR chain_position < $2)
		ORDER BY chain_position `+direction+`
		LIMIT $3
	`, opts.AfterPosition, opts.BeforePosition, opts.Limit)
	if err != nil {
		return nil, fmt.Errorf("list audit events: %w", err)
	}

	events, err := collectAuditEventRecords(rows)
	if err != nil {
		return nil, err
	}

	if err := s.attachPolicyDecisions(ctx, events); err != nil {
		return nil, err
	}
	return events, nil
}

// LookupAuthorizationRequest rebuilds the decision recorded for a request_id.
func (s *PostgresStore) LookupAuthorizationRequest(ctx context.Context, requestID string) (types.AuthorizeResponse, bool, error) {
	if strings.TrimSpace(requestID) == "" {
		return types.AuthorizeResponse{}, false, nil
	}

	var (
		eventID     string
		decision    string
		riskScore   float64
		reasonsJSON []byte
	)
	err := s.pool.QueryRow(ctx, `
		SELECT e.id::text, e.decision, e.risk_score, e.reasons
		FROM authorization_requests r
		JOIN audit_events e ON e.id = r.audit_event_id
		WHERE r.request_id = $1
	`, requestID).Scan(&eventID, &decision, &riskScore, &reasonsJSON)
	if errors.Is(err, pgx.ErrNoRows) {
		return types.AuthorizeResponse{}, false, nil
	}
	if err != nil {
		return types.AuthorizeResponse{}, false, fmt.Errorf("lookup authorization request: %w", err)
	}

	response := types.AuthorizeResponse{
		Decision:     decision,
		RiskScore:    riskScore,
		AuditEventID: eventID,
		RequestID:    requestID,
		Reasons:      []string{},
	}
	if len(reasonsJSON) > 0 {
		if err := json.Unmarshal(reasonsJSON, &response.Reasons); err != nil {
			return types.AuthorizeResponse{}, false, fmt.Errorf("decode audit reasons for %s: %w", eventID, err)
		}
	}

	matches, err := s.policyMatches(ctx, eventID)
	if err != nil {
		return types.AuthorizeResponse{}, false, err
	}
	response.PolicyMatches = matches
	return response, true, nil
}

func (s *PostgresStore) policyMatches(ctx context.Context, eventID string) ([]string, error) {
	rows, err := s.pool.Query(ctx, `
		SELECT policy_id
		FROM policy_decisions
		WHERE audit_event_id = $1::uuid
		ORDER BY position ASC
	`, eventID)
	if err != nil {
		return nil, fmt.Errorf("list policy decisions for %s: %w", eventID, err)
	}
	defer rows.Close()

	matches := make([]string, 0)
	for rows.Next() {
		var policyID string
		if err := rows.Scan(&policyID); err != nil {
			return nil, fmt.Errorf("scan policy decision for %s: %w", eventID, err)
		}
		matches = append(matches, policyID)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterate policy decisions for %s: %w", eventID, err)
	}
	return matches, nil
}

// ChainHead returns the latest chain position and hash so an external service
// can checkpoint the chain and later verify only what is new.
func (s *PostgresStore) ChainHead(ctx context.Context) (types.ChainHead, error) {
	var head types.ChainHead
	err := s.pool.QueryRow(ctx, `
		SELECT
			head.chain_position,
			head.id::text,
			head.event_hash,
			head."timestamp",
			COALESCE((SELECT min(chain_position) FROM audit_events), head.chain_position)
		FROM audit_events head
		ORDER BY head.chain_position DESC
		LIMIT 1
	`).Scan(&head.Position, &head.EventID, &head.EventHash, &head.Timestamp, &head.FirstPosition)
	if errors.Is(err, pgx.ErrNoRows) {
		return types.ChainHead{Empty: true}, nil
	}
	if err != nil {
		return types.ChainHead{}, fmt.Errorf("load audit chain head: %w", err)
	}
	head.Timestamp = head.Timestamp.UTC()
	return head, nil
}

// VerifyAuditChain streams the chain in bounded batches so memory stays
// constant no matter how many events are stored.
func (s *PostgresStore) VerifyAuditChain(ctx context.Context, opts VerifyOptions) (types.AuditVerification, error) {
	started := time.Now()
	if opts.From < 0 {
		opts.From = 0
	}

	previousHash := ""
	if opts.From > 1 {
		seed, err := s.hashBeforePosition(ctx, opts.From)
		if err != nil {
			return types.AuditVerification{}, err
		}
		previousHash = seed
	}

	verification := types.AuditVerification{Valid: true, FromPosition: opts.From}
	after := opts.From - 1
	if after < 0 {
		after = 0
	}
	index := 0

	for {
		// Verification always walks the chain forwards: the previous-hash link
		// only makes sense in ascending order.
		batch, err := s.listAuditEvents(ctx, ListOptions{
			Limit:         verifyBatchSize,
			AfterPosition: after,
			Order:         OrderAscending,
		})
		if err != nil {
			return types.AuditVerification{}, err
		}
		if len(batch) == 0 {
			break
		}
		for _, event := range batch {
			verifyRecord(&verification, event, previousHash, index)
			previousHash = event.EventHash
			verification.LatestPosition = event.ChainPosition
			index++
		}
		after = batch[len(batch)-1].ChainPosition
		if len(batch) < verifyBatchSize {
			break
		}
	}

	verification.TotalEventsVerified = index
	verification.LatestHash = previousHash
	verification.VerificationDurationMS = time.Since(started).Milliseconds()
	return verification, nil
}

func (s *PostgresStore) hashBeforePosition(ctx context.Context, position int64) (string, error) {
	var hash string
	err := s.pool.QueryRow(ctx, `
		SELECT COALESCE((
			SELECT event_hash
			FROM audit_events
			WHERE chain_position < $1
			ORDER BY chain_position DESC
			LIMIT 1
		), '')
	`, position).Scan(&hash)
	if err != nil {
		return "", fmt.Errorf("load seed hash for position %d: %w", position, err)
	}
	return hash, nil
}

// VerifyAuditChainRecords verifies an in-memory chain. It is the shape the
// benchmark measures: pure hash recomputation, no database.
func VerifyAuditChainRecords(events []types.AuditEventRecord) types.AuditVerification {
	return verifyAuditChainRecords(events, time.Now())
}

func verifyAuditChainRecords(events []types.AuditEventRecord, started time.Time) types.AuditVerification {
	verification := types.AuditVerification{Valid: true, TotalEventsVerified: len(events)}
	previousHash := ""
	for index, event := range events {
		verifyRecord(&verification, event, previousHash, index)
		previousHash = event.EventHash
		verification.LatestPosition = event.ChainPosition
	}
	verification.LatestHash = previousHash
	verification.VerificationDurationMS = time.Since(started).Milliseconds()
	return verification
}

func verifyRecord(verification *types.AuditVerification, event types.AuditEventRecord, previousHash string, index int) {
	if !supportedChainSchemaVersion(event.ChainSchemaVersion) {
		markInvalid(verification, event.ID, fmt.Sprintf(
			"event %s has unsupported chain_schema_version %d at index %d",
			event.ID, event.ChainSchemaVersion, index,
		))
		return
	}
	if event.PreviousHash != previousHash {
		markInvalid(verification, event.ID, fmt.Sprintf("event %s has invalid previous hash at index %d", event.ID, index))
	}
	expected := computeEventHashWithPrevious(event, previousHash)
	if event.EventHash != expected {
		markInvalid(verification, event.ID, fmt.Sprintf("event %s hash mismatch at index %d", event.ID, index))
	}
}

func supportedChainSchemaVersion(version int16) bool {
	switch version {
	case 0, types.ChainSchemaVersionV1, types.ChainSchemaVersionV2:
		return true
	default:
		return false
	}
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
		ID:                 id,
		ChainSchemaVersion: types.ChainSchemaVersionCurrent,
		Timestamp:          timestamp.UTC(),
		AgentIDHash:        HashIdentifier(event.Action.AgentID, s.secret),
		UserIDHash:         HashIdentifier(event.Action.UserID, s.secret),
		UserRole:           event.Action.UserRole,
		AgentRole:          event.Action.AgentRole,
		Tool:               event.Action.Tool,
		ResourceHash:       HashIdentifier(event.Action.Resource, s.secret),
		// The record keeps the canonical string form: the chain hash payload
		// must not change shape.
		ResourceSensitivity: event.Action.ResourceSensitivity.String(),
		Action:              event.Action.Action,
		RiskScore:           event.Model.RiskScore,
		Decision:            event.Response.Decision,
		Reasons:             append([]string{}, event.Response.Reasons...),
		PolicyDecisions:     policyDecisionRecords(event.Policy),
		RequestID:           event.Action.RequestID,
		ModelVersion:        event.Model.ModelVersion,
		ModelArtifactSHA256: event.Model.ModelArtifactSHA256,
		PolicyVersion:       event.PolicyVersion,
		PolicySHA256:        event.PolicySHA256,
		GatewayVersion:      event.GatewayVersion,
		DecisionLatencyMS:   event.DecisionLatencyMS,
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

func collectAuditEventRecords(rows pgx.Rows) ([]types.AuditEventRecord, error) {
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
	return events, nil
}

func scanAuditEventRecord(row auditRows) (types.AuditEventRecord, error) {
	var record types.AuditEventRecord
	var reasonsJSON []byte
	var (
		requestID           *string
		modelVersion        *string
		modelArtifactSHA256 *string
		policyVersion       *string
		policySHA256        *string
		gatewayVersion      *string
		decisionLatencyMS   *int64
	)
	if err := row.Scan(
		&record.ID,
		&record.ChainPosition,
		&record.ChainSchemaVersion,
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
		&requestID,
		&modelVersion,
		&modelArtifactSHA256,
		&policyVersion,
		&policySHA256,
		&gatewayVersion,
		&decisionLatencyMS,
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
	record.RequestID = derefString(requestID)
	record.ModelVersion = derefString(modelVersion)
	record.ModelArtifactSHA256 = derefString(modelArtifactSHA256)
	record.PolicyVersion = derefString(policyVersion)
	record.PolicySHA256 = derefString(policySHA256)
	record.GatewayVersion = derefString(gatewayVersion)
	if decisionLatencyMS != nil {
		record.DecisionLatencyMS = *decisionLatencyMS
	}
	record.Timestamp = record.Timestamp.UTC()
	return record, nil
}

// attachPolicyDecisions loads the policy decisions for exactly the events that
// were fetched instead of scanning the whole policy_decisions table.
func (s *PostgresStore) attachPolicyDecisions(ctx context.Context, events []types.AuditEventRecord) error {
	if len(events) == 0 {
		return nil
	}

	byID := make(map[string]*types.AuditEventRecord, len(events))
	ids := make([]string, 0, len(events))
	for index := range events {
		byID[events[index].ID] = &events[index]
		ids = append(ids, events[index].ID)
	}

	rows, err := s.pool.Query(ctx, `
		SELECT audit_event_id::text, policy_id, decision, reason
		FROM policy_decisions
		WHERE audit_event_id = ANY($1::uuid[])
		ORDER BY audit_event_id ASC, position ASC
	`, ids)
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

// HashIdentifier pseudonymizes an identifier with HMAC-SHA256 keyed on secret.
// A keyed MAC (rather than a salted hash) means an attacker who exfiltrates the
// audit log cannot confirm guesses about identifiers without also stealing the
// key.
func HashIdentifier(value string, secret string) string {
	mac := hmac.New(sha256.New, []byte(secret))
	_, _ = mac.Write([]byte(value))
	return hex.EncodeToString(mac.Sum(nil))
}

// CanonicalEventJSON renders the bytes that are hashed into the chain. The
// layout is pinned per chain schema version: v1 must stay byte-for-byte
// identical forever so rows written before provenance existed keep verifying.
func CanonicalEventJSON(record types.AuditEventRecord) []byte {
	if record.ChainSchemaVersion >= types.ChainSchemaVersionV2 {
		return canonicalEventJSONV2(record)
	}
	return canonicalEventJSONV1(record)
}

func canonicalEventJSONV1(record types.AuditEventRecord) []byte {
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
	return encodeCanonical(payload)
}

func canonicalEventJSONV2(record types.AuditEventRecord) []byte {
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
		ChainSchemaVersion  int16                        `json:"chain_schema_version"`
		RequestID           string                       `json:"request_id"`
		ModelVersion        string                       `json:"model_version"`
		ModelArtifactSHA256 string                       `json:"model_artifact_sha256"`
		PolicyVersion       string                       `json:"policy_version"`
		PolicySHA256        string                       `json:"policy_sha256"`
		GatewayVersion      string                       `json:"gateway_version"`
		DecisionLatencyMS   int64                        `json:"decision_latency_ms"`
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
		ChainSchemaVersion:  record.ChainSchemaVersion,
		RequestID:           record.RequestID,
		ModelVersion:        record.ModelVersion,
		ModelArtifactSHA256: record.ModelArtifactSHA256,
		PolicyVersion:       record.PolicyVersion,
		PolicySHA256:        record.PolicySHA256,
		GatewayVersion:      record.GatewayVersion,
		DecisionLatencyMS:   record.DecisionLatencyMS,
	}
	return encodeCanonical(payload)
}

func encodeCanonical(payload any) []byte {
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

// ContainsRawSensitiveValue reports whether a raw identifier survived into a
// serialized audit record. Tests use it to prove pseudonymization holds.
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

func nullableText(value string) any {
	if value == "" {
		return nil
	}
	return value
}

func derefString(value *string) string {
	if value == nil {
		return ""
	}
	return *value
}
