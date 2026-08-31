package audit

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/stretchr/testify/require"

	"github.com/maanavrajesh/AgentShield/gateway/internal/db"
	"github.com/maanavrajesh/AgentShield/gateway/internal/types"
)

// TestDatabaseURLEnv gates every test that needs a real Postgres.
const TestDatabaseURLEnv = "AGENTSHIELD_TEST_DATABASE_URL"

const integrationSecret = "integration-test-secret"

type skipper interface {
	Skipf(format string, args ...any)
	Fatalf(format string, args ...any)
	Cleanup(func())
	Helper()
}

// testPool connects to the integration database, applies migrations and
// truncates the audit tables so each test starts from an empty chain.
func testPool(t skipper) *pgxpool.Pool {
	t.Helper()

	databaseURL := os.Getenv(TestDatabaseURLEnv)
	if databaseURL == "" {
		t.Skipf("set %s to run database integration tests", TestDatabaseURLEnv)
		return nil
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	pool, err := db.OpenPool(ctx, databaseURL)
	if err != nil {
		t.Fatalf("open test database pool: %v", err)
		return nil
	}
	if err := pool.Ping(ctx); err != nil {
		pool.Close()
		t.Fatalf("ping test database: %v", err)
		return nil
	}
	if err := db.Migrate(ctx, pool, "../../migrations"); err != nil {
		pool.Close()
		t.Fatalf("apply migrations: %v", err)
		return nil
	}
	if _, err := pool.Exec(ctx, `TRUNCATE authorization_requests, policy_decisions, audit_events RESTART IDENTITY CASCADE`); err != nil {
		pool.Close()
		t.Fatalf("truncate audit tables: %v", err)
		return nil
	}

	t.Cleanup(pool.Close)
	return pool
}

func integrationEvent(index int, decision string) types.AuditEvent {
	return types.AuditEvent{
		Action: types.AgentAction{
			AgentID:             fmt.Sprintf("agent-%d", index),
			UserID:              fmt.Sprintf("user-%d", index),
			UserRole:            "analyst",
			AgentRole:           "assistant",
			Tool:                "database_api",
			Resource:            fmt.Sprintf("customers/table-%d", index),
			ResourceSensitivity: "high",
			Action:              "read",
		},
		Model: types.ModelScore{
			RiskScore:           float64(index%90) / 100.0,
			PredictedLabel:      "safe",
			ModelVersion:        "1.0.0",
			ModelArtifactSHA256: "artifact-sha",
		},
		Policy: types.PolicyResult{
			Decision: decision,
			Allowed:  decision == types.DecisionAllow,
			Escalate: decision == types.DecisionEscalate,
			Matches:  []string{"rule-a", "rule-b"},
			Reasons:  []string{"reason a", "reason b"},
		},
		Response: types.AuthorizeResponse{
			Decision: decision,
			Reasons:  []string{"reason a", "reason b"},
		},
		PolicyVersion:     "1",
		PolicySHA256:      "policy-sha",
		GatewayVersion:    "integration-test",
		DecisionLatencyMS: int64(index),
	}
}

func TestIntegrationInsertListVerifyRoundTrip(t *testing.T) {
	pool := testPool(t)
	store := NewPostgresStore(pool, integrationSecret)
	ctx := context.Background()

	inserted := make([]types.AuditEvent, 0, 5)
	for index := 0; index < 5; index++ {
		event, err := store.InsertAuditEvent(ctx, integrationEvent(index, types.DecisionEscalate))
		require.NoError(t, err)
		require.NotEmpty(t, event.ID)
		require.NotEmpty(t, event.Hash)
		inserted = append(inserted, event)
	}

	require.Equal(t, "", inserted[0].PrevHash)
	require.Equal(t, inserted[0].Hash, inserted[1].PrevHash)

	events, err := store.ListAuditEvents(ctx, ListOptions{Limit: 100})
	require.NoError(t, err)
	require.Len(t, events, 5)

	first := events[0]
	require.Equal(t, types.ChainSchemaVersionV2, first.ChainSchemaVersion)
	require.EqualValues(t, 1, first.ChainPosition)
	require.Equal(t, "1.0.0", first.ModelVersion)
	require.Equal(t, "artifact-sha", first.ModelArtifactSHA256)
	require.Equal(t, "policy-sha", first.PolicySHA256)
	require.Equal(t, "integration-test", first.GatewayVersion)
	require.Len(t, first.PolicyDecisions, 2)
	require.Equal(t, "rule-a", first.PolicyDecisions[0].PolicyID)

	// Pseudonymization survived the round-trip.
	require.False(t, ContainsRawSensitiveValue(first, "agent-0"))
	require.False(t, ContainsRawSensitiveValue(first, "user-0"))
	require.False(t, ContainsRawSensitiveValue(first, "customers/table-0"))
	require.Equal(t, HashIdentifier("agent-0", integrationSecret), first.AgentIDHash)

	verification, err := store.VerifyAuditChain(ctx, VerifyOptions{})
	require.NoError(t, err)
	require.True(t, verification.Valid, "errors: %v", verification.Errors)
	require.Equal(t, 5, verification.TotalEventsVerified)
	require.Equal(t, inserted[4].Hash, verification.LatestHash)

	head, err := store.ChainHead(ctx)
	require.NoError(t, err)
	require.False(t, head.Empty)
	require.EqualValues(t, 5, head.Position)
	require.Equal(t, inserted[4].Hash, head.EventHash)
}

func TestIntegrationChainHeadOnEmptyChain(t *testing.T) {
	pool := testPool(t)
	store := NewPostgresStore(pool, integrationSecret)

	head, err := store.ChainHead(context.Background())

	require.NoError(t, err)
	require.True(t, head.Empty)
	require.Zero(t, head.Position)
	require.Zero(t, head.FirstPosition)
}

// TestIntegrationConcurrentInsertsProduceGapFreeChain drives 32 writers at the
// advisory-lock serialization point and requires a single unbroken chain.
func TestIntegrationConcurrentInsertsProduceGapFreeChain(t *testing.T) {
	pool := testPool(t)
	store := NewPostgresStore(pool, integrationSecret)
	ctx := context.Background()

	const writers = 32
	var waitGroup sync.WaitGroup
	errs := make(chan error, writers)

	for index := 0; index < writers; index++ {
		waitGroup.Add(1)
		go func(index int) {
			defer waitGroup.Done()
			if _, err := store.InsertAuditEvent(ctx, integrationEvent(index, types.DecisionEscalate)); err != nil {
				errs <- err
			}
		}(index)
	}
	waitGroup.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}

	events, err := store.ListAuditEvents(ctx, ListOptions{Limit: MaxListLimit})
	require.NoError(t, err)
	require.Len(t, events, writers)

	for index, event := range events {
		require.EqualValues(t, index+1, event.ChainPosition, "chain positions must be gap-free")
	}

	verification, err := store.VerifyAuditChain(ctx, VerifyOptions{})
	require.NoError(t, err)
	require.True(t, verification.Valid, "errors: %v", verification.Errors)
	require.Equal(t, writers, verification.TotalEventsVerified)
}

func TestIntegrationPaginationCursorWalkCoversEveryEventOnce(t *testing.T) {
	pool := testPool(t)
	store := NewPostgresStore(pool, integrationSecret)
	ctx := context.Background()

	const total = 37
	for index := 0; index < total; index++ {
		_, err := store.InsertAuditEvent(ctx, integrationEvent(index, types.DecisionAllow))
		require.NoError(t, err)
	}

	for _, order := range []ListOrder{OrderAscending, OrderDescending} {
		t.Run(string(order), func(t *testing.T) {
			seen := make(map[string]int, total)
			positions := make([]int64, 0, total)
			cursor := int64(0)

			for pages := 0; pages < 100; pages++ {
				options := ListOptions{Limit: 7, Order: order}
				if order == OrderDescending {
					options.BeforePosition = cursor
				} else {
					options.AfterPosition = cursor
				}

				page, err := store.ListAuditEvents(ctx, options)
				require.NoError(t, err)
				if len(page) == 0 {
					break
				}
				for _, event := range page {
					seen[event.ID]++
					positions = append(positions, event.ChainPosition)
				}
				cursor = page[len(page)-1].ChainPosition
			}

			require.Len(t, seen, total, "every event must appear")
			for id, count := range seen {
				require.Equal(t, 1, count, "event %s appeared %d times", id, count)
			}
			require.Len(t, positions, total, "no gaps and no duplicates")

			for index := 1; index < len(positions); index++ {
				if order == OrderDescending {
					require.Less(t, positions[index], positions[index-1], "descending pages must walk backwards monotonically")
				} else {
					require.Greater(t, positions[index], positions[index-1], "ascending pages must advance monotonically")
				}
			}
			if order == OrderDescending {
				require.EqualValues(t, total, positions[0], "a descending walk starts at the head")
				require.EqualValues(t, 1, positions[len(positions)-1])
			} else {
				require.EqualValues(t, 1, positions[0])
				require.EqualValues(t, total, positions[len(positions)-1])
			}
		})
	}
}

func TestIntegrationDescendingListReturnsNewestFirst(t *testing.T) {
	pool := testPool(t)
	store := NewPostgresStore(pool, integrationSecret)
	ctx := context.Background()

	for index := 0; index < 10; index++ {
		_, err := store.InsertAuditEvent(ctx, integrationEvent(index, types.DecisionAllow))
		require.NoError(t, err)
	}

	page, err := store.ListAuditEvents(ctx, ListOptions{Limit: 3, Order: OrderDescending})
	require.NoError(t, err)
	require.Len(t, page, 3)
	require.EqualValues(t, 10, page[0].ChainPosition)
	require.EqualValues(t, 9, page[1].ChainPosition)
	require.EqualValues(t, 8, page[2].ChainPosition)
	for _, event := range page {
		require.Len(t, event.PolicyDecisions, 2, "policy decisions must attach in either direction")
	}

	bounded, err := store.ListAuditEvents(ctx, ListOptions{Limit: 10, Order: OrderDescending, BeforePosition: 4, AfterPosition: 1})
	require.NoError(t, err)
	require.Len(t, bounded, 2, "the window is exclusive at both ends")
	require.EqualValues(t, 3, bounded[0].ChainPosition)
	require.EqualValues(t, 2, bounded[1].ChainPosition)

	head, err := store.ChainHead(ctx)
	require.NoError(t, err)
	require.EqualValues(t, 10, head.Position)
	require.EqualValues(t, 1, head.FirstPosition)
}

// TestIntegrationVerificationStaysAscending guards the requirement that the
// order parameter is a listing concern only.
func TestIntegrationVerificationStaysAscending(t *testing.T) {
	pool := testPool(t)
	store := NewPostgresStore(pool, integrationSecret)
	ctx := context.Background()

	for index := 0; index < 5; index++ {
		_, err := store.InsertAuditEvent(ctx, integrationEvent(index, types.DecisionAllow))
		require.NoError(t, err)
	}

	verification, err := store.VerifyAuditChain(ctx, VerifyOptions{})
	require.NoError(t, err)
	require.True(t, verification.Valid, "errors: %v", verification.Errors)
	require.EqualValues(t, 5, verification.LatestPosition, "verification always ends at the head")

	head, err := store.ChainHead(ctx)
	require.NoError(t, err)
	require.Equal(t, head.EventHash, verification.LatestHash)
}

func TestIntegrationListRespectsLimitAndCursor(t *testing.T) {
	pool := testPool(t)
	store := NewPostgresStore(pool, integrationSecret)
	ctx := context.Background()

	for index := 0; index < 10; index++ {
		_, err := store.InsertAuditEvent(ctx, integrationEvent(index, types.DecisionAllow))
		require.NoError(t, err)
	}

	page, err := store.ListAuditEvents(ctx, ListOptions{Limit: 3, AfterPosition: 4})
	require.NoError(t, err)
	require.Len(t, page, 3)
	require.EqualValues(t, 5, page[0].ChainPosition)
	require.EqualValues(t, 7, page[2].ChainPosition)

	// Policy decisions are attached only for the fetched page.
	for _, event := range page {
		require.Len(t, event.PolicyDecisions, 2)
	}

	beyondEnd, err := store.ListAuditEvents(ctx, ListOptions{Limit: 10, AfterPosition: 500})
	require.NoError(t, err)
	require.Empty(t, beyondEnd)
}

func TestIntegrationIdempotentReplayReturnsOriginalDecision(t *testing.T) {
	pool := testPool(t)
	store := NewPostgresStore(pool, integrationSecret)
	ctx := context.Background()

	event := integrationEvent(1, types.DecisionEscalate)
	event.Action.RequestID = "req-idempotent-1"

	first, err := store.InsertAuditEvent(ctx, event)
	require.NoError(t, err)
	require.Equal(t, "req-idempotent-1", first.Response.RequestID)

	// A second insert with the same request_id is rejected as a duplicate and
	// leaves no trace.
	_, err = store.InsertAuditEvent(ctx, event)
	require.ErrorIs(t, err, ErrDuplicateRequest)

	events, err := store.ListAuditEvents(ctx, ListOptions{Limit: 100})
	require.NoError(t, err)
	require.Len(t, events, 1, "a replayed request_id must not create a second audit event")

	replayed, found, err := store.LookupAuthorizationRequest(ctx, "req-idempotent-1")
	require.NoError(t, err)
	require.True(t, found)
	require.Equal(t, first.ID, replayed.AuditEventID)
	require.Equal(t, types.DecisionEscalate, replayed.Decision)
	require.Equal(t, []string{"reason a", "reason b"}, replayed.Reasons)
	require.Equal(t, []string{"rule-a", "rule-b"}, replayed.PolicyMatches)

	_, found, err = store.LookupAuthorizationRequest(ctx, "never-seen")
	require.NoError(t, err)
	require.False(t, found)

	_, found, err = store.LookupAuthorizationRequest(ctx, "")
	require.NoError(t, err)
	require.False(t, found)

	verification, err := store.VerifyAuditChain(ctx, VerifyOptions{})
	require.NoError(t, err)
	require.True(t, verification.Valid, "the abandoned insert must not break the chain")
	require.Equal(t, 1, verification.TotalEventsVerified)
}

func TestIntegrationConcurrentReplayCreatesExactlyOneEvent(t *testing.T) {
	pool := testPool(t)
	store := NewPostgresStore(pool, integrationSecret)
	ctx := context.Background()

	event := integrationEvent(2, types.DecisionAllow)
	event.Action.RequestID = "req-idempotent-race"

	const writers = 8
	var waitGroup sync.WaitGroup
	successes := make(chan string, writers)
	duplicates := make(chan struct{}, writers)

	for index := 0; index < writers; index++ {
		waitGroup.Add(1)
		go func() {
			defer waitGroup.Done()
			stored, err := store.InsertAuditEvent(ctx, event)
			switch {
			case err == nil:
				successes <- stored.ID
			case errors.Is(err, ErrDuplicateRequest):
				duplicates <- struct{}{}
			default:
				t.Error(err)
			}
		}()
	}
	waitGroup.Wait()
	close(successes)
	close(duplicates)

	require.Len(t, successes, 1)
	require.Len(t, duplicates, writers-1)

	events, err := store.ListAuditEvents(ctx, ListOptions{Limit: 100})
	require.NoError(t, err)
	require.Len(t, events, 1)
}

// TestIntegrationVerifyFromPositionSeedsPreviousHash covers incremental
// verification against a checkpoint.
func TestIntegrationVerifyFromPositionSeedsPreviousHash(t *testing.T) {
	pool := testPool(t)
	store := NewPostgresStore(pool, integrationSecret)
	ctx := context.Background()

	for index := 0; index < 12; index++ {
		_, err := store.InsertAuditEvent(ctx, integrationEvent(index, types.DecisionAllow))
		require.NoError(t, err)
	}

	partial, err := store.VerifyAuditChain(ctx, VerifyOptions{From: 8})
	require.NoError(t, err)
	require.True(t, partial.Valid, "errors: %v", partial.Errors)
	require.Equal(t, 5, partial.TotalEventsVerified)
	require.EqualValues(t, 8, partial.FromPosition)
	require.EqualValues(t, 12, partial.LatestPosition)

	full, err := store.VerifyAuditChain(ctx, VerifyOptions{})
	require.NoError(t, err)
	require.Equal(t, full.LatestHash, partial.LatestHash)

	fromEnd, err := store.VerifyAuditChain(ctx, VerifyOptions{From: 99})
	require.NoError(t, err)
	require.True(t, fromEnd.Valid)
	require.Equal(t, 0, fromEnd.TotalEventsVerified)
}

func TestIntegrationVerifyDetectsTamperedRow(t *testing.T) {
	pool := testPool(t)
	store := NewPostgresStore(pool, integrationSecret)
	ctx := context.Background()

	for index := 0; index < 6; index++ {
		_, err := store.InsertAuditEvent(ctx, integrationEvent(index, types.DecisionEscalate))
		require.NoError(t, err)
	}

	var tamperedID string
	require.NoError(t, pool.QueryRow(ctx, `
		UPDATE audit_events
		SET decision = 'allow'
		WHERE chain_position = 3
		RETURNING id::text
	`).Scan(&tamperedID))

	verification, err := store.VerifyAuditChain(ctx, VerifyOptions{})
	require.NoError(t, err)
	require.False(t, verification.Valid)
	require.Equal(t, tamperedID, verification.FirstInvalidEventID)
}

// TestIntegrationMixedVersionChainVerifies writes a v1 row the way the old
// gateway did, then appends v2 rows through the store. Both must verify in one
// chain, which is the whole point of chain_schema_version.
func TestIntegrationMixedVersionChainVerifies(t *testing.T) {
	pool := testPool(t)
	store := NewPostgresStore(pool, integrationSecret)
	ctx := context.Background()

	legacy := types.AuditEventRecord{
		ID:                  "9f1c0b6e-1a2b-4c3d-8e4f-5a6b7c8d9e01",
		ChainSchemaVersion:  types.ChainSchemaVersionV1,
		Timestamp:           time.Date(2025, time.December, 1, 10, 0, 0, 0, time.UTC),
		AgentIDHash:         HashIdentifier("legacy-agent", integrationSecret),
		UserIDHash:          HashIdentifier("legacy-user", integrationSecret),
		UserRole:            "analyst",
		AgentRole:           "assistant",
		Tool:                "search",
		ResourceHash:        HashIdentifier("legacy-resource", integrationSecret),
		ResourceSensitivity: "low",
		Action:              "read",
		RiskScore:           0.2,
		Decision:            types.DecisionAllow,
		Reasons:             []string{"legacy reason"},
		PolicyDecisions:     []types.PolicyDecisionRecord{},
		PreviousHash:        "",
	}
	legacy.EventHash = ComputeEventHash(legacy)
	reasonsJSON, err := json.Marshal(legacy.Reasons)
	require.NoError(t, err)

	_, err = pool.Exec(ctx, `
		INSERT INTO audit_events (
			id, chain_schema_version, "timestamp", agent_id_hash, user_id_hash,
			user_role, agent_role, tool, resource_hash, resource_sensitivity,
			action, risk_score, decision, reasons, previous_hash, event_hash
		) VALUES ($1::uuid, 1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13::jsonb, $14, $15)
	`,
		legacy.ID, legacy.Timestamp, legacy.AgentIDHash, legacy.UserIDHash,
		legacy.UserRole, legacy.AgentRole, legacy.Tool, legacy.ResourceHash,
		legacy.ResourceSensitivity, legacy.Action, legacy.RiskScore, legacy.Decision,
		reasonsJSON, legacy.PreviousHash, legacy.EventHash,
	)
	require.NoError(t, err)

	for index := 0; index < 3; index++ {
		_, err := store.InsertAuditEvent(ctx, integrationEvent(index, types.DecisionEscalate))
		require.NoError(t, err)
	}

	events, err := store.ListAuditEvents(ctx, ListOptions{Limit: 100})
	require.NoError(t, err)
	require.Len(t, events, 4)
	require.Equal(t, types.ChainSchemaVersionV1, events[0].ChainSchemaVersion)
	require.Equal(t, types.ChainSchemaVersionV2, events[1].ChainSchemaVersion)

	verification, err := store.VerifyAuditChain(ctx, VerifyOptions{})
	require.NoError(t, err)
	require.True(t, verification.Valid, "errors: %v", verification.Errors)
	require.Equal(t, 4, verification.TotalEventsVerified)
}

// TestIntegrationMigrationsAreIdempotent guards the semicolon-splitting
// migration runner against a second application.
func TestIntegrationMigrationsAreIdempotent(t *testing.T) {
	pool := testPool(t)
	ctx := context.Background()

	require.NoError(t, db.Migrate(ctx, pool, "../../migrations"))

	var columns int
	require.NoError(t, pool.QueryRow(ctx, `
		SELECT count(*)
		FROM information_schema.columns
		WHERE table_name = 'audit_events'
		  AND column_name IN (
			'chain_schema_version', 'request_id', 'model_version',
			'model_artifact_sha256', 'policy_version', 'policy_sha256',
			'gateway_version', 'decision_latency_ms'
		  )
	`).Scan(&columns))
	require.Equal(t, 8, columns)

	var defaultVersion int
	require.NoError(t, pool.QueryRow(ctx, `
		SELECT column_default::int
		FROM information_schema.columns
		WHERE table_name = 'audit_events' AND column_name = 'chain_schema_version'
	`).Scan(&defaultVersion))
	require.Equal(t, 1, defaultVersion, "existing rows keep chain_schema_version 1")
}
