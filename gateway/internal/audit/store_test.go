package audit

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/maanavrajesh/AgentShield/gateway/internal/types"
)

func fixedTime(offset int) time.Time {
	return time.Date(2026, time.March, 14, 15, 9, 26, 535897932, time.UTC).Add(time.Duration(offset) * time.Second)
}

// buildRecord returns an unhashed record at the given chain schema version.
func buildRecord(index int, version int16) types.AuditEventRecord {
	return types.AuditEventRecord{
		ID:                  fmt.Sprintf("00000000-0000-4000-8000-%012d", index),
		ChainPosition:       int64(index + 1),
		ChainSchemaVersion:  version,
		Timestamp:           fixedTime(index),
		AgentIDHash:         HashIdentifier(fmt.Sprintf("agent-%d", index), "test-secret"),
		UserIDHash:          HashIdentifier(fmt.Sprintf("user-%d", index), "test-secret"),
		UserRole:            "analyst",
		AgentRole:           "assistant",
		Tool:                "database_api",
		ResourceHash:        HashIdentifier(fmt.Sprintf("resource-%d", index), "test-secret"),
		ResourceSensitivity: "high",
		Action:              "read",
		RiskScore:           float64(index%100) / 100.0,
		Decision:            types.DecisionEscalate,
		Reasons:             []string{"risk score >= 0.65 requires human review"},
		PolicyDecisions: []types.PolicyDecisionRecord{{
			PolicyID: "elevated-risk-escalate",
			Decision: types.DecisionEscalate,
			Reason:   "risk score >= 0.65 requires human review",
		}},
		PreviousHash: "",
	}
}

func addProvenance(record types.AuditEventRecord, index int) types.AuditEventRecord {
	record.RequestID = fmt.Sprintf("req-%d", index)
	record.ModelVersion = "1.4.2"
	record.ModelArtifactSHA256 = "de1e7e5ea1b0a4bb9d2f8f2f8b5f6f6f0a1b2c3d4e5f60718293a4b5c6d7e8f9"
	record.PolicyVersion = "1"
	record.PolicySHA256 = "aabbccddeeff00112233445566778899aabbccddeeff00112233445566778899"
	record.GatewayVersion = "test-1.0.0"
	record.DecisionLatencyMS = int64(7 + index)
	return record
}

// BuildChain links records so each event hash commits to its predecessor.
func buildChain(count int, versionFor func(index int) int16) []types.AuditEventRecord {
	events := make([]types.AuditEventRecord, 0, count)
	previous := ""
	for index := 0; index < count; index++ {
		version := versionFor(index)
		record := buildRecord(index, version)
		if version >= types.ChainSchemaVersionV2 {
			record = addProvenance(record, index)
		}
		record.PreviousHash = previous
		record.EventHash = ComputeEventHash(record)
		previous = record.EventHash
		events = append(events, record)
	}
	return events
}

func allV2(int) int16 { return types.ChainSchemaVersionV2 }

func TestHashIdentifierIsStableForSameInputAndKey(t *testing.T) {
	first := HashIdentifier("user-42", "shared-secret")
	second := HashIdentifier("user-42", "shared-secret")

	require.Equal(t, first, second)
	require.Len(t, first, 64)
}

func TestHashIdentifierChangesWithKey(t *testing.T) {
	withKeyA := HashIdentifier("user-42", "secret-a")
	withKeyB := HashIdentifier("user-42", "secret-b")

	require.NotEqual(t, withKeyA, withKeyB)
}

func TestHashIdentifierChangesWithValue(t *testing.T) {
	require.NotEqual(t, HashIdentifier("user-1", "k"), HashIdentifier("user-2", "k"))
}

// TestHashIdentifierIsHMACNotSaltedSHA256 pins the construction: a plain
// SHA-256 over salt+":"+value lets anyone holding the log confirm guesses once
// the salt leaks, so the implementation must not fall back to it.
func TestHashIdentifierIsHMACNotSaltedSHA256(t *testing.T) {
	legacy := sha256.Sum256([]byte("secret:user-42"))

	require.NotEqual(t, hex.EncodeToString(legacy[:]), HashIdentifier("user-42", "secret"))
}

func TestHashIdentifierResistsSaltBoundaryCollision(t *testing.T) {
	// The old construction concatenated salt+":"+value, so ("ab", ":cd") and
	// ("ab:", "cd") hashed identically. HMAC keys the digest instead.
	require.NotEqual(t, HashIdentifier(":cd", "ab"), HashIdentifier("cd", "ab:"))
}

func TestContainsRawSensitiveValueRejectsPseudonymizedRecord(t *testing.T) {
	store := &PostgresStore{secret: "unit-test-secret"}
	action := types.AgentAction{
		AgentID:             "agent-super-secret-id",
		UserID:              "user@example.com",
		UserRole:            "analyst",
		AgentRole:           "assistant",
		Tool:                "database_api",
		Resource:            "customers/pii-table",
		ResourceSensitivity: "critical",
		Action:              "read",
		RequestID:           "req-1",
	}
	record := store.recordFromEvent(
		types.AuditEvent{
			Action:   action,
			Model:    types.ModelScore{RiskScore: 0.9},
			Policy:   types.PolicyResult{Decision: types.DecisionDeny, Matches: []string{"rule"}, Reasons: []string{"nope"}},
			Response: types.AuthorizeResponse{Decision: types.DecisionDeny, Reasons: []string{"nope"}},
		},
		"00000000-0000-4000-8000-000000000001",
		fixedTime(0),
		"",
	)

	require.False(t, ContainsRawSensitiveValue(record, action.AgentID))
	require.False(t, ContainsRawSensitiveValue(record, action.UserID))
	require.False(t, ContainsRawSensitiveValue(record, action.Resource))
	require.False(t, ContainsRawSensitiveValue(record, ""))

	// Sanity check: the helper does detect a value that really is present.
	require.True(t, ContainsRawSensitiveValue(record, record.AgentIDHash))
	require.True(t, ContainsRawSensitiveValue(record, "database_api"))
}

func TestRecordFromEventCarriesProvenanceAndCurrentVersion(t *testing.T) {
	store := &PostgresStore{secret: "unit-test-secret"}
	record := store.recordFromEvent(
		types.AuditEvent{
			Action: types.AgentAction{AgentID: "a", UserID: "u", Resource: "r", RequestID: "req-9"},
			Model: types.ModelScore{
				RiskScore:           0.3,
				ModelVersion:        "2.1.0",
				ModelArtifactSHA256: "abc",
			},
			PolicyVersion:     "1",
			PolicySHA256:      "def",
			GatewayVersion:    "v9",
			DecisionLatencyMS: 12,
		},
		"00000000-0000-4000-8000-000000000002",
		fixedTime(0),
		"prev",
	)

	require.Equal(t, types.ChainSchemaVersionV2, record.ChainSchemaVersion)
	require.Equal(t, "req-9", record.RequestID)
	require.Equal(t, "2.1.0", record.ModelVersion)
	require.Equal(t, "abc", record.ModelArtifactSHA256)
	require.Equal(t, "1", record.PolicyVersion)
	require.Equal(t, "def", record.PolicySHA256)
	require.Equal(t, "v9", record.GatewayVersion)
	require.Equal(t, int64(12), record.DecisionLatencyMS)
	require.Equal(t, "prev", record.PreviousHash)
}

// authorizeBody builds an authorize request body with resource_sensitivity
// spliced in as raw JSON, so the wire form under test is what actually decodes.
func authorizeBody(raw string) string {
	return `{
		"agent_id": "agent-7",
		"user_id": "user-7",
		"user_role": "analyst",
		"agent_role": "assistant",
		"tool": "database_api",
		"resource": "customers/pii",
		"resource_sensitivity": ` + raw + `,
		"action": "read"
	}`
}

func recordFromBody(t *testing.T, raw string) types.AuditEventRecord {
	t.Helper()

	var action types.AgentAction
	require.NoError(t, json.Unmarshal([]byte(authorizeBody(raw)), &action))

	store := &PostgresStore{secret: "unit-test-secret"}
	return store.recordFromEvent(
		types.AuditEvent{
			Action:   action,
			Model:    types.ModelScore{RiskScore: 0.25},
			Policy:   types.PolicyResult{Decision: types.DecisionAllow, Allowed: true, Matches: []string{"low-risk-allow"}, Reasons: []string{"low risk"}},
			Response: types.AuthorizeResponse{Decision: types.DecisionAllow, Reasons: []string{"low risk"}},
		},
		"11111111-2222-4333-8444-555555555555",
		time.Date(2025, time.January, 2, 3, 4, 5, 0, time.UTC),
		"",
	)
}

// TestSensitivityWireFormDoesNotChangeCanonicalBytes proves that widening the
// wire type of resource_sensitivity left the stored and hashed representation
// untouched: a record built from a decoded request is byte-identical to one
// built directly from the string it always stored.
func TestSensitivityWireFormDoesNotChangeCanonicalBytes(t *testing.T) {
	fromRequest := recordFromBody(t, `"low"`)
	require.Equal(t, "low", fromRequest.ResourceSensitivity)

	direct := fromRequest
	direct.ResourceSensitivity = "low"

	require.Equal(t, string(CanonicalEventJSON(direct)), string(CanonicalEventJSON(fromRequest)))
	require.Equal(t, ComputeEventHash(direct), ComputeEventHash(fromRequest))
	require.Contains(t, string(CanonicalEventJSON(fromRequest)), `"resource_sensitivity":"low"`)
}

// TestNumericSensitivityHashesAsItsCanonicalString shows the numeric wire form
// converges on the same stored value, and hashes identically, as the equivalent
// string form.
func TestNumericSensitivityHashesAsItsCanonicalString(t *testing.T) {
	fromNumber := recordFromBody(t, `4`)
	fromString := recordFromBody(t, `"4"`)

	require.Equal(t, "4", fromNumber.ResourceSensitivity)
	require.Equal(t, fromString.ResourceSensitivity, fromNumber.ResourceSensitivity)
	require.Equal(t, string(CanonicalEventJSON(fromString)), string(CanonicalEventJSON(fromNumber)))
	require.Equal(t, ComputeEventHash(fromString), ComputeEventHash(fromNumber))

	// A named label is a different value and must hash differently.
	named := recordFromBody(t, `"high"`)
	require.NotEqual(t, ComputeEventHash(named), ComputeEventHash(fromNumber))
}

// TestCanonicalV1BytesAreFrozen pins the exact v1 payload. If this test fails,
// every audit row written before the provenance migration stops verifying.
func TestCanonicalV1BytesAreFrozen(t *testing.T) {
	record := types.AuditEventRecord{
		ID:                  "11111111-2222-4333-8444-555555555555",
		ChainSchemaVersion:  types.ChainSchemaVersionV1,
		Timestamp:           time.Date(2025, time.January, 2, 3, 4, 5, 0, time.UTC),
		AgentIDHash:         "agenthash",
		UserIDHash:          "userhash",
		UserRole:            "analyst",
		AgentRole:           "assistant",
		Tool:                "search",
		ResourceHash:        "resourcehash",
		ResourceSensitivity: "low",
		Action:              "read",
		RiskScore:           0.25,
		Decision:            types.DecisionAllow,
		Reasons:             []string{"low risk"},
		PolicyDecisions:     []types.PolicyDecisionRecord{{PolicyID: "low-risk-allow", Decision: "allow", Reason: "low risk"}},
	}

	const expected = `{"id":"11111111-2222-4333-8444-555555555555","timestamp":"2025-01-02T03:04:05Z",` +
		`"agent_id_hash":"agenthash","user_id_hash":"userhash","user_role":"analyst","agent_role":"assistant",` +
		`"tool":"search","resource_hash":"resourcehash","resource_sensitivity":"low","action":"read",` +
		`"risk_score":0.25,"decision":"allow","reasons":["low risk"],` +
		`"policy_decisions":[{"policy_id":"low-risk-allow","decision":"allow","reason":"low risk"}]}`

	require.Equal(t, expected, string(CanonicalEventJSON(record)))

	// A record predating the version column (version 0) canonicalizes as v1.
	legacy := record
	legacy.ChainSchemaVersion = 0
	require.Equal(t, expected, string(CanonicalEventJSON(legacy)))
}

// TestCanonicalV1IgnoresProvenanceFields proves provenance cannot silently
// change a v1 hash.
func TestCanonicalV1IgnoresProvenanceFields(t *testing.T) {
	record := buildRecord(0, types.ChainSchemaVersionV1)
	withProvenance := addProvenance(record, 0)

	require.Equal(t, string(CanonicalEventJSON(record)), string(CanonicalEventJSON(withProvenance)))
	require.Equal(t, ComputeEventHash(record), ComputeEventHash(withProvenance))
}

func TestCanonicalV2IncludesProvenanceFields(t *testing.T) {
	record := addProvenance(buildRecord(0, types.ChainSchemaVersionV2), 0)

	var payload map[string]any
	require.NoError(t, json.Unmarshal(CanonicalEventJSON(record), &payload))

	require.EqualValues(t, 2, payload["chain_schema_version"])
	require.Equal(t, "req-0", payload["request_id"])
	require.Equal(t, "1.4.2", payload["model_version"])
	require.Equal(t, "test-1.0.0", payload["gateway_version"])
	require.EqualValues(t, 7, payload["decision_latency_ms"])

	// v2 differs from v1 for the same record.
	asV1 := record
	asV1.ChainSchemaVersion = types.ChainSchemaVersionV1
	require.NotEqual(t, string(CanonicalEventJSON(asV1)), string(CanonicalEventJSON(record)))
}

func TestVerifyChainRecordsAcceptsValidChain(t *testing.T) {
	events := buildChain(25, allV2)

	verification := VerifyAuditChainRecords(events)

	require.True(t, verification.Valid)
	require.Equal(t, 25, verification.TotalEventsVerified)
	require.Empty(t, verification.Errors)
	require.Equal(t, events[len(events)-1].EventHash, verification.LatestHash)
	require.Empty(t, verification.FirstInvalidEventID)
}

func TestVerifyChainRecordsAcceptsEmptyChain(t *testing.T) {
	verification := VerifyAuditChainRecords(nil)

	require.True(t, verification.Valid)
	require.Equal(t, 0, verification.TotalEventsVerified)
	require.Empty(t, verification.LatestHash)
}

// TestVerifyChainDetectsTamperAtCorrectEvent mutates one record in the middle
// and requires the report to name that event, not a later one.
func TestVerifyChainDetectsTamperAtCorrectEvent(t *testing.T) {
	events := buildChain(10, allV2)
	tamperedIndex := 4
	tamperedID := events[tamperedIndex].ID

	events[tamperedIndex].Decision = types.DecisionAllow

	verification := VerifyAuditChainRecords(events)

	require.False(t, verification.Valid)
	require.Equal(t, tamperedID, verification.FirstInvalidEventID)
	require.Contains(t, verification.Errors[0], tamperedID)
	require.Contains(t, verification.Errors[0], "hash mismatch")
}

func TestVerifyChainDetectsTamperedProvenance(t *testing.T) {
	events := buildChain(6, allV2)
	events[2].ModelVersion = "9.9.9-backdated"

	verification := VerifyAuditChainRecords(events)

	require.False(t, verification.Valid)
	require.Equal(t, events[2].ID, verification.FirstInvalidEventID)
}

func TestVerifyChainDetectsBrokenLink(t *testing.T) {
	events := buildChain(6, allV2)
	events[3].PreviousHash = "0000000000000000000000000000000000000000000000000000000000000000"

	verification := VerifyAuditChainRecords(events)

	require.False(t, verification.Valid)
	require.Equal(t, events[3].ID, verification.FirstInvalidEventID)
	require.Contains(t, verification.Errors[0], "invalid previous hash")
}

// TestVerifyChainDetectsDeletedMiddleEvent covers removal rather than mutation.
func TestVerifyChainDetectsDeletedMiddleEvent(t *testing.T) {
	events := buildChain(8, allV2)
	removedSuccessorID := events[5].ID

	events = append(events[:4], events[5:]...)

	verification := VerifyAuditChainRecords(events)

	require.False(t, verification.Valid)
	require.Equal(t, removedSuccessorID, verification.FirstInvalidEventID)
}

// TestVerifyChainAcceptsTruncatedTail documents an important limitation: the
// hash chain alone cannot detect that events were removed from the end, which
// is why ChainHead exists for external checkpointing.
func TestVerifyChainAcceptsTruncatedTail(t *testing.T) {
	events := buildChain(10, allV2)
	truncated := events[:6]

	verification := VerifyAuditChainRecords(truncated)

	require.True(t, verification.Valid)
	require.Equal(t, 6, verification.TotalEventsVerified)
	require.Equal(t, events[5].EventHash, verification.LatestHash)
	require.NotEqual(t, events[9].EventHash, verification.LatestHash,
		"a checkpointed head hash is what reveals tail truncation")
	require.Equal(t, int64(6), verification.LatestPosition)
}

// TestVerifyMixedVersionChain is the migration-safety test: rows written under
// v1 and rows written under v2 must verify together in a single chain.
func TestVerifyMixedVersionChain(t *testing.T) {
	events := buildChain(12, func(index int) int16 {
		if index < 5 {
			return types.ChainSchemaVersionV1
		}
		return types.ChainSchemaVersionV2
	})

	require.Equal(t, types.ChainSchemaVersionV1, events[0].ChainSchemaVersion)
	require.Equal(t, types.ChainSchemaVersionV2, events[11].ChainSchemaVersion)
	require.Empty(t, events[0].RequestID)
	require.NotEmpty(t, events[11].RequestID)

	verification := VerifyAuditChainRecords(events)

	require.True(t, verification.Valid, "errors: %v", verification.Errors)
	require.Equal(t, 12, verification.TotalEventsVerified)
}

// TestVerifyRejectsRewrittenSchemaVersion proves the version is bound into the
// hash: relabelling a v2 row as v1 breaks verification instead of silently
// dropping the provenance fields from the digest.
func TestVerifyRejectsRewrittenSchemaVersion(t *testing.T) {
	events := buildChain(4, allV2)
	events[1].ChainSchemaVersion = types.ChainSchemaVersionV1

	verification := VerifyAuditChainRecords(events)

	require.False(t, verification.Valid)
	require.Equal(t, events[1].ID, verification.FirstInvalidEventID)
}

func TestVerifyRejectsUnsupportedSchemaVersion(t *testing.T) {
	events := buildChain(3, allV2)
	events[1].ChainSchemaVersion = 99

	verification := VerifyAuditChainRecords(events)

	require.False(t, verification.Valid)
	require.Equal(t, events[1].ID, verification.FirstInvalidEventID)
	require.Contains(t, verification.Errors[0], "unsupported chain_schema_version")
}

func TestListOptionsNormalization(t *testing.T) {
	cases := []struct {
		name     string
		in       ListOptions
		expected ListOptions
	}{
		{"zero limit uses default", ListOptions{}, ListOptions{Limit: DefaultListLimit, Order: OrderAscending}},
		{"negative limit uses default", ListOptions{Limit: -3}, ListOptions{Limit: DefaultListLimit, Order: OrderAscending}},
		{"over max is clamped", ListOptions{Limit: 10000}, ListOptions{Limit: MaxListLimit, Order: OrderAscending}},
		{"negative cursor is clamped", ListOptions{Limit: 5, AfterPosition: -9}, ListOptions{Limit: 5, Order: OrderAscending}},
		{"negative upper bound is clamped", ListOptions{Limit: 5, BeforePosition: -9}, ListOptions{Limit: 5, Order: OrderAscending}},
		{
			"valid values are kept",
			ListOptions{Limit: 42, AfterPosition: 7, BeforePosition: 90, Order: OrderDescending},
			ListOptions{Limit: 42, AfterPosition: 7, BeforePosition: 90, Order: OrderDescending},
		},
		{
			"unknown order falls back to ascending",
			ListOptions{Limit: 5, Order: ListOrder("sideways")},
			ListOptions{Limit: 5, Order: OrderAscending},
		},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			require.Equal(t, testCase.expected, testCase.in.normalized())
		})
	}
}

func TestListOrderValidation(t *testing.T) {
	for _, order := range []ListOrder{"", OrderAscending, OrderDescending} {
		require.True(t, order.Valid(), string(order))
	}
	for _, order := range []ListOrder{"ascending", "descending", "ASC", "newest", "0"} {
		require.False(t, order.Valid(), string(order))
	}

	require.True(t, OrderDescending.descending())
	require.False(t, OrderAscending.descending())
	require.False(t, ListOrder("").descending())
}

func TestPolicyDecisionRecordsPairsMatchesWithReasons(t *testing.T) {
	records := policyDecisionRecords(types.PolicyResult{
		Decision: types.DecisionEscalate,
		Matches:  []string{"rule-a", "rule-b", "rule-c"},
		Reasons:  []string{"because a", "because b"},
	})

	require.Len(t, records, 3)
	require.Equal(t, "because a", records[0].Reason)
	require.Equal(t, "because b", records[1].Reason)
	require.Empty(t, records[2].Reason, "a missing reason must not shift the pairing")
	for _, record := range records {
		require.Equal(t, types.DecisionEscalate, record.Decision)
	}
}
