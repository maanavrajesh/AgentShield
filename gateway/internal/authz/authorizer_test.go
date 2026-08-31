package authz

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/maanavrajesh/AgentShield/gateway/internal/audit"
	"github.com/maanavrajesh/AgentShield/gateway/internal/modelclient"
	"github.com/maanavrajesh/AgentShield/gateway/internal/policy"
	"github.com/maanavrajesh/AgentShield/gateway/internal/types"
)

// memoryStore is an in-memory audit.Store used to inspect exactly what the
// authorizer persists.
type memoryStore struct {
	mu        sync.Mutex
	events    []types.AuditEvent
	byRequest map[string]types.AuthorizeResponse
	insertErr error
	lookupErr error
	// lookupMisses forces the next N lookups to report "not found" so the
	// insert-time conflict path can be exercised.
	lookupMisses int
}

func newMemoryStore() *memoryStore {
	return &memoryStore{byRequest: make(map[string]types.AuthorizeResponse)}
}

func (s *memoryStore) InsertAuditEvent(_ context.Context, event types.AuditEvent) (types.AuditEvent, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.insertErr != nil {
		return types.AuditEvent{}, s.insertErr
	}
	if event.Action.RequestID != "" {
		if _, exists := s.byRequest[event.Action.RequestID]; exists {
			return types.AuditEvent{}, audit.ErrDuplicateRequest
		}
	}
	event.ID = fmt.Sprintf("00000000-0000-4000-8000-%012d", len(s.events)+1)
	event.Response.AuditEventID = event.ID
	event.Response.RequestID = event.Action.RequestID
	s.events = append(s.events, event)
	if event.Action.RequestID != "" {
		s.byRequest[event.Action.RequestID] = event.Response
	}
	return event, nil
}

func (s *memoryStore) ListAuditEvents(context.Context, audit.ListOptions) ([]types.AuditEventRecord, error) {
	return nil, nil
}

func (s *memoryStore) VerifyAuditChain(context.Context, audit.VerifyOptions) (types.AuditVerification, error) {
	return types.AuditVerification{Valid: true}, nil
}

func (s *memoryStore) ChainHead(context.Context) (types.ChainHead, error) {
	return types.ChainHead{Empty: true}, nil
}

func (s *memoryStore) LookupAuthorizationRequest(_ context.Context, requestID string) (types.AuthorizeResponse, bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.lookupErr != nil {
		return types.AuthorizeResponse{}, false, s.lookupErr
	}
	if s.lookupMisses > 0 {
		s.lookupMisses--
		return types.AuthorizeResponse{}, false, nil
	}
	response, found := s.byRequest[requestID]
	return response, found, nil
}

func (s *memoryStore) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.events)
}

func (s *memoryStore) last() types.AuditEvent {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.events[len(s.events)-1]
}

func quietLogger() *slog.Logger {
	return slog.New(slog.NewTextHandler(io.Discard, nil))
}

func testAction() types.AgentAction {
	return types.AgentAction{
		AgentID:             "agent-1",
		UserID:              "user-1",
		UserRole:            "analyst",
		AgentRole:           "assistant",
		Tool:                "search",
		Resource:            "docs/readme",
		ResourceSensitivity: "low",
		Action:              "read",
	}
}

// deniedAction is traffic the shipped policy denies outright: a contractor
// exporting a high-sensitivity resource. It uses the dataset taxonomy, so it
// stays a deny only as long as the rule really fires.
func deniedAction() types.AgentAction {
	action := testAction()
	action.UserRole = "contractor"
	action.AgentRole = "data_analytics_agent"
	action.Tool = "database_api"
	action.Resource = "customer_profile"
	action.ResourceSensitivity = "4"
	action.Action = "export_report"
	return action
}

func newAuthorizer(t *testing.T, store audit.Store, scorer modelclient.Client, opts ...func(*Options)) *Authorizer {
	t.Helper()
	options := Options{
		Policy:         policy.DefaultEngine(),
		Scorer:         scorer,
		AuditStore:     store,
		Logger:         quietLogger(),
		GatewayVersion: "test-gateway",
	}
	for _, apply := range opts {
		apply(&options)
	}
	return New(options)
}

func TestAuthorizeAllowsLowRisk(t *testing.T) {
	store := newMemoryStore()
	authorizer := newAuthorizer(t, store, modelclient.NewStaticClient(0.05, "safe"))

	response, err := authorizer.Authorize(context.Background(), testAction())
	require.NoError(t, err)

	require.Equal(t, types.DecisionAllow, response.Decision)
	require.Equal(t, 1, store.count())
	require.True(t, store.last().Policy.Allowed)
}

// TestAuthorizeScorerFailureDeniesAndPersistsMatchingPolicyResult covers the
// bug where a scorer failure returned deny but persisted a policy result that
// still said allow or escalate.
func TestAuthorizeScorerFailureDeniesAndPersistsMatchingPolicyResult(t *testing.T) {
	for name, scoreValue := range map[string]float64{"would-allow": 0.01, "would-escalate": 0.9} {
		t.Run(name, func(t *testing.T) {
			store := newMemoryStore()
			scorer := modelclient.NewStaticClient(scoreValue, "safe")
			scorer.Err = errors.New("model service unreachable")
			authorizer := newAuthorizer(t, store, scorer)

			response, err := authorizer.Authorize(context.Background(), testAction())
			require.NoError(t, err)

			require.Equal(t, types.DecisionDeny, response.Decision)

			persisted := store.last().Policy
			require.Equal(t, types.DecisionDeny, persisted.Decision, "persisted policy decision must match the returned decision")
			require.False(t, persisted.Allowed)
			require.False(t, persisted.Escalate)
			require.Contains(t, persisted.Matches, modelUnavailableMatchID)
			require.Contains(t, persisted.Reasons, modelUnavailableReason)
			require.Contains(t, response.Reasons, modelUnavailableReason)

			// The audit response and the persisted policy trail agree.
			require.Equal(t, persisted.Decision, store.last().Response.Decision)
		})
	}
}

func TestAuthorizeScorerFailureRecordsMaxRisk(t *testing.T) {
	store := newMemoryStore()
	scorer := modelclient.NewStaticClient(0.01, "safe")
	scorer.Err = errors.New("boom")
	authorizer := newAuthorizer(t, store, scorer)

	response, err := authorizer.Authorize(context.Background(), testAction())
	require.NoError(t, err)

	require.Equal(t, 1.0, response.RiskScore)
	require.Equal(t, "model_unavailable", store.last().Model.PredictedLabel)
}

func TestAuthorizeOOVRatioOverThresholdEscalatesAnAllow(t *testing.T) {
	store := newMemoryStore()
	scorer := modelclient.NewStaticClient(0.02, "safe")
	scorer.OOVRatio = 0.83
	scorer.OutOfVocabulary = []string{"tool=quantum_teleport"}
	authorizer := newAuthorizer(t, store, scorer, func(o *Options) { o.MaxOOVRatio = 0.5 })

	response, err := authorizer.Authorize(context.Background(), testAction())
	require.NoError(t, err)

	require.Equal(t, types.DecisionEscalate, response.Decision)
	require.Contains(t, strings.Join(response.Reasons, " | "), "out-of-vocabulary ratio 0.830")
	require.Contains(t, strings.Join(response.Reasons, " | "), "exceeds maximum 0.500")

	persisted := store.last().Policy
	require.Equal(t, types.DecisionEscalate, persisted.Decision)
	require.False(t, persisted.Allowed)
	require.True(t, persisted.Escalate)
	require.Contains(t, persisted.Matches, oovEscalateMatchID)
}

func TestAuthorizeOOVRatioAtOrBelowThresholdKeepsAllow(t *testing.T) {
	for name, ratio := range map[string]float64{"below": 0.10, "exactly at threshold": 0.5} {
		t.Run(name, func(t *testing.T) {
			store := newMemoryStore()
			scorer := modelclient.NewStaticClient(0.02, "safe")
			scorer.OOVRatio = ratio
			authorizer := newAuthorizer(t, store, scorer, func(o *Options) { o.MaxOOVRatio = 0.5 })

			response, err := authorizer.Authorize(context.Background(), testAction())
			require.NoError(t, err)

			require.Equal(t, types.DecisionAllow, response.Decision)
			require.NotContains(t, store.last().Policy.Matches, oovEscalateMatchID)
		})
	}
}

// TestAuthorizeOOVRatioNeverUpgradesADeny proves the OOV rule only ever
// tightens: a denied request stays denied.
func TestAuthorizeOOVRatioNeverUpgradesADeny(t *testing.T) {
	store := newMemoryStore()
	scorer := modelclient.NewStaticClient(0.02, "safe")
	scorer.OOVRatio = 0.99
	authorizer := newAuthorizer(t, store, scorer, func(o *Options) { o.MaxOOVRatio = 0.5 })

	action := deniedAction()

	response, err := authorizer.Authorize(context.Background(), action)
	require.NoError(t, err)

	require.Equal(t, types.DecisionDeny, response.Decision)
	require.Equal(t, types.DecisionDeny, store.last().Policy.Decision)
	require.NotContains(t, store.last().Policy.Matches, oovEscalateMatchID)
}

func TestAuthorizeOOVRatioLeavesAnEscalateAlone(t *testing.T) {
	store := newMemoryStore()
	scorer := modelclient.NewStaticClient(0.90, "risky")
	scorer.OOVRatio = 0.99
	authorizer := newAuthorizer(t, store, scorer, func(o *Options) { o.MaxOOVRatio = 0.5 })

	response, err := authorizer.Authorize(context.Background(), testAction())
	require.NoError(t, err)

	require.Equal(t, types.DecisionEscalate, response.Decision)
	require.NotContains(t, store.last().Policy.Matches, oovEscalateMatchID)
}

func TestAuthorizeScorerFailureBeatsOOVEscalate(t *testing.T) {
	store := newMemoryStore()
	scorer := modelclient.NewStaticClient(0.01, "safe")
	scorer.OOVRatio = 0.99
	scorer.Err = errors.New("down")
	authorizer := newAuthorizer(t, store, scorer, func(o *Options) { o.MaxOOVRatio = 0.5 })

	response, err := authorizer.Authorize(context.Background(), testAction())
	require.NoError(t, err)

	require.Equal(t, types.DecisionDeny, response.Decision)
}

func TestDefaultMaxOOVRatioIsUsedForInvalidConfiguration(t *testing.T) {
	store := newMemoryStore()
	for name, configured := range map[string]float64{"zero": 0, "negative": -1, "above one": 4} {
		t.Run(name, func(t *testing.T) {
			authorizer := newAuthorizer(t, store, modelclient.NewStaticClient(0.01, "safe"), func(o *Options) {
				o.MaxOOVRatio = configured
			})
			require.Equal(t, DefaultMaxOOVRatio, authorizer.MaxOOVRatio())
		})
	}
}

func TestAuthorizeRecordsProvenance(t *testing.T) {
	store := newMemoryStore()
	engine, err := policy.Load([]byte("version: 3\ndefault_decision: escalate\ndefault_reason: review\nrules: []\n"))
	require.NoError(t, err)

	scorer := modelclient.NewStaticClient(0.4, "safe")
	scorer.ModelVersion = "2.3.4"
	scorer.ModelArtifactSHA256 = "cafebabe"
	authorizer := newAuthorizer(t, store, scorer, func(o *Options) { o.Policy = engine })

	action := testAction()
	action.RequestID = "req-provenance"

	_, err = authorizer.Authorize(context.Background(), action)
	require.NoError(t, err)

	event := store.last()
	require.Equal(t, "3", event.PolicyVersion)
	require.Equal(t, engine.SHA256(), event.PolicySHA256)
	require.Equal(t, "test-gateway", event.GatewayVersion)
	require.GreaterOrEqual(t, event.DecisionLatencyMS, int64(0))
	require.Equal(t, "2.3.4", event.Model.ModelVersion)
	require.Equal(t, "cafebabe", event.Model.ModelArtifactSHA256)
	require.Equal(t, "req-provenance", event.Action.RequestID)
}

func TestAuthorizeReplayReturnsOriginalDecisionWithoutSecondEvent(t *testing.T) {
	store := newMemoryStore()
	scorer := modelclient.NewStaticClient(0.02, "safe")
	authorizer := newAuthorizer(t, store, scorer)

	action := testAction()
	action.RequestID = "req-replay"

	first, err := authorizer.Authorize(context.Background(), action)
	require.NoError(t, err)
	require.Equal(t, types.DecisionAllow, first.Decision)
	require.Equal(t, 1, store.count())

	// Change the world so a re-evaluation would produce a different answer.
	scorer.ScoreValue = 0.99

	second, err := authorizer.Authorize(context.Background(), action)
	require.NoError(t, err)

	require.Equal(t, first.Decision, second.Decision)
	require.Equal(t, first.AuditEventID, second.AuditEventID)
	require.Equal(t, 1, store.count(), "a replayed request_id must not create a second audit event")
}

func TestAuthorizeDuplicateInsertRaceReturnsOriginalDecision(t *testing.T) {
	store := newMemoryStore()
	authorizer := newAuthorizer(t, store, modelclient.NewStaticClient(0.02, "safe"))

	action := testAction()
	action.RequestID = "req-race"

	// Simulate losing the race: the fast-path lookup misses, the insert then
	// reports the conflict, and the retry lookup finds the winner's decision.
	original := types.AuthorizeResponse{
		Decision:     types.DecisionEscalate,
		AuditEventID: "00000000-0000-4000-8000-000000000099",
		RequestID:    action.RequestID,
	}
	store.byRequest[action.RequestID] = original
	store.lookupMisses = 1
	store.insertErr = audit.ErrDuplicateRequest

	response, err := authorizer.Authorize(context.Background(), action)
	require.NoError(t, err)

	require.Equal(t, original.Decision, response.Decision)
	require.Equal(t, original.AuditEventID, response.AuditEventID)
	require.Equal(t, 0, store.count())
}

func TestAuthorizeWithoutRequestIDSkipsReplayLookup(t *testing.T) {
	store := newMemoryStore()
	store.lookupErr = errors.New("lookup must not be called")
	authorizer := newAuthorizer(t, store, modelclient.NewStaticClient(0.02, "safe"))

	response, err := authorizer.Authorize(context.Background(), testAction())

	require.NoError(t, err)
	require.Equal(t, types.DecisionAllow, response.Decision)
}

func TestAuthorizeSurfacesStoreFailures(t *testing.T) {
	store := newMemoryStore()
	store.insertErr = errors.New("database is down")
	authorizer := newAuthorizer(t, store, modelclient.NewStaticClient(0.02, "safe"))

	_, err := authorizer.Authorize(context.Background(), testAction())

	require.Error(t, err)
	require.Contains(t, err.Error(), "database is down")
}

func TestAuthorizeSurfacesLookupFailures(t *testing.T) {
	store := newMemoryStore()
	store.lookupErr = errors.New("lookup exploded")
	authorizer := newAuthorizer(t, store, modelclient.NewStaticClient(0.02, "safe"))

	action := testAction()
	action.RequestID = "req-broken-lookup"

	_, err := authorizer.Authorize(context.Background(), action)

	require.Error(t, err)
	require.Contains(t, err.Error(), "lookup exploded")
}

func TestWithOverrideNeverSoftensADeny(t *testing.T) {
	deny := types.PolicyResult{Decision: types.DecisionDeny, Matches: []string{"rule"}, Reasons: []string{"nope"}}

	unchanged := withOverride(deny, types.DecisionEscalate, "escalate-id", "escalate reason")

	require.Equal(t, deny, unchanged)
}

func TestWithOverrideKeepsMatchAndReasonPairing(t *testing.T) {
	result := types.PolicyResult{
		Decision: types.DecisionAllow,
		Allowed:  true,
		Matches:  []string{"rule-a"},
		Reasons:  []string{"because a"},
	}

	overridden := withOverride(result, types.DecisionEscalate, "extra-id", "extra reason")

	require.Equal(t, []string{"rule-a", "extra-id"}, overridden.Matches)
	require.Equal(t, []string{"because a", "extra reason"}, overridden.Reasons)
	require.False(t, overridden.Allowed)
	require.True(t, overridden.Escalate)
}

func TestAuthorizeIsRaceFreeAcrossConcurrentRequests(t *testing.T) {
	store := newMemoryStore()
	authorizer := newAuthorizer(t, store, modelclient.NewStaticClient(0.02, "safe"))

	var waitGroup sync.WaitGroup
	errs := make(chan error, 16)
	for index := 0; index < 16; index++ {
		waitGroup.Add(1)
		go func(index int) {
			defer waitGroup.Done()
			action := testAction()
			action.RequestID = fmt.Sprintf("req-concurrent-%d", index)
			if _, err := authorizer.Authorize(context.Background(), action); err != nil {
				errs <- err
			}
		}(index)
	}
	waitGroup.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}

	require.Equal(t, 16, store.count())
}
