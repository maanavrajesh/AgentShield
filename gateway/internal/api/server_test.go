package api

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/maanavrajesh/AgentShield/gateway/internal/audit"
	"github.com/maanavrajesh/AgentShield/gateway/internal/authz"
	"github.com/maanavrajesh/AgentShield/gateway/internal/modelclient"
	"github.com/maanavrajesh/AgentShield/gateway/internal/policy"
	"github.com/maanavrajesh/AgentShield/gateway/internal/types"
)

// --- test doubles -----------------------------------------------------------

type stubAuthorizer struct {
	mu       sync.Mutex
	calls    []types.AgentAction
	response types.AuthorizeResponse
	err      error
}

func (a *stubAuthorizer) Authorize(_ context.Context, action types.AgentAction) (types.AuthorizeResponse, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.calls = append(a.calls, action)
	if a.err != nil {
		return types.AuthorizeResponse{}, a.err
	}
	response := a.response
	response.RequestID = action.RequestID
	return response, nil
}

func (a *stubAuthorizer) lastAction() types.AgentAction {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.calls[len(a.calls)-1]
}

type stubStore struct {
	mu          sync.Mutex
	inserted    []types.AuditEvent
	events      []types.AuditEventRecord
	head        types.ChainHead
	listErr     error
	headErr     error
	verifyErr   error
	lastList    audit.ListOptions
	lastVerify  audit.VerifyOptions
	verifyValue types.AuditVerification
}

func (s *stubStore) InsertAuditEvent(_ context.Context, event types.AuditEvent) (types.AuditEvent, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	event.ID = fmt.Sprintf("00000000-0000-4000-8000-%012d", len(s.inserted)+1)
	event.Response.AuditEventID = event.ID
	event.Response.RequestID = event.Action.RequestID
	s.inserted = append(s.inserted, event)
	return event, nil
}

func (s *stubStore) lastInserted() types.AuditEvent {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.inserted[len(s.inserted)-1]
}

// ListAuditEvents mirrors the Postgres keyset semantics: an exclusive
// (AfterPosition, BeforePosition) window, sorted by Order, capped at Limit.
// s.events is held in ascending chain_position order.
func (s *stubStore) ListAuditEvents(_ context.Context, opts audit.ListOptions) ([]types.AuditEventRecord, error) {
	s.lastList = opts
	if s.listErr != nil {
		return nil, s.listErr
	}

	window := make([]types.AuditEventRecord, 0, len(s.events))
	for _, event := range s.events {
		if event.ChainPosition <= opts.AfterPosition {
			continue
		}
		if opts.BeforePosition != 0 && event.ChainPosition >= opts.BeforePosition {
			continue
		}
		window = append(window, event)
	}

	if opts.Order == audit.OrderDescending {
		reversed := make([]types.AuditEventRecord, 0, len(window))
		for index := len(window) - 1; index >= 0; index-- {
			reversed = append(reversed, window[index])
		}
		window = reversed
	}

	if opts.Limit > 0 && len(window) > opts.Limit {
		window = window[:opts.Limit]
	}
	return window, nil
}

func (s *stubStore) VerifyAuditChain(_ context.Context, opts audit.VerifyOptions) (types.AuditVerification, error) {
	s.lastVerify = opts
	if s.verifyErr != nil {
		return types.AuditVerification{}, s.verifyErr
	}
	return s.verifyValue, nil
}

func (s *stubStore) ChainHead(context.Context) (types.ChainHead, error) {
	if s.headErr != nil {
		return types.ChainHead{}, s.headErr
	}
	return s.head, nil
}

func (s *stubStore) LookupAuthorizationRequest(context.Context, string) (types.AuthorizeResponse, bool, error) {
	return types.AuthorizeResponse{}, false, nil
}

type stubPolicy struct {
	loaded bool
}

func (p stubPolicy) Loaded() bool    { return p.loaded }
func (p stubPolicy) Version() string { return "1" }
func (p stubPolicy) SHA256() string  { return "abc123" }

type stubPinger struct{ err error }

func (p stubPinger) Ping(context.Context) error { return p.err }

type stubModel struct{ err error }

func (m stubModel) Health(context.Context) error { return m.err }

// --- helpers ----------------------------------------------------------------

func quietLogger() *slog.Logger {
	return slog.New(slog.NewTextHandler(io.Discard, nil))
}

func validBody() map[string]any {
	return map[string]any{
		"agent_id":             "agent-1",
		"user_id":              "user-1",
		"user_role":            "analyst",
		"agent_role":           "assistant",
		"tool":                 "search",
		"resource":             "docs/readme",
		"resource_sensitivity": "low",
		"action":               "read",
	}
}

func newTestServer(t *testing.T, apply ...func(*Options)) (*Server, *stubAuthorizer, *stubStore) {
	t.Helper()
	authorizer := &stubAuthorizer{response: types.AuthorizeResponse{
		Decision:     types.DecisionAllow,
		RiskScore:    0.1,
		Reasons:      []string{"low risk"},
		AuditEventID: "00000000-0000-4000-8000-000000000001",
	}}
	store := &stubStore{}
	options := Options{
		Authorizer: authorizer,
		AuditStore: store,
		Logger:     quietLogger(),
		DB:         stubPinger{},
		Policy:     stubPolicy{loaded: true},
		Model:      stubModel{},
	}
	for _, fn := range apply {
		fn(&options)
	}
	return New(options), authorizer, store
}

func doJSON(t *testing.T, server *Server, method string, target string, body string) *httptest.ResponseRecorder {
	t.Helper()
	request := httptest.NewRequest(method, target, strings.NewReader(body))
	request.Header.Set("Content-Type", "application/json")
	recorder := httptest.NewRecorder()
	server.Routes().ServeHTTP(recorder, request)
	return recorder
}

func postJSON(t *testing.T, server *Server, payload any) *httptest.ResponseRecorder {
	t.Helper()
	encoded, err := json.Marshal(payload)
	require.NoError(t, err)
	return doJSON(t, server, http.MethodPost, "/v1/authorize", string(encoded))
}

func decodeBody(t *testing.T, recorder *httptest.ResponseRecorder) map[string]any {
	t.Helper()
	var payload map[string]any
	require.NoError(t, json.Unmarshal(recorder.Body.Bytes(), &payload))
	return payload
}

// --- authorize input validation ---------------------------------------------

func TestAuthorizeAcceptsValidRequest(t *testing.T) {
	server, _, _ := newTestServer(t)

	recorder := postJSON(t, server, validBody())

	require.Equal(t, http.StatusOK, recorder.Code)
	payload := decodeBody(t, recorder)
	require.Equal(t, types.DecisionAllow, payload["decision"])
	require.NotEmpty(t, payload["request_id"])
}

func TestAuthorizeRejectsMalformedJSON(t *testing.T) {
	server, _, _ := newTestServer(t)

	for name, body := range map[string]string{
		"truncated object": `{"agent_id":`,
		"not an object":    `["agent_id"]`,
		"empty body":       ``,
		"garbage":          `not json at all`,
	} {
		t.Run(name, func(t *testing.T) {
			recorder := doJSON(t, server, http.MethodPost, "/v1/authorize", body)
			require.Equal(t, http.StatusBadRequest, recorder.Code)
			require.Contains(t, decodeBody(t, recorder)["error"], "invalid JSON body")
		})
	}
}

// TestAuthorizeRejectsUnknownFields also pins that the 400 names the offending
// field: with DisallowUnknownFields a bare "invalid JSON body" leaves a client
// with no way to find the mistake.
func TestAuthorizeRejectsUnknownFields(t *testing.T) {
	server, _, _ := newTestServer(t)

	body := validBody()
	body["shadow_admin"] = true

	recorder := postJSON(t, server, body)

	require.Equal(t, http.StatusBadRequest, recorder.Code)
	message, _ := decodeBody(t, recorder)["error"].(string)
	require.Contains(t, message, "invalid JSON body")
	require.Contains(t, message, "shadow_admin")
}

func TestDecodeErrorDetailIsTruncated(t *testing.T) {
	server, _, _ := newTestServer(t)

	body := validBody()
	body[strings.Repeat("z", 4096)] = 1

	recorder := postJSON(t, server, body)

	require.Equal(t, http.StatusBadRequest, recorder.Code)
	message, _ := decodeBody(t, recorder)["error"].(string)
	require.LessOrEqual(t, len(message), len("invalid JSON body: ")+maxDecodeErrorDetail+3)
	require.True(t, strings.HasSuffix(message, "..."), "a long decode error must be truncated, not reflected wholesale")
}

// TestAuthorizeAcceptsSensitivityAsNumberOrString is the interop regression
// test: the dataset encodes resource_sensitivity as an integer 1-5, and every
// such request used to fail with a bare 400.
func TestAuthorizeAcceptsSensitivityAsNumberOrString(t *testing.T) {
	cases := map[string]struct {
		raw      string
		expected types.Sensitivity
	}{
		"named string":       {`"high"`, "high"},
		"numeric string":     {`"4"`, "4"},
		"json number":        {`4`, "4"},
		"lowest level":       {`0`, "0"},
		"highest level":      {`5`, "5"},
		"integral float":     {`4.0`, "4"},
		"integral exponent":  {`4e0`, "4"},
		"unrecognized label": {`"banana"`, "banana"},
	}

	for name, testCase := range cases {
		t.Run(name, func(t *testing.T) {
			server, authorizer, _ := newTestServer(t)

			recorder := doJSON(t, server, http.MethodPost, "/v1/authorize", bodyWithRawSensitivity(t, testCase.raw))

			require.Equal(t, http.StatusOK, recorder.Code, recorder.Body.String())
			require.Equal(t, testCase.expected, authorizer.lastAction().ResourceSensitivity)
		})
	}
}

func TestAuthorizeRejectsUnusableSensitivityForms(t *testing.T) {
	cases := map[string]struct {
		raw    string
		detail string
	}{
		"fractional number":  {`4.5`, "must be a whole number"},
		"negative fraction":  {`-0.5`, "must be a whole number"},
		"above the maximum":  {`9`, "must be between 0 and 5"},
		"far above":          {`400`, "must be between 0 and 5"},
		"negative number":    {`-1`, "must be between 0 and 5"},
		"null":               {`null`, "but was null"},
		"boolean true":       {`true`, "but was a boolean"},
		"boolean false":      {`false`, "but was a boolean"},
		"object":             {`{"level":4}`, "but was an object"},
		"array":              {`[4]`, "but was an array"},
		"missing when empty": {`""`, "resource_sensitivity is required"},
	}

	for name, testCase := range cases {
		t.Run(name, func(t *testing.T) {
			server, _, _ := newTestServer(t)

			recorder := doJSON(t, server, http.MethodPost, "/v1/authorize", bodyWithRawSensitivity(t, testCase.raw))

			require.Equal(t, http.StatusBadRequest, recorder.Code)
			message, _ := decodeBody(t, recorder)["error"].(string)
			require.Contains(t, message, testCase.detail)
			if testCase.raw != `""` {
				require.Contains(t, message, "resource_sensitivity", "the 400 must name the field at fault")
			}
		})
	}
}

// bodyWithRawSensitivity builds a valid authorize body with resource_sensitivity
// spliced in as raw JSON, so the wire type under test is exactly what is sent.
func bodyWithRawSensitivity(t *testing.T, raw string) string {
	t.Helper()

	body := validBody()
	delete(body, "resource_sensitivity")
	encoded, err := json.Marshal(body)
	require.NoError(t, err)

	return fmt.Sprintf(`{"resource_sensitivity":%s,%s`, raw, strings.TrimPrefix(string(encoded), "{"))
}

func TestAuthorizeRejectsTrailingJSON(t *testing.T) {
	server, _, _ := newTestServer(t)
	encoded, err := json.Marshal(validBody())
	require.NoError(t, err)

	recorder := doJSON(t, server, http.MethodPost, "/v1/authorize", string(encoded)+`{"agent_id":"other"}`)

	require.Equal(t, http.StatusBadRequest, recorder.Code)
	require.Equal(t, "body must contain exactly one JSON object", decodeBody(t, recorder)["error"])
}

func TestAuthorizeRejectsOversizedBody(t *testing.T) {
	server, _, _ := newTestServer(t)

	body := validBody()
	body["metadata"] = map[string]string{"padding": strings.Repeat("A", (1<<20)+1024)}

	recorder := postJSON(t, server, body)

	require.Equal(t, http.StatusBadRequest, recorder.Code)
	message, _ := decodeBody(t, recorder)["error"].(string)
	require.Contains(t, message, "invalid JSON body")
	require.Contains(t, message, "request body too large")
}

func TestAuthorizeRejectsMissingRequiredFields(t *testing.T) {
	required := []string{
		"agent_id", "user_id", "user_role", "agent_role",
		"tool", "resource", "resource_sensitivity", "action",
	}
	server, _, _ := newTestServer(t)

	for _, field := range required {
		t.Run("missing "+field, func(t *testing.T) {
			body := validBody()
			delete(body, field)

			recorder := postJSON(t, server, body)

			require.Equal(t, http.StatusBadRequest, recorder.Code)
			require.Equal(t, field+" is required", decodeBody(t, recorder)["error"])
		})
	}
}

func TestAuthorizeRejectsOverlongRequestIdentity(t *testing.T) {
	server, _, _ := newTestServer(t)

	for field, message := range map[string]string{
		"request_id": "request_id must be at most 200 characters",
		"nonce":      "nonce must be at most 200 characters",
	} {
		t.Run(field, func(t *testing.T) {
			body := validBody()
			body[field] = strings.Repeat("x", 201)

			recorder := postJSON(t, server, body)

			require.Equal(t, http.StatusBadRequest, recorder.Code)
			require.Equal(t, message, decodeBody(t, recorder)["error"])
		})
	}
}

func TestAuthorizeReturns500WhenAuthorizerFails(t *testing.T) {
	server, authorizer, _ := newTestServer(t)
	authorizer.err = errors.New("boom")

	recorder := postJSON(t, server, validBody())

	require.Equal(t, http.StatusInternalServerError, recorder.Code)
	require.Equal(t, "authorization failed", decodeBody(t, recorder)["error"])
}

// --- clock skew -------------------------------------------------------------

func TestAuthorizeClockSkewHandling(t *testing.T) {
	now := time.Date(2026, time.June, 1, 12, 0, 0, 0, time.UTC)

	cases := []struct {
		name       string
		timestamp  any
		wantStatus int
		wantError  string
	}{
		{"absent", nil, http.StatusOK, ""},
		{"empty string", "", http.StatusOK, ""},
		{"just inside past window", now.Add(-4 * time.Minute).Format(time.RFC3339), http.StatusOK, ""},
		{"just inside future window", now.Add(4 * time.Minute).Format(time.RFC3339), http.StatusOK, ""},
		{"too far in the past", now.Add(-30 * time.Minute).Format(time.RFC3339), http.StatusBadRequest, "timestamp is outside the permitted clock skew of 5m0s"},
		{"too far in the future", now.Add(30 * time.Minute).Format(time.RFC3339), http.StatusBadRequest, "timestamp is outside the permitted clock skew of 5m0s"},
		{"malformed", "yesterday afternoon", http.StatusBadRequest, "timestamp must be an RFC3339 datetime"},
		{"date only", "2026-06-01", http.StatusBadRequest, "timestamp must be an RFC3339 datetime"},
		{"unix seconds", "1780000000", http.StatusBadRequest, "timestamp must be an RFC3339 datetime"},
	}

	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			server, _, _ := newTestServer(t, func(o *Options) {
				o.MaxClockSkew = 5 * time.Minute
				o.Now = func() time.Time { return now }
			})

			body := validBody()
			if testCase.timestamp != nil {
				body["timestamp"] = testCase.timestamp
			}

			recorder := postJSON(t, server, body)

			require.Equal(t, testCase.wantStatus, recorder.Code)
			if testCase.wantError != "" {
				require.Equal(t, testCase.wantError, decodeBody(t, recorder)["error"])
			}
		})
	}
}

func TestClockSkewWindowIsConfigurable(t *testing.T) {
	now := time.Date(2026, time.June, 1, 12, 0, 0, 0, time.UTC)
	server, _, _ := newTestServer(t, func(o *Options) {
		o.MaxClockSkew = time.Second
		o.Now = func() time.Time { return now }
	})

	body := validBody()
	body["timestamp"] = now.Add(-10 * time.Second).Format(time.RFC3339)

	recorder := postJSON(t, server, body)

	require.Equal(t, http.StatusBadRequest, recorder.Code)
	require.Contains(t, decodeBody(t, recorder)["error"], "clock skew of 1s")
}

func TestDefaultClockSkewIsFiveMinutes(t *testing.T) {
	server, _, _ := newTestServer(t, func(o *Options) { o.MaxClockSkew = 0 })
	require.Equal(t, DefaultMaxClockSkew, server.maxClockSkew)
}

// --- request identity -------------------------------------------------------

func TestServerMintsRequestIDWhenAbsent(t *testing.T) {
	server, authorizer, _ := newTestServer(t)

	recorder := postJSON(t, server, validBody())
	require.Equal(t, http.StatusOK, recorder.Code)

	minted := authorizer.lastAction().RequestID
	require.Len(t, minted, 36)
	require.Equal(t, byte('4'), minted[14], "must be a version 4 UUID")
	require.Contains(t, "89ab", string(minted[19]), "must use the RFC 4122 variant")
	require.Equal(t, minted, decodeBody(t, recorder)["request_id"])
	require.Equal(t, minted, recorder.Header().Get("X-Request-Id"))
}

func TestServerPreservesSuppliedRequestID(t *testing.T) {
	server, authorizer, _ := newTestServer(t)

	body := validBody()
	body["request_id"] = "client-supplied-id"
	body["nonce"] = "abc123"

	recorder := postJSON(t, server, body)

	require.Equal(t, http.StatusOK, recorder.Code)
	require.Equal(t, "client-supplied-id", authorizer.lastAction().RequestID)
	require.Equal(t, "abc123", authorizer.lastAction().Nonce)
	require.Equal(t, "client-supplied-id", decodeBody(t, recorder)["request_id"])
}

func TestNewRequestIDIsUnique(t *testing.T) {
	seen := make(map[string]struct{}, 512)
	for index := 0; index < 512; index++ {
		id, err := NewRequestID()
		require.NoError(t, err)
		require.NotContains(t, seen, id)
		seen[id] = struct{}{}
	}
}

// --- audit endpoints --------------------------------------------------------

func recordsAt(positions ...int64) []types.AuditEventRecord {
	events := make([]types.AuditEventRecord, 0, len(positions))
	for _, position := range positions {
		events = append(events, types.AuditEventRecord{
			ID:                 fmt.Sprintf("00000000-0000-4000-8000-%012d", position),
			ChainPosition:      position,
			ChainSchemaVersion: types.ChainSchemaVersionV2,
		})
	}
	return events
}

func TestAuditEventsUsesDefaultLimit(t *testing.T) {
	server, _, store := newTestServer(t)
	store.events = recordsAt(1, 2, 3)
	store.head = types.ChainHead{Position: 3}

	recorder := doJSON(t, server, http.MethodGet, "/v1/audit/events", "")

	require.Equal(t, http.StatusOK, recorder.Code)
	require.Equal(t, audit.DefaultListLimit, store.lastList.Limit)

	payload := decodeBody(t, recorder)
	require.Len(t, payload["events"], 3)
	require.Equal(t, false, payload["has_more"])
	require.Equal(t, "", payload["next_cursor"])
}

func TestAuditEventsReportsNextCursorWhenMoreRemain(t *testing.T) {
	server, _, store := newTestServer(t)
	store.events = recordsAt(1, 2, 3, 4, 5)
	store.head = types.ChainHead{Position: 5}

	recorder := doJSON(t, server, http.MethodGet, "/v1/audit/events?limit=2", "")

	require.Equal(t, http.StatusOK, recorder.Code)
	payload := decodeBody(t, recorder)
	require.Len(t, payload["events"], 2)
	require.Equal(t, true, payload["has_more"])
	require.Equal(t, "2", payload["next_cursor"])
}

type eventsPage struct {
	Events     []types.AuditEventRecord `json:"events"`
	NextCursor string                   `json:"next_cursor"`
	HasMore    bool                     `json:"has_more"`
	Order      string                   `json:"order"`
}

// walkPages follows next_cursor to exhaustion and returns every chain position
// it saw, in the order it saw them.
func walkPages(t *testing.T, server *Server, order string, limit int) []int64 {
	t.Helper()

	positions := make([]int64, 0)
	cursor := ""
	for pages := 0; pages < 50; pages++ {
		target := fmt.Sprintf("/v1/audit/events?limit=%d", limit)
		if order != "" {
			target += "&order=" + order
		}
		if cursor != "" {
			target += "&cursor=" + cursor
		}

		recorder := doJSON(t, server, http.MethodGet, target, "")
		require.Equal(t, http.StatusOK, recorder.Code)

		var page eventsPage
		require.NoError(t, json.Unmarshal(recorder.Body.Bytes(), &page))
		for _, event := range page.Events {
			positions = append(positions, event.ChainPosition)
		}
		if !page.HasMore {
			require.Empty(t, page.NextCursor, "a final page must not advertise a cursor")
			return positions
		}
		require.NotEmpty(t, page.NextCursor)
		cursor = page.NextCursor
	}
	t.Fatal("cursor walk did not terminate")
	return nil
}

func TestAuditEventsCursorWalkCoversEveryEventOnce(t *testing.T) {
	all := []int64{1, 2, 3, 4, 5, 6, 7}

	cases := map[string]struct {
		order    string
		expected []int64
	}{
		"default order":      {"", []int64{1, 2, 3, 4, 5, 6, 7}},
		"explicit ascending": {"asc", []int64{1, 2, 3, 4, 5, 6, 7}},
		"descending":         {"desc", []int64{7, 6, 5, 4, 3, 2, 1}},
	}

	for name, testCase := range cases {
		t.Run(name, func(t *testing.T) {
			server, _, store := newTestServer(t)
			store.events = recordsAt(all...)
			store.head = types.ChainHead{Position: 7, FirstPosition: 1}

			positions := walkPages(t, server, testCase.order, 3)

			require.Equal(t, testCase.expected, positions,
				"a full walk must cover every event exactly once, in order, with no duplicates")

			unique := make(map[int64]struct{}, len(positions))
			for _, position := range positions {
				unique[position] = struct{}{}
			}
			require.Len(t, unique, len(all))
		})
	}
}

// TestAuditEventsCursorWalkHandlesGaps covers chain positions left behind by a
// rolled-back duplicate insert: the sequence value is consumed, so positions
// are not always contiguous and has_more must key off the real bounds.
func TestAuditEventsCursorWalkHandlesGaps(t *testing.T) {
	positions := []int64{4, 5, 9, 10, 17}

	for _, order := range []string{"asc", "desc"} {
		t.Run(order, func(t *testing.T) {
			server, _, store := newTestServer(t)
			store.events = recordsAt(positions...)
			store.head = types.ChainHead{Position: 17, FirstPosition: 4}

			walked := walkPages(t, server, order, 2)

			require.Len(t, walked, len(positions))
			if order == "desc" {
				require.Equal(t, []int64{17, 10, 9, 5, 4}, walked)
			} else {
				require.Equal(t, positions, walked)
			}
		})
	}
}

func TestAuditEventsDescendingReturnsNewestFirstFromHead(t *testing.T) {
	server, _, store := newTestServer(t)
	store.events = recordsAt(1, 2, 3, 4, 5)
	store.head = types.ChainHead{Position: 5, FirstPosition: 1}

	recorder := doJSON(t, server, http.MethodGet, "/v1/audit/events?order=desc&limit=2", "")

	require.Equal(t, http.StatusOK, recorder.Code)

	var page eventsPage
	require.NoError(t, json.Unmarshal(recorder.Body.Bytes(), &page))
	require.Equal(t, "desc", page.Order)
	require.Len(t, page.Events, 2)
	require.EqualValues(t, 5, page.Events[0].ChainPosition, "an operator dashboard must see the newest event first")
	require.EqualValues(t, 4, page.Events[1].ChainPosition)
	require.True(t, page.HasMore)
	require.Equal(t, "4", page.NextCursor)

	// The first descending page is unbounded: it starts at the head.
	require.Equal(t, audit.OrderDescending, store.lastList.Order)
	require.Zero(t, store.lastList.BeforePosition)
	require.Zero(t, store.lastList.AfterPosition)

	// The next page turns that cursor into an exclusive upper bound, never a
	// lower bound.
	next := doJSON(t, server, http.MethodGet, "/v1/audit/events?order=desc&limit=2&cursor="+page.NextCursor, "")
	require.Equal(t, http.StatusOK, next.Code)
	require.EqualValues(t, 4, store.lastList.BeforePosition)
	require.Zero(t, store.lastList.AfterPosition)

	require.NoError(t, json.Unmarshal(next.Body.Bytes(), &page))
	require.EqualValues(t, 3, page.Events[0].ChainPosition)
	require.EqualValues(t, 2, page.Events[1].ChainPosition)
}

func TestAuditEventsDescendingLastPageHasNoMore(t *testing.T) {
	server, _, store := newTestServer(t)
	store.events = recordsAt(1, 2, 3)
	store.head = types.ChainHead{Position: 3, FirstPosition: 1}

	recorder := doJSON(t, server, http.MethodGet, "/v1/audit/events?order=desc&limit=3", "")

	var page eventsPage
	require.NoError(t, json.Unmarshal(recorder.Body.Bytes(), &page))
	require.False(t, page.HasMore)
	require.Empty(t, page.NextCursor)
}

func TestAuditEventsAscendingSendsAscendingOptions(t *testing.T) {
	server, _, store := newTestServer(t)
	store.events = recordsAt(1, 2, 3)
	store.head = types.ChainHead{Position: 3, FirstPosition: 1}

	recorder := doJSON(t, server, http.MethodGet, "/v1/audit/events?cursor=1", "")

	require.Equal(t, http.StatusOK, recorder.Code)
	require.Equal(t, audit.OrderAscending, store.lastList.Order)
	require.EqualValues(t, 1, store.lastList.AfterPosition)
	require.Zero(t, store.lastList.BeforePosition, "ascending pages must not set an upper bound")
	require.Equal(t, "asc", decodeBody(t, recorder)["order"])
}

func TestAuditEventsRejectsUnknownOrder(t *testing.T) {
	server, _, _ := newTestServer(t)

	for _, value := range []string{"ascending", "descending", "newest", "DESC ending", "1"} {
		t.Run(value, func(t *testing.T) {
			recorder := doJSON(t, server, http.MethodGet, "/v1/audit/events?order="+url.QueryEscape(value), "")

			require.Equal(t, http.StatusBadRequest, recorder.Code)
			require.Equal(t, `order must be "asc" or "desc"`, decodeBody(t, recorder)["error"])
		})
	}
}

func TestAuditEventsAcceptsOrderCasingAndWhitespace(t *testing.T) {
	server, _, store := newTestServer(t)
	store.events = recordsAt(1, 2)
	store.head = types.ChainHead{Position: 2, FirstPosition: 1}

	for _, value := range []string{"DESC", "Desc", " desc "} {
		t.Run(value, func(t *testing.T) {
			recorder := doJSON(t, server, http.MethodGet, "/v1/audit/events?order="+url.QueryEscape(value), "")

			require.Equal(t, http.StatusOK, recorder.Code)
			require.Equal(t, audit.OrderDescending, store.lastList.Order)
		})
	}
}

func TestAuditEventsRejectsInvalidPagination(t *testing.T) {
	server, _, _ := newTestServer(t)

	cases := map[string]string{
		"limit=0":       "limit must be between 1 and 500",
		"limit=501":     "limit must be between 1 and 500",
		"limit=-4":      "limit must be between 1 and 500",
		"limit=many":    "limit must be an integer",
		"cursor=abc":    "cursor must be a non-negative integer",
		"cursor=-1":     "cursor must be a non-negative integer",
		"cursor=1.5":    "cursor must be a non-negative integer",
		"limit=1000000": "limit must be between 1 and 500",
	}
	for query, message := range cases {
		t.Run(query, func(t *testing.T) {
			recorder := doJSON(t, server, http.MethodGet, "/v1/audit/events?"+query, "")

			require.Equal(t, http.StatusBadRequest, recorder.Code)
			require.Equal(t, message, decodeBody(t, recorder)["error"])
		})
	}
}

func TestAuditEventsKeepsEventsKeyForFrontend(t *testing.T) {
	server, _, store := newTestServer(t)
	store.events = nil
	store.head = types.ChainHead{Empty: true}

	recorder := doJSON(t, server, http.MethodGet, "/v1/audit/events", "")

	require.Equal(t, http.StatusOK, recorder.Code)
	payload := decodeBody(t, recorder)
	require.Contains(t, payload, "events")
	require.NotNil(t, payload["events"])
}

func TestAuditEventsReturns500OnStoreFailure(t *testing.T) {
	server, _, store := newTestServer(t)
	store.listErr = errors.New("database down")

	recorder := doJSON(t, server, http.MethodGet, "/v1/audit/events", "")

	require.Equal(t, http.StatusInternalServerError, recorder.Code)
}

func TestAuditVerifyPassesFromPosition(t *testing.T) {
	server, _, store := newTestServer(t)
	store.verifyValue = types.AuditVerification{Valid: true, TotalEventsVerified: 4, FromPosition: 9}

	recorder := doJSON(t, server, http.MethodGet, "/v1/audit/verify?from=9", "")

	require.Equal(t, http.StatusOK, recorder.Code)
	require.Equal(t, int64(9), store.lastVerify.From)
	require.Equal(t, true, decodeBody(t, recorder)["valid"])
}

func TestAuditVerifyRejectsInvalidFrom(t *testing.T) {
	server, _, _ := newTestServer(t)

	recorder := doJSON(t, server, http.MethodGet, "/v1/audit/verify?from=-2", "")

	require.Equal(t, http.StatusBadRequest, recorder.Code)
	require.Equal(t, "from must be a non-negative integer", decodeBody(t, recorder)["error"])
}

func TestAuditChainHead(t *testing.T) {
	server, _, store := newTestServer(t)
	store.head = types.ChainHead{Position: 42, EventID: "event-42", EventHash: "hash-42"}

	recorder := doJSON(t, server, http.MethodGet, "/v1/audit/chain/head", "")

	require.Equal(t, http.StatusOK, recorder.Code)
	payload := decodeBody(t, recorder)
	require.EqualValues(t, 42, payload["position"])
	require.Equal(t, "hash-42", payload["event_hash"])
}

func TestAuditVerifyReturns500OnStoreFailure(t *testing.T) {
	server, _, store := newTestServer(t)
	store.verifyErr = errors.New("verification exploded")

	recorder := doJSON(t, server, http.MethodGet, "/v1/audit/verify", "")

	require.Equal(t, http.StatusInternalServerError, recorder.Code)
	require.Equal(t, "verify audit chain failed", decodeBody(t, recorder)["error"])
}

func TestAuditChainHeadReturns500OnStoreFailure(t *testing.T) {
	server, _, store := newTestServer(t)
	store.headErr = errors.New("head lookup failed")

	recorder := doJSON(t, server, http.MethodGet, "/v1/audit/chain/head", "")

	require.Equal(t, http.StatusInternalServerError, recorder.Code)
	require.Equal(t, "load audit chain head failed", decodeBody(t, recorder)["error"])
}

func TestAuditEventsReturns500WhenChainHeadFails(t *testing.T) {
	server, _, store := newTestServer(t)
	store.events = recordsAt(1, 2)
	store.headErr = errors.New("head lookup failed")

	recorder := doJSON(t, server, http.MethodGet, "/v1/audit/events", "")

	require.Equal(t, http.StatusInternalServerError, recorder.Code)
}

// --- end-to-end wiring ------------------------------------------------------

// TestAuthorizeEndToEndAcceptsDatasetShapedRequest wires the real authorizer,
// the real policy engine and a real audit record against the HTTP handler. It
// is the regression test for the live-stack failure where every simulated
// action was rejected because the dataset sends resource_sensitivity as an
// integer.
func TestAuthorizeEndToEndAcceptsDatasetShapedRequest(t *testing.T) {
	cases := map[string]struct {
		raw              string
		stored           string
		expectedDecision string
	}{
		"numeric high sensitivity": {`4`, "4", types.DecisionAllow},
		"numeric critical":         {`5`, "5", types.DecisionAllow},
		"named label":              {`"high"`, "high", types.DecisionAllow},
		"numeric string":           {`"4"`, "4", types.DecisionAllow},
	}

	for name, testCase := range cases {
		t.Run(name, func(t *testing.T) {
			store := &stubStore{}
			authorizer := authz.New(authz.Options{
				Policy:         policy.DefaultEngine(),
				Scorer:         modelclient.NewStaticClient(0.05, "safe"),
				AuditStore:     store,
				Logger:         quietLogger(),
				GatewayVersion: "e2e-test",
			})
			server := New(Options{
				Authorizer: authorizer,
				AuditStore: store,
				Logger:     quietLogger(),
				DB:         stubPinger{},
				Policy:     stubPolicy{loaded: true},
				Model:      stubModel{},
			})

			recorder := doJSON(t, server, http.MethodPost, "/v1/authorize", bodyWithRawSensitivity(t, testCase.raw))

			require.Equal(t, http.StatusOK, recorder.Code, recorder.Body.String())

			payload := decodeBody(t, recorder)
			require.Equal(t, testCase.expectedDecision, payload["decision"])
			require.NotEmpty(t, payload["audit_event_id"])
			require.NotEmpty(t, payload["request_id"])

			// The audited action carries the canonical string form.
			event := store.lastInserted()
			require.Equal(t, types.Sensitivity(testCase.stored), event.Action.ResourceSensitivity)

			// A recognized level must not be flagged as unparseable.
			for _, reason := range event.Response.Reasons {
				require.NotContains(t, reason, "is not recognized")
			}
		})
	}
}

// TestAuthorizeEndToEndUnknownSensitivityStillFailsClosed pairs with the above:
// a label the engine cannot parse is accepted on the wire but ranked at the
// maximum, so it escalates rather than being allowed.
func TestAuthorizeEndToEndUnknownSensitivityStillFailsClosed(t *testing.T) {
	store := &stubStore{}
	authorizer := authz.New(authz.Options{
		Policy:     policy.DefaultEngine(),
		Scorer:     modelclient.NewStaticClient(0.05, "safe"),
		AuditStore: store,
		Logger:     quietLogger(),
	})
	server := New(Options{
		Authorizer: authorizer,
		AuditStore: store,
		Logger:     quietLogger(),
		DB:         stubPinger{},
		Policy:     stubPolicy{loaded: true},
		Model:      stubModel{},
	})

	body := validBody()
	body["resource_sensitivity"] = "banana"
	body["action"] = "delete_record"

	recorder := postJSON(t, server, body)

	require.Equal(t, http.StatusOK, recorder.Code)
	payload := decodeBody(t, recorder)
	require.Equal(t, types.DecisionEscalate, payload["decision"])

	event := store.lastInserted()
	require.False(t, event.Policy.Allowed)
	require.Contains(t, strings.Join(event.Response.Reasons, " | "), "is not recognized")
}

// --- health endpoints -------------------------------------------------------

func TestHealthAndLiveAreStatic(t *testing.T) {
	server, _, _ := newTestServer(t, func(o *Options) {
		o.DB = stubPinger{err: errors.New("down")}
		o.Model = stubModel{err: errors.New("down")}
		o.Policy = stubPolicy{loaded: false}
	})

	health := doJSON(t, server, http.MethodGet, "/health", "")
	require.Equal(t, http.StatusOK, health.Code)
	require.Equal(t, "ok", decodeBody(t, health)["status"])

	live := doJSON(t, server, http.MethodGet, "/live", "")
	require.Equal(t, http.StatusOK, live.Code)
	require.Equal(t, "alive", decodeBody(t, live)["status"])
}

func TestReadyReportsOKWhenEveryDependencyIsHealthy(t *testing.T) {
	server, _, _ := newTestServer(t, func(o *Options) { o.GatewayVersion = "v1.2.3" })

	recorder := doJSON(t, server, http.MethodGet, "/ready", "")

	require.Equal(t, http.StatusOK, recorder.Code)
	payload := decodeBody(t, recorder)
	require.Equal(t, "ready", payload["status"])
	require.Equal(t, "v1.2.3", payload["gateway_version"])

	dependencies := payload["dependencies"].(map[string]any)
	for _, name := range []string{"database", "policy", "model"} {
		require.Equal(t, "ok", dependencies[name].(map[string]any)["status"], name)
	}
	require.Contains(t, dependencies["policy"].(map[string]any)["detail"], "abc123")
}

func TestReadyReports503PerDependency(t *testing.T) {
	cases := map[string]struct {
		apply    func(*Options)
		degraded string
		message  string
	}{
		"database down": {
			apply:    func(o *Options) { o.DB = stubPinger{err: errors.New("connection refused")} },
			degraded: "database",
			message:  "connection refused",
		},
		"policy not loaded": {
			apply:    func(o *Options) { o.Policy = stubPolicy{loaded: false} },
			degraded: "policy",
			message:  "policy engine not loaded",
		},
		"model down": {
			apply:    func(o *Options) { o.Model = stubModel{err: errors.New("model service health returned 503")} },
			degraded: "model",
			message:  "model service health returned 503",
		},
		"database not configured": {
			apply:    func(o *Options) { o.DB = nil },
			degraded: "database",
			message:  "no database configured",
		},
		"model not configured": {
			apply:    func(o *Options) { o.Model = nil },
			degraded: "model",
			message:  "no model service configured",
		},
	}

	for name, testCase := range cases {
		t.Run(name, func(t *testing.T) {
			server, _, _ := newTestServer(t, testCase.apply)

			recorder := doJSON(t, server, http.MethodGet, "/ready", "")

			require.Equal(t, http.StatusServiceUnavailable, recorder.Code)
			payload := decodeBody(t, recorder)
			require.Equal(t, "degraded", payload["status"])

			dependency := payload["dependencies"].(map[string]any)[testCase.degraded].(map[string]any)
			require.NotEqual(t, "ok", dependency["status"])
			require.Contains(t, dependency["error"], testCase.message)
		})
	}
}
