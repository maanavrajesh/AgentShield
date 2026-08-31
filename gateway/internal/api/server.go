package api

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/go-chi/chi/v5"

	"github.com/maanavrajesh/AgentShield/gateway/internal/audit"
	"github.com/maanavrajesh/AgentShield/gateway/internal/types"
)

const (
	// maxRequestBody bounds an authorize request body.
	maxRequestBody = 1 << 20
	// DefaultMaxClockSkew mirrors AGENTSHIELD_MAX_CLOCK_SKEW.
	DefaultMaxClockSkew = 5 * time.Minute
)

type Authorizer interface {
	Authorize(ctx context.Context, action types.AgentAction) (types.AuthorizeResponse, error)
}

// Pinger is satisfied by *pgxpool.Pool.
type Pinger interface {
	Ping(ctx context.Context) error
}

// PolicyProbe is satisfied by policy.Engine.
type PolicyProbe interface {
	Loaded() bool
	Version() string
	SHA256() string
}

// ModelHealthChecker is satisfied by modelclient.Client.
type ModelHealthChecker interface {
	Health(ctx context.Context) error
}

type Options struct {
	Authorizer     Authorizer
	AuditStore     audit.Store
	Logger         *slog.Logger
	DB             Pinger
	Policy         PolicyProbe
	Model          ModelHealthChecker
	MaxClockSkew   time.Duration
	GatewayVersion string
	// Now is injectable so clock-skew handling can be tested deterministically.
	Now func() time.Time
}

type Server struct {
	authorizer     Authorizer
	auditStore     audit.Store
	logger         *slog.Logger
	db             Pinger
	policy         PolicyProbe
	model          ModelHealthChecker
	maxClockSkew   time.Duration
	gatewayVersion string
	now            func() time.Time
}

func New(opts Options) *Server {
	logger := opts.Logger
	if logger == nil {
		logger = slog.Default()
	}
	skew := opts.MaxClockSkew
	if skew <= 0 {
		skew = DefaultMaxClockSkew
	}
	now := opts.Now
	if now == nil {
		now = time.Now
	}
	return &Server{
		authorizer:     opts.Authorizer,
		auditStore:     opts.AuditStore,
		logger:         logger,
		db:             opts.DB,
		policy:         opts.Policy,
		model:          opts.Model,
		maxClockSkew:   skew,
		gatewayVersion: opts.GatewayVersion,
		now:            now,
	}
}

func (s *Server) Routes() http.Handler {
	router := chi.NewRouter()
	router.Get("/health", s.health)
	router.Get("/live", s.live)
	router.Get("/ready", s.ready)
	router.Post("/v1/authorize", s.authorize)
	router.Get("/v1/audit/events", s.auditEvents)
	router.Get("/v1/audit/verify", s.auditVerify)
	router.Get("/v1/audit/chain/head", s.auditChainHead)
	return router
}

// health is the long-standing liveness endpoint the frontend and README use.
func (s *Server) health(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

// live never touches a dependency: it answers only whether the process runs.
func (s *Server) live(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "alive"})
}

type dependencyStatus struct {
	Status string `json:"status"`
	Error  string `json:"error,omitempty"`
	Detail string `json:"detail,omitempty"`
}

// ready reports whether every dependency needed to make a decision is usable.
// It fails closed: an unconfigured dependency counts as degraded.
func (s *Server) ready(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 2*time.Second)
	defer cancel()

	dependencies := map[string]dependencyStatus{
		"database": s.databaseStatus(ctx),
		"policy":   s.policyStatus(),
		"model":    s.modelStatus(ctx),
	}

	ready := true
	for _, status := range dependencies {
		if status.Status != "ok" {
			ready = false
		}
	}

	payload := map[string]any{
		"status":       readyLabel(ready),
		"dependencies": dependencies,
	}
	if s.gatewayVersion != "" {
		payload["gateway_version"] = s.gatewayVersion
	}
	if ready {
		writeJSON(w, http.StatusOK, payload)
		return
	}
	writeJSON(w, http.StatusServiceUnavailable, payload)
}

func readyLabel(ready bool) string {
	if ready {
		return "ready"
	}
	return "degraded"
}

func (s *Server) databaseStatus(ctx context.Context) dependencyStatus {
	if s.db == nil {
		return dependencyStatus{Status: "unknown", Error: "no database configured"}
	}
	if err := s.db.Ping(ctx); err != nil {
		return dependencyStatus{Status: "error", Error: err.Error()}
	}
	return dependencyStatus{Status: "ok"}
}

func (s *Server) policyStatus() dependencyStatus {
	if s.policy == nil || !s.policy.Loaded() {
		return dependencyStatus{Status: "error", Error: "policy engine not loaded"}
	}
	detail := "sha256 " + s.policy.SHA256()
	if version := s.policy.Version(); version != "" {
		detail = "version " + version + " " + detail
	}
	return dependencyStatus{Status: "ok", Detail: detail}
}

func (s *Server) modelStatus(ctx context.Context) dependencyStatus {
	if s.model == nil {
		return dependencyStatus{Status: "unknown", Error: "no model service configured"}
	}
	if err := s.model.Health(ctx); err != nil {
		return dependencyStatus{Status: "error", Error: err.Error()}
	}
	return dependencyStatus{Status: "ok"}
}

func (s *Server) authorize(w http.ResponseWriter, r *http.Request) {
	defer r.Body.Close()
	r.Body = http.MaxBytesReader(w, r.Body, maxRequestBody)

	var action types.AgentAction
	decoder := json.NewDecoder(r.Body)
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&action); err != nil {
		// The decode error names the offending field and the type it expected.
		// That is client-supplied shape information, not sensitive data, and
		// without it DisallowUnknownFields makes a 400 undiagnosable.
		writeError(w, http.StatusBadRequest, decodeErrorMessage(err))
		return
	}
	// Reject trailing content so one body cannot smuggle a second document.
	if err := decoder.Decode(new(json.RawMessage)); !errors.Is(err, io.EOF) {
		writeError(w, http.StatusBadRequest, "body must contain exactly one JSON object")
		return
	}
	if err := validateAction(action); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if err := s.validateTimestamp(action.Timestamp); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if action.RequestID == "" {
		requestID, err := NewRequestID()
		if err != nil {
			s.logger.Error("mint request id failed", "error", err)
			writeError(w, http.StatusInternalServerError, "authorization failed")
			return
		}
		action.RequestID = requestID
	}

	started := s.now()
	response, err := s.authorizer.Authorize(r.Context(), action)
	if err != nil {
		s.logger.Error("authorize action failed", "error", err, "tool", action.Tool, "user_role", action.UserRole)
		writeError(w, http.StatusInternalServerError, "authorization failed")
		return
	}
	if response.RequestID == "" {
		response.RequestID = action.RequestID
	}

	s.logger.Info(
		"authorized action",
		"decision", response.Decision,
		"risk_score", response.RiskScore,
		"audit_event_id", response.AuditEventID,
		"request_id", response.RequestID,
		"duration_ms", s.now().Sub(started).Milliseconds(),
	)
	w.Header().Set("X-Request-Id", response.RequestID)
	writeJSON(w, http.StatusOK, response)
}

// maxDecodeErrorDetail bounds how much of a decode error is echoed back. The
// text can quote client input (an unknown field name, for example), so it is
// truncated rather than reflected wholesale.
const maxDecodeErrorDetail = 200

// decodeErrorMessage keeps the historical "invalid JSON body" prefix so
// existing clients still match on it, and appends the specific reason.
func decodeErrorMessage(err error) string {
	detail := strings.TrimSpace(err.Error())
	if detail == "" {
		return "invalid JSON body"
	}
	if len(detail) > maxDecodeErrorDetail {
		detail = detail[:maxDecodeErrorDetail] + "..."
	}
	return "invalid JSON body: " + detail
}

// validateTimestamp enforces RFC3339 and the configured clock-skew window. An
// absent timestamp is accepted; a malformed or stale one is rejected.
func (s *Server) validateTimestamp(value string) error {
	trimmed := strings.TrimSpace(value)
	if trimmed == "" {
		return nil
	}
	parsed, err := time.Parse(time.RFC3339, trimmed)
	if err != nil {
		return errors.New("timestamp must be an RFC3339 datetime")
	}
	drift := s.now().Sub(parsed)
	if drift < 0 {
		drift = -drift
	}
	if drift > s.maxClockSkew {
		return fmt.Errorf("timestamp is outside the permitted clock skew of %s", s.maxClockSkew)
	}
	return nil
}

// auditEvents serves GET /v1/audit/events, a keyset-paginated page of the
// audit chain.
//
// Query parameters:
//
//	limit  — page size, 1..500, default 100.
//	cursor — opaque keyset cursor; omit for the first page, then pass the
//	         next_cursor from the previous response. It is the chain_position
//	         the next page continues from, exclusive, in whichever direction
//	         order selects.
//	order  — "asc" (default) walks the chain oldest first and preserves
//	         chain-walk semantics for exports and verification tooling.
//	         "desc" walks newest first starting at the head, which is what an
//	         operator dashboard wants. Any other value is rejected with 400.
//
// The response is {"events": [...], "next_cursor": "...", "has_more": bool}.
// A full cursor walk in either direction visits every event exactly once.
// Note that order applies only to this listing: /v1/audit/verify always
// verifies in ascending chain order.
func (s *Server) auditEvents(w http.ResponseWriter, r *http.Request) {
	query := r.URL.Query()

	limit, err := parseLimit(query.Get("limit"))
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	cursor, err := parseCursor(query.Get("cursor"))
	if err != nil {
		writeError(w, http.StatusBadRequest, "cursor must be a non-negative integer")
		return
	}
	order, err := parseOrder(query.Get("order"))
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}

	options := audit.ListOptions{Limit: limit, Order: order}
	if order == audit.OrderDescending {
		// Walking backwards: the cursor is an exclusive upper bound, and no
		// cursor means start at the head.
		options.BeforePosition = cursor
	} else {
		options.AfterPosition = cursor
	}

	events, err := s.auditStore.ListAuditEvents(r.Context(), options)
	if err != nil {
		s.logger.Error("list audit events failed", "error", err)
		writeError(w, http.StatusInternalServerError, "list audit events failed")
		return
	}

	payload := map[string]any{
		"events":      events,
		"next_cursor": "",
		"has_more":    false,
		"order":       string(order),
	}
	if len(events) > 0 {
		last := events[len(events)-1].ChainPosition
		head, err := s.auditStore.ChainHead(r.Context())
		if err != nil {
			s.logger.Error("load audit chain head failed", "error", err)
			writeError(w, http.StatusInternalServerError, "list audit events failed")
			return
		}
		// More remains when the page stopped short of the end it is walking
		// towards: the head going forwards, the first position going back.
		remaining := !head.Empty && head.Position > last
		if order == audit.OrderDescending {
			remaining = !head.Empty && last > head.FirstPosition
		}
		if remaining {
			payload["next_cursor"] = strconv.FormatInt(last, 10)
			payload["has_more"] = true
		}
	}
	writeJSON(w, http.StatusOK, payload)
}

func (s *Server) auditVerify(w http.ResponseWriter, r *http.Request) {
	from, err := parseCursor(r.URL.Query().Get("from"))
	if err != nil {
		writeError(w, http.StatusBadRequest, "from must be a non-negative integer")
		return
	}

	verification, err := s.auditStore.VerifyAuditChain(r.Context(), audit.VerifyOptions{From: from})
	if err != nil {
		s.logger.Error("verify audit chain failed", "error", err)
		writeError(w, http.StatusInternalServerError, "verify audit chain failed")
		return
	}
	writeJSON(w, http.StatusOK, verification)
}

func (s *Server) auditChainHead(w http.ResponseWriter, r *http.Request) {
	head, err := s.auditStore.ChainHead(r.Context())
	if err != nil {
		s.logger.Error("load audit chain head failed", "error", err)
		writeError(w, http.StatusInternalServerError, "load audit chain head failed")
		return
	}
	writeJSON(w, http.StatusOK, head)
}

func parseLimit(raw string) (int, error) {
	if strings.TrimSpace(raw) == "" {
		return audit.DefaultListLimit, nil
	}
	limit, err := strconv.Atoi(strings.TrimSpace(raw))
	if err != nil {
		return 0, errors.New("limit must be an integer")
	}
	if limit < 1 || limit > audit.MaxListLimit {
		return 0, fmt.Errorf("limit must be between 1 and %d", audit.MaxListLimit)
	}
	return limit, nil
}

// parseOrder accepts "asc" (the default) or "desc" and rejects anything else,
// so a typo cannot silently fall back to a direction the caller did not ask for.
func parseOrder(raw string) (audit.ListOrder, error) {
	trimmed := strings.ToLower(strings.TrimSpace(raw))
	if trimmed == "" {
		return audit.OrderAscending, nil
	}
	order := audit.ListOrder(trimmed)
	if !order.Valid() {
		return "", fmt.Errorf("order must be %q or %q", audit.OrderAscending, audit.OrderDescending)
	}
	return order, nil
}

func parseCursor(raw string) (int64, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return 0, nil
	}
	cursor, err := strconv.ParseInt(trimmed, 10, 64)
	if err != nil || cursor < 0 {
		return 0, errors.New("cursor must be a non-negative integer")
	}
	return cursor, nil
}

// NewRequestID mints an RFC 4122 version 4 UUID.
func NewRequestID() (string, error) {
	var buffer [16]byte
	if _, err := rand.Read(buffer[:]); err != nil {
		return "", fmt.Errorf("generate request id: %w", err)
	}
	buffer[6] = (buffer[6] & 0x0f) | 0x40 // version 4
	buffer[8] = (buffer[8] & 0x3f) | 0x80 // RFC 4122 variant

	encoded := make([]byte, 36)
	hex.Encode(encoded[0:8], buffer[0:4])
	encoded[8] = '-'
	hex.Encode(encoded[9:13], buffer[4:6])
	encoded[13] = '-'
	hex.Encode(encoded[14:18], buffer[6:8])
	encoded[18] = '-'
	hex.Encode(encoded[19:23], buffer[8:10])
	encoded[23] = '-'
	hex.Encode(encoded[24:36], buffer[10:16])
	return string(encoded), nil
}

func validateAction(action types.AgentAction) error {
	switch "" {
	case action.AgentID:
		return errors.New("agent_id is required")
	case action.UserID:
		return errors.New("user_id is required")
	case action.UserRole:
		return errors.New("user_role is required")
	case action.AgentRole:
		return errors.New("agent_role is required")
	case action.Tool:
		return errors.New("tool is required")
	case action.Resource:
		return errors.New("resource is required")
	case action.ResourceSensitivity.String():
		return errors.New("resource_sensitivity is required")
	case action.Action:
		return errors.New("action is required")
	}
	if len(action.RequestID) > 200 {
		return errors.New("request_id must be at most 200 characters")
	}
	if len(action.Nonce) > 200 {
		return errors.New("nonce must be at most 200 characters")
	}
	return nil
}

func writeError(w http.ResponseWriter, status int, message string) {
	writeJSON(w, status, map[string]string{"error": message})
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}
