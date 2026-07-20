package api

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"net/http"
	"time"

	"github.com/go-chi/chi/v5"

	"github.com/agent-shield/agent-shield/gateway/internal/audit"
	"github.com/agent-shield/agent-shield/gateway/internal/types"
)

type Authorizer interface {
	Authorize(ctx context.Context, action types.AgentAction) (types.AuthorizeResponse, error)
}

type Server struct {
	authorizer Authorizer
	auditStore audit.Store
	logger     *slog.Logger
}

func New(authorizer Authorizer, auditStore audit.Store, logger *slog.Logger) *Server {
	if logger == nil {
		logger = slog.Default()
	}
	return &Server{
		authorizer: authorizer,
		auditStore: auditStore,
		logger:     logger,
	}
}

func (s *Server) Routes() http.Handler {
	router := chi.NewRouter()
	router.Get("/health", s.health)
	router.Post("/v1/authorize", s.authorize)
	router.Get("/v1/audit/events", s.auditEvents)
	router.Get("/v1/audit/verify", s.auditVerify)
	return router
}

func (s *Server) health(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (s *Server) authorize(w http.ResponseWriter, r *http.Request) {
	defer r.Body.Close()
	r.Body = http.MaxBytesReader(w, r.Body, 1<<20)

	var action types.AgentAction
	decoder := json.NewDecoder(r.Body)
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&action); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON body")
		return
	}
	if err := validateAction(action); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}

	started := time.Now()
	response, err := s.authorizer.Authorize(r.Context(), action)
	if err != nil {
		s.logger.Error("authorize action failed", "error", err, "tool", action.Tool, "user_role", action.UserRole)
		writeError(w, http.StatusInternalServerError, "authorization failed")
		return
	}

	s.logger.Info(
		"authorized action",
		"decision", response.Decision,
		"risk_score", response.RiskScore,
		"audit_event_id", response.AuditEventID,
		"duration_ms", time.Since(started).Milliseconds(),
	)
	writeJSON(w, http.StatusOK, response)
}

func (s *Server) auditEvents(w http.ResponseWriter, r *http.Request) {
	events, err := s.auditStore.ListAuditEvents(r.Context())
	if err != nil {
		s.logger.Error("list audit events failed", "error", err)
		writeError(w, http.StatusInternalServerError, "list audit events failed")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"events": events})
}

func (s *Server) auditVerify(w http.ResponseWriter, r *http.Request) {
	verification, err := s.auditStore.VerifyAuditChain(r.Context())
	if err != nil {
		s.logger.Error("verify audit chain failed", "error", err)
		writeError(w, http.StatusInternalServerError, "verify audit chain failed")
		return
	}
	writeJSON(w, http.StatusOK, verification)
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
	case action.ResourceSensitivity:
		return errors.New("resource_sensitivity is required")
	case action.Action:
		return errors.New("action is required")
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
