package authz

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"time"

	"github.com/maanavrajesh/AgentShield/gateway/internal/audit"
	"github.com/maanavrajesh/AgentShield/gateway/internal/modelclient"
	"github.com/maanavrajesh/AgentShield/gateway/internal/policy"
	"github.com/maanavrajesh/AgentShield/gateway/internal/types"
)

const (
	// modelUnavailableMatchID is the synthetic policy id recorded when the
	// gateway denies because scoring failed, so the persisted policy trail
	// explains the deny.
	modelUnavailableMatchID = "gateway-model-unavailable-deny"
	modelUnavailableReason  = "model scoring failed; deny by fail-closed gateway policy"

	// oovEscalateMatchID is the synthetic policy id recorded when a model
	// scored a request built largely from vocabulary it has never seen.
	oovEscalateMatchID = "gateway-out-of-vocabulary-escalate"

	// DefaultMaxOOVRatio mirrors the AGENTSHIELD_MAX_OOV_RATIO default.
	DefaultMaxOOVRatio = 0.5
)

type Options struct {
	Policy     policy.Engine
	Scorer     modelclient.Client
	AuditStore audit.Store
	Logger     *slog.Logger
	// MaxOOVRatio is the highest out-of-vocabulary ratio the gateway will
	// still trust for an allow. Zero uses DefaultMaxOOVRatio.
	MaxOOVRatio float64
	// GatewayVersion is recorded on every audit event for provenance.
	GatewayVersion string
}

type Authorizer struct {
	policy         policy.Engine
	scorer         modelclient.Client
	auditStore     audit.Store
	logger         *slog.Logger
	maxOOVRatio    float64
	gatewayVersion string
}

func New(opts Options) *Authorizer {
	logger := opts.Logger
	if logger == nil {
		logger = slog.Default()
	}
	maxOOV := opts.MaxOOVRatio
	if maxOOV <= 0 || maxOOV > 1 {
		maxOOV = DefaultMaxOOVRatio
	}
	return &Authorizer{
		policy:         opts.Policy,
		scorer:         opts.Scorer,
		auditStore:     opts.AuditStore,
		logger:         logger,
		maxOOVRatio:    maxOOV,
		gatewayVersion: opts.GatewayVersion,
	}
}

// MaxOOVRatio is the effective out-of-vocabulary ceiling in force.
func (a *Authorizer) MaxOOVRatio() float64 {
	return a.maxOOVRatio
}

func (a *Authorizer) Authorize(ctx context.Context, action types.AgentAction) (types.AuthorizeResponse, error) {
	started := time.Now()

	// Replay fast path: an already-decided request_id returns its original
	// decision and never writes a second audit event.
	if action.RequestID != "" {
		previous, found, err := a.auditStore.LookupAuthorizationRequest(ctx, action.RequestID)
		if err != nil {
			return types.AuthorizeResponse{}, fmt.Errorf("lookup authorization request: %w", err)
		}
		if found {
			a.logger.Info("replayed authorization request", "request_id", action.RequestID, "decision", previous.Decision)
			return previous, nil
		}
	}

	modelScore, scoreErr := a.scorer.Score(ctx, action)
	if scoreErr != nil {
		a.logger.Warn("model scoring failed; denying action", "error", scoreErr)
		modelScore = types.ModelScore{
			RiskScore:      1.0,
			PredictedLabel: "model_unavailable",
			Reasons:        []string{fmt.Sprintf("model scoring unavailable: %v", scoreErr)},
		}
	}

	policyResult := a.policy.Evaluate(action, modelScore.RiskScore)

	// The persisted policy trail must agree with the decision actually
	// returned, so every override rewrites the PolicyResult too.
	switch {
	case scoreErr != nil:
		policyResult = withOverride(policyResult, types.DecisionDeny, modelUnavailableMatchID, modelUnavailableReason)
	case policyResult.Decision == types.DecisionAllow && modelScore.OOVRatio > a.maxOOVRatio:
		policyResult = withOverride(
			policyResult,
			types.DecisionEscalate,
			oovEscalateMatchID,
			oovReason(modelScore.OOVRatio, a.maxOOVRatio),
		)
	}

	response := buildResponse(policyResult, modelScore)

	event := types.AuditEvent{
		Action:            action,
		Model:             modelScore,
		Policy:            policyResult,
		Response:          response,
		PolicyVersion:     a.policy.Version(),
		PolicySHA256:      a.policy.SHA256(),
		GatewayVersion:    a.gatewayVersion,
		DecisionLatencyMS: time.Since(started).Milliseconds(),
	}

	stored, err := a.auditStore.InsertAuditEvent(ctx, event)
	if err != nil {
		if errors.Is(err, audit.ErrDuplicateRequest) {
			// Lost a race with a concurrent identical request_id: return the
			// decision that won instead of writing a second event.
			previous, found, lookupErr := a.auditStore.LookupAuthorizationRequest(ctx, action.RequestID)
			if lookupErr != nil {
				return types.AuthorizeResponse{}, fmt.Errorf("lookup duplicate authorization request: %w", lookupErr)
			}
			if found {
				return previous, nil
			}
		}
		return types.AuthorizeResponse{}, fmt.Errorf("insert audit event: %w", err)
	}
	return stored.Response, nil
}

// withOverride rewrites a policy result so its decision, flags, reason trail
// and match list all describe the same outcome. Deny is never softened.
func withOverride(result types.PolicyResult, decision string, matchID string, reason string) types.PolicyResult {
	if result.Decision == types.DecisionDeny && decision != types.DecisionDeny {
		return result
	}
	overridden := types.PolicyResult{
		Decision: decision,
		Allowed:  decision == types.DecisionAllow,
		Escalate: decision == types.DecisionEscalate,
		Matches:  dedupe(append(append([]string{}, result.Matches...), matchID)),
		Reasons:  dedupe(append(append([]string{}, result.Reasons...), reason)),
	}
	return overridden
}

func oovReason(ratio float64, max float64) string {
	return fmt.Sprintf(
		"model out-of-vocabulary ratio %.3f exceeds maximum %.3f; the score is not trustworthy enough to allow, routing to human review",
		ratio,
		max,
	)
}

func buildResponse(policyResult types.PolicyResult, modelScore types.ModelScore) types.AuthorizeResponse {
	reasons := append([]string{}, modelScore.Reasons...)
	reasons = append(reasons, policyResult.Reasons...)
	return types.AuthorizeResponse{
		Decision:      policyResult.Decision,
		RiskScore:     modelScore.RiskScore,
		Reasons:       dedupe(reasons),
		PolicyMatches: append([]string{}, policyResult.Matches...),
	}
}

func dedupe(values []string) []string {
	seen := make(map[string]struct{}, len(values))
	out := make([]string, 0, len(values))
	for _, value := range values {
		if value == "" {
			continue
		}
		if _, ok := seen[value]; ok {
			continue
		}
		seen[value] = struct{}{}
		out = append(out, value)
	}
	return out
}
