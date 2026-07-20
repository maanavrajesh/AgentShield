package authz

import (
	"context"
	"fmt"
	"log/slog"

	"github.com/agent-shield/agent-shield/gateway/internal/audit"
	"github.com/agent-shield/agent-shield/gateway/internal/modelclient"
	"github.com/agent-shield/agent-shield/gateway/internal/policy"
	"github.com/agent-shield/agent-shield/gateway/internal/types"
)

type Options struct {
	Policy     policy.Engine
	Scorer     modelclient.Client
	AuditStore audit.Store
	Logger     *slog.Logger
}

type Authorizer struct {
	policy     policy.Engine
	scorer     modelclient.Client
	auditStore audit.Store
	logger     *slog.Logger
}

func New(opts Options) *Authorizer {
	logger := opts.Logger
	if logger == nil {
		logger = slog.Default()
	}
	return &Authorizer{
		policy:     opts.Policy,
		scorer:     opts.Scorer,
		auditStore: opts.AuditStore,
		logger:     logger,
	}
}

func (a *Authorizer) Authorize(ctx context.Context, action types.AgentAction) (types.AuthorizeResponse, error) {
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
	response := buildResponse(policyResult, modelScore)
	if scoreErr != nil {
		response.Decision = types.DecisionDeny
		response.Reasons = dedupe(append(response.Reasons, "model scoring failed; deny by fail-closed gateway policy"))
	}

	event, err := a.auditStore.InsertAuditEvent(ctx, types.AuditEvent{
		Action:   action,
		Model:    modelScore,
		Policy:   policyResult,
		Response: response,
	})
	if err != nil {
		return types.AuthorizeResponse{}, fmt.Errorf("insert audit event: %w", err)
	}
	return event.Response, nil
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
