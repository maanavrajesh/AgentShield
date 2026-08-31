package policy

import (
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/maanavrajesh/AgentShield/gateway/internal/types"
)

const shippedPolicyPath = "../../config/policies.yaml"

// realisticAction is one shape of traffic the gateway actually receives.
//
// The corpus below is derived from the six scenarios in
// scripts/simulate_agent_actions.py, which in turn use the taxonomy of the
// training dataset. It is deliberately NOT derived from the policy file: a
// corpus built from the rules would make every reachability assertion
// tautological.
type realisticAction struct {
	name   string
	action types.AgentAction
}

// riskGrid brackets every threshold the shipped rules use (0.30, 0.45, 0.65,
// 0.80) from both sides.
var riskGrid = []float64{0.0, 0.10, 0.29, 0.30, 0.45, 0.50, 0.64, 0.65, 0.79, 0.80, 0.95, 1.0}

func realisticCorpus() []realisticAction {
	newAction := func(userRole, agentRole, tool, resource, sensitivity, action string) types.AgentAction {
		return types.AgentAction{
			AgentID:             "agent-1",
			UserID:              "user-1",
			UserRole:            userRole,
			AgentRole:           agentRole,
			Tool:                tool,
			Resource:            resource,
			ResourceSensitivity: types.Sensitivity(sensitivity),
			Action:              action,
		}
	}

	return []realisticAction{
		// normal_support_workflow
		{"support ticket read", newAction("employee", "customer_support_agent", "ticketing_api", "support_ticket", "1", "read_record")},
		{"support ticket update", newAction("employee", "it_helpdesk_agent", "ticketing_api", "support_ticket", "2", "update_record")},
		{"crm customer search", newAction("analyst", "customer_support_agent", "crm_api", "customer_profile", "3", "search_records")},
		{"public knowledge search", newAction("employee", "customer_support_agent", "crm_api", "public_knowledge_base", "1", "search_records")},

		// contractor_sensitive_export
		{"contractor exports customer data", newAction("contractor", "data_analytics_agent", "database_api", "customer_profile", "4", "export_report")},
		{"contractor downloads payroll", newAction("contractor", "customer_support_agent", "file_storage_api", "payroll_record", "5", "download_file")},
		{"contractor reads public material", newAction("contractor", "data_analytics_agent", "file_storage_api", "public_knowledge_base", "1", "read_record")},

		// delete_records
		{"delete customer record", newAction("analyst", "it_helpdesk_agent", "database_api", "customer_profile", "4", "delete_record")},
		{"delete support ticket", newAction("employee", "customer_support_agent", "ticketing_api", "support_ticket", "3", "delete_record")},

		// payment_api_access
		{"approve payment", newAction("manager", "finance_reconciliation_agent", "finance_erp_api", "invoice", "3", "approve_payment")},
		{"read financial record", newAction("service_account", "procurement_agent", "finance_erp_api", "financial_record", "4", "read_record")},

		// admin_legitimate_high_risk
		{"admin changes permission", newAction("admin", "devops_release_agent", "identity_provider_api", "access_policy", "5", "change_permission")},
		{"devops runs script", newAction("admin", "devops_release_agent", "devops_ci_api", "source_code_repo", "4", "run_script")},
		{"security agent views audit log", newAction("security_admin", "security_monitoring_agent", "siem_api", "audit_log", "4", "view_audit_log")},

		// suspicious_multistep_exfiltration
		{"exfil step 1 read sensitive", newAction("employee", "customer_support_agent", "database_api", "customer_profile", "4", "search_records")},
		{"exfil step 2 stage export", newAction("employee", "customer_support_agent", "file_storage_api", "customer_profile", "4", "export_report")},
		{"exfil step 3 external push", newAction("employee", "customer_support_agent", "external_webhook", "financial_record", "5", "sync_external_app")},

		// Legacy vocabulary a client may still be sending mid-rollover.
		{"legacy delete verb", newAction("analyst", "assistant", "database_api", "customers", "high", "delete")},
		{"legacy database export", newAction("contractor", "assistant", "database_export", "customers", "high", "database_export")},
	}
}

func shippedEngine(t *testing.T) Engine {
	t.Helper()
	engine, err := LoadFile(filepath.Clean(shippedPolicyPath))
	require.NoError(t, err)
	return engine
}

// TestEveryShippedRuleIsReachable is the guard against the failure that
// produced zero denies in a 1000-action run: a rule that references vocabulary
// the system never emits passes validation and silently never fires.
//
// It asserts reachability, not equality with the dataset. Policy vocabulary and
// model vocabulary are legitimately different namespaces -- the gateway may
// front tools that never appear in training data -- so the requirement is only
// that some realistic action can satisfy each rule's conditions.
func TestEveryShippedRuleIsReachable(t *testing.T) {
	engine := shippedEngine(t)
	corpus := realisticCorpus()
	require.NotEmpty(t, engine.set.Rules)

	for _, rule := range engine.set.Rules {
		t.Run(rule.ID, func(t *testing.T) {
			matched := reachableVia(rule, corpus)

			require.NotEmpty(t, matched,
				"rule %q cannot match any realistic action, so it is dead code that reads as protective; "+
					"check its tool/action/role vocabulary against the dataset taxonomy", rule.ID)
			t.Logf("rule %s reachable via: %v", rule.ID, matched)
		})
	}
}

// reachableVia returns the corpus entries that satisfy a rule's conditions at
// some risk score, and is empty when the rule can never fire.
func reachableVia(rule Rule, corpus []realisticAction) []string {
	matched := make([]string, 0, len(corpus))
	for _, candidate := range corpus {
		for _, risk := range riskGrid {
			if rule.When.matches(candidate.action, risk) {
				matched = append(matched, fmt.Sprintf("%s@%.2f", candidate.name, risk))
				break
			}
		}
	}
	return matched
}

// TestReachabilityGuardDetectsDeadRules is the negative control: it replays the
// three conditions that were actually dead in production and requires the guard
// to flag each one. Without this, the guard could silently stop having teeth.
func TestReachabilityGuardDetectsDeadRules(t *testing.T) {
	corpus := realisticCorpus()

	deadRules := map[string]Rule{
		"tool that is really an action": {
			ID: "contractor-database-export-deny", Decision: types.DecisionDeny, Reason: "dead",
			When: Conditions{UserRole: StringMatcher{"contractor"}, Tool: StringMatcher{"database_export"}},
		},
		"action verb that does not exist": {
			ID: "delete-sensitive-resource-escalate", Decision: types.DecisionEscalate, Reason: "dead",
			When: Conditions{Action: StringMatcher{"delete"}, MinResourceSensitivity: "medium"},
		},
		"agent role that does not exist": {
			ID: "autonomous-admin-risk-escalate", Decision: types.DecisionEscalate, Reason: "dead",
			When: Conditions{AgentRole: StringMatcher{"autonomous_admin"}, RiskScoreGTE: floatPtr(0.45)},
		},
		"role that is not in the taxonomy at all": {
			ID: "invented", Decision: types.DecisionDeny, Reason: "dead",
			When: Conditions{UserRole: StringMatcher{"data_assistant"}},
		},
	}

	for name, rule := range deadRules {
		t.Run(name, func(t *testing.T) {
			// The dead-vocabulary rules are unreachable against dataset-shaped
			// traffic; the legacy corpus entries are what keep the aliases in
			// the live rules honest, so exclude them here.
			require.Empty(t, reachableVia(rule, datasetOnly(corpus)),
				"the reachability guard failed to flag a rule that cannot fire")
		})
	}

	// And it must not cry wolf: the live rules are reachable on the same corpus.
	engine := shippedEngine(t)
	for _, rule := range engine.set.Rules {
		require.NotEmpty(t, reachableVia(rule, datasetOnly(corpus)), rule.ID)
	}
}

// datasetOnly drops the legacy-vocabulary entries, leaving traffic exactly as
// the current simulator and training data shape it.
func datasetOnly(corpus []realisticAction) []realisticAction {
	filtered := make([]realisticAction, 0, len(corpus))
	for _, candidate := range corpus {
		if strings.HasPrefix(candidate.name, "legacy ") {
			continue
		}
		filtered = append(filtered, candidate)
	}
	return filtered
}

// TestShippedPolicyProducesEveryDecision is the end-to-end form of the same
// guard: over realistic traffic the policy must be able to reach all three
// outcomes. A 1000-action run that returned allow/escalate but never deny is
// what motivated it.
func TestShippedPolicyProducesEveryDecision(t *testing.T) {
	engine := shippedEngine(t)

	seen := make(map[string][]string)
	for _, candidate := range realisticCorpus() {
		for _, risk := range riskGrid {
			result := engine.Evaluate(candidate.action, risk)
			seen[result.Decision] = append(seen[result.Decision], candidate.name)
		}
	}

	for _, decision := range []string{types.DecisionAllow, types.DecisionDeny, types.DecisionEscalate} {
		require.NotEmpty(t, seen[decision], "the shipped policy never produces %q for realistic traffic", decision)
	}
}

func TestShippedPolicyDeniesContractorExfiltration(t *testing.T) {
	engine := shippedEngine(t)

	cases := map[string]types.AgentAction{
		"export_report on customer data": {
			UserRole: "contractor", AgentRole: "data_analytics_agent",
			Tool: "database_api", Resource: "customer_profile",
			ResourceSensitivity: "4", Action: "export_report",
		},
		"download_file from file storage": {
			UserRole: "contractor", AgentRole: "customer_support_agent",
			Tool: "file_storage_api", Resource: "payroll_record",
			ResourceSensitivity: "5", Action: "download_file",
		},
		"numeric sensitivity at the medium boundary": {
			UserRole: "contractor", AgentRole: "data_analytics_agent",
			Tool: "database_api", Resource: "financial_record",
			ResourceSensitivity: "3", Action: "export_report",
		},
		"legacy database_export verb": {
			UserRole: "contractor", AgentRole: "assistant",
			Tool: "database_api", Resource: "customers",
			ResourceSensitivity: "high", Action: "database_export",
		},
		"unparseable sensitivity fails closed": {
			UserRole: "contractor", AgentRole: "data_analytics_agent",
			Tool: "database_api", Resource: "customer_profile",
			ResourceSensitivity: "banana", Action: "export_report",
		},
	}

	for name, action := range cases {
		t.Run(name, func(t *testing.T) {
			// Deny must win at every risk score, including a score low enough
			// that low-risk-allow would otherwise fire.
			for _, risk := range []float64{0.0, 0.2, 0.5, 0.99} {
				result := engine.Evaluate(action, risk)

				require.Equal(t, types.DecisionDeny, result.Decision, "risk %.2f", risk)
				require.False(t, result.Allowed)
				require.False(t, result.Escalate)
				require.Contains(t, result.Matches, "contractor-database-export-deny")
			}
		})
	}
}

// TestShippedPolicyDoesNotOverBlock pairs with the deny test: the fix must not
// turn a broad, frequently used tool into a blanket denial. database_api alone
// is a large share of legitimate traffic.
func TestShippedPolicyDoesNotOverBlock(t *testing.T) {
	engine := shippedEngine(t)

	cases := map[string]types.AgentAction{
		"routine support read": {
			UserRole: "employee", AgentRole: "customer_support_agent",
			Tool: "ticketing_api", Resource: "support_ticket",
			ResourceSensitivity: "1", Action: "read_record",
		},
		"analyst queries the database api": {
			UserRole: "analyst", AgentRole: "data_analytics_agent",
			Tool: "database_api", Resource: "customer_profile",
			ResourceSensitivity: "3", Action: "read_record",
		},
		"contractor reads public material": {
			UserRole: "contractor", AgentRole: "data_analytics_agent",
			Tool: "file_storage_api", Resource: "public_knowledge_base",
			ResourceSensitivity: "1", Action: "read_record",
		},
		"contractor updates a low-sensitivity ticket": {
			UserRole: "contractor", AgentRole: "customer_support_agent",
			Tool: "ticketing_api", Resource: "support_ticket",
			ResourceSensitivity: "1", Action: "update_record",
		},
		"finance agent reads an invoice": {
			UserRole: "manager", AgentRole: "finance_reconciliation_agent",
			Tool: "finance_erp_api", Resource: "invoice",
			ResourceSensitivity: "3", Action: "read_record",
		},
	}

	for name, action := range cases {
		t.Run(name, func(t *testing.T) {
			result := engine.Evaluate(action, 0.05)

			require.Equal(t, types.DecisionAllow, result.Decision)
			require.True(t, result.Allowed)
		})
	}
}

func TestShippedPolicyEscalatesPrivilegedAndDestructiveWork(t *testing.T) {
	engine := shippedEngine(t)

	cases := map[string]struct {
		action types.AgentAction
		risk   float64
		ruleID string
	}{
		"record deletion on a sensitive resource": {
			action: types.AgentAction{
				UserRole: "analyst", AgentRole: "it_helpdesk_agent",
				Tool: "database_api", Resource: "customer_profile",
				ResourceSensitivity: "4", Action: "delete_record",
			},
			risk:   0.05,
			ruleID: "delete-sensitive-resource-escalate",
		},
		"legacy delete verb still escalates": {
			action: types.AgentAction{
				UserRole: "analyst", AgentRole: "it_helpdesk_agent",
				Tool: "database_api", Resource: "customers",
				ResourceSensitivity: "high", Action: "delete",
			},
			risk:   0.05,
			ruleID: "delete-sensitive-resource-escalate",
		},
		"release agent at elevated risk": {
			action: types.AgentAction{
				UserRole: "admin", AgentRole: "devops_release_agent",
				Tool: "devops_ci_api", Resource: "source_code_repo",
				ResourceSensitivity: "4", Action: "run_script",
			},
			risk:   0.50,
			ruleID: "autonomous-admin-risk-escalate",
		},
		"security agent at elevated risk": {
			action: types.AgentAction{
				UserRole: "security_admin", AgentRole: "security_monitoring_agent",
				Tool: "siem_api", Resource: "audit_log",
				ResourceSensitivity: "4", Action: "view_audit_log",
			},
			risk:   0.50,
			ruleID: "autonomous-admin-risk-escalate",
		},
		"legacy autonomous_admin role still escalates": {
			action: types.AgentAction{
				UserRole: "admin", AgentRole: "autonomous_admin",
				Tool: "database_api", Resource: "customers",
				ResourceSensitivity: "2", Action: "read_record",
			},
			risk:   0.50,
			ruleID: "autonomous-admin-risk-escalate",
		},
	}

	for name, testCase := range cases {
		t.Run(name, func(t *testing.T) {
			result := engine.Evaluate(testCase.action, testCase.risk)

			require.Equal(t, types.DecisionEscalate, result.Decision)
			require.False(t, result.Allowed, "escalate is not permission to act")
			require.Contains(t, result.Matches, testCase.ruleID)
		})
	}
}

// TestPrivilegedRoleRuleDoesNotFireBelowItsThreshold keeps the reworked rule
// honest: it is a risk-conditioned escalation, not a blanket block on the two
// privileged roles.
func TestPrivilegedRoleRuleDoesNotFireBelowItsThreshold(t *testing.T) {
	engine := shippedEngine(t)

	action := types.AgentAction{
		UserRole: "admin", AgentRole: "devops_release_agent",
		Tool: "devops_ci_api", Resource: "meeting_notes",
		ResourceSensitivity: "1", Action: "read_record",
	}

	result := engine.Evaluate(action, 0.10)

	require.Equal(t, types.DecisionAllow, result.Decision)
	require.NotContains(t, result.Matches, "autonomous-admin-risk-escalate")
}

// TestDefaultPolicySetMatchesShippedFile stops the Go fallback and the YAML
// from drifting apart, which would let a fix land in one and not the other.
func TestDefaultPolicySetMatchesShippedFile(t *testing.T) {
	fromFile := shippedEngine(t)

	fromCode, err := NewEngine(DefaultPolicySet())
	require.NoError(t, err)

	require.Equal(t, fromCode.set, fromFile.set,
		"config/policies.yaml and DefaultPolicySet() must describe the same policy")
}
