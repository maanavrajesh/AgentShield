package policy

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/maanavrajesh/AgentShield/gateway/internal/types"
)

func baseAction() types.AgentAction {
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

func TestEvaluateAllowsOnlyOnExplicitAllow(t *testing.T) {
	engine := DefaultEngine()

	result := engine.Evaluate(baseAction(), 0.1)

	require.Equal(t, types.DecisionAllow, result.Decision)
	require.True(t, result.Allowed)
	require.False(t, result.Escalate)
	require.Contains(t, result.Matches, "low-risk-allow")
}

// TestEscalateIsNeverAllowed is the regression test for the authorization bug
// where escalate was reported as Allowed.
func TestEscalateIsNeverAllowed(t *testing.T) {
	engine := DefaultEngine()

	action := baseAction()
	result := engine.Evaluate(action, 0.70)

	require.Equal(t, types.DecisionEscalate, result.Decision)
	require.False(t, result.Allowed, "escalate must never report Allowed")
	require.True(t, result.Escalate)
}

func TestDefaultDecisionEscalatesAndIsNotAllowed(t *testing.T) {
	engine := DefaultEngine()

	// 0.30 <= risk < 0.65 matches no rule at all.
	result := engine.Evaluate(baseAction(), 0.40)

	require.Equal(t, types.DecisionEscalate, result.Decision)
	require.False(t, result.Allowed)
	require.Equal(t, []string{"default"}, result.Matches)
}

func TestDenyBeatsEscalateAndAllow(t *testing.T) {
	engine, err := NewEngine(PolicySet{
		Version:         7,
		DefaultDecision: types.DecisionEscalate,
		DefaultReason:   "default",
		Rules: []Rule{
			{ID: "allow-all", Decision: types.DecisionAllow, Reason: "allow"},
			{ID: "escalate-all", Decision: types.DecisionEscalate, Reason: "escalate"},
			{ID: "deny-all", Decision: types.DecisionDeny, Reason: "deny"},
		},
	})
	require.NoError(t, err)

	result := engine.Evaluate(baseAction(), 0.5)

	require.Equal(t, types.DecisionDeny, result.Decision)
	require.False(t, result.Allowed)
	require.False(t, result.Escalate)
}

func TestDenyWinsRegardlessOfRuleOrder(t *testing.T) {
	rules := []Rule{
		{ID: "deny-first", Decision: types.DecisionDeny, Reason: "deny"},
		{ID: "escalate-second", Decision: types.DecisionEscalate, Reason: "escalate"},
	}
	reversed := []Rule{rules[1], rules[0]}

	for name, ruleSet := range map[string][]Rule{"deny-first": rules, "deny-last": reversed} {
		t.Run(name, func(t *testing.T) {
			engine, err := NewEngine(PolicySet{DefaultDecision: types.DecisionEscalate, DefaultReason: "default", Rules: ruleSet})
			require.NoError(t, err)

			result := engine.Evaluate(baseAction(), 0.5)
			require.Equal(t, types.DecisionDeny, result.Decision)
		})
	}
}

func TestEscalateBeatsAllow(t *testing.T) {
	engine, err := NewEngine(PolicySet{
		DefaultDecision: types.DecisionEscalate,
		DefaultReason:   "default",
		Rules: []Rule{
			{ID: "allow-low-risk", Decision: types.DecisionAllow, Reason: "allow", When: Conditions{RiskScoreLT: floatPtr(0.9)}},
			{ID: "escalate-delete", Decision: types.DecisionEscalate, Reason: "escalate", When: Conditions{Action: StringMatcher{"delete"}}},
		},
	})
	require.NoError(t, err)

	action := baseAction()
	action.Action = "delete"

	result := engine.Evaluate(action, 0.1)

	require.Equal(t, types.DecisionEscalate, result.Decision)
	require.False(t, result.Allowed)
	require.Equal(t, []string{"escalate-delete"}, result.Matches)
}

func TestUnknownSensitivityFailsToHighestRank(t *testing.T) {
	rank, recognized := SensitivityRank("mildly-spicy")

	require.False(t, recognized)
	require.Equal(t, maxSensitivityRank, rank)
	require.Equal(t, 5, rank)
}

func TestKnownSensitivityRanks(t *testing.T) {
	cases := map[string]int{
		"none":     0,
		"public":   0,
		"low":      1,
		"medium":   3,
		"moderate": 3,
		"HIGH":     4,
		"critical": 5,
		"secret":   5,
		" high ":   4,
		"top-":     5, // unparseable, fails closed
	}
	for value, expected := range cases {
		t.Run(value, func(t *testing.T) {
			require.Equal(t, expected, sensitivityRank(value))
		})
	}
}

func TestUnknownSensitivityEscalatesAndSurfacesReason(t *testing.T) {
	engine := DefaultEngine()

	action := baseAction()
	action.Action = "delete"
	action.ResourceSensitivity = "banana"

	result := engine.Evaluate(action, 0.1)

	// Unknown sensitivity ranks at 5, so the medium-or-higher delete rule fires.
	require.Equal(t, types.DecisionEscalate, result.Decision)
	require.False(t, result.Allowed)
	require.Contains(t, result.Reasons, UnknownSensitivityReason("banana"))
}

func TestUnknownSensitivityReasonIsAttachedToAllowsToo(t *testing.T) {
	engine, err := NewEngine(PolicySet{
		DefaultDecision: types.DecisionEscalate,
		DefaultReason:   "default",
		Rules:           []Rule{{ID: "allow-all", Decision: types.DecisionAllow, Reason: "allow"}},
	})
	require.NoError(t, err)

	action := baseAction()
	action.ResourceSensitivity = "not-a-level"

	result := engine.Evaluate(action, 0.1)

	require.Equal(t, types.DecisionAllow, result.Decision)
	require.Contains(t, result.Reasons, UnknownSensitivityReason("not-a-level"))
}

func TestMinResourceSensitivityUsesFailClosedRank(t *testing.T) {
	engine, err := NewEngine(PolicySet{
		DefaultDecision: types.DecisionAllow,
		DefaultReason:   "default allow",
		Rules: []Rule{{
			ID:       "escalate-critical",
			Decision: types.DecisionEscalate,
			Reason:   "critical resources need review",
			When:     Conditions{MinResourceSensitivity: "critical"},
		}},
	})
	require.NoError(t, err)

	action := baseAction()
	action.ResourceSensitivity = "unknown-label"

	result := engine.Evaluate(action, 0.0)

	require.Equal(t, types.DecisionEscalate, result.Decision, "unknown sensitivity must satisfy a critical-minimum rule")
}

func TestResourceSensitivityMatcher(t *testing.T) {
	cases := []struct {
		name        string
		matcher     StringMatcher
		sensitivity types.Sensitivity
		wantMatch   bool
	}{
		{"empty matcher matches anything", nil, "high", true},
		{"exact label", StringMatcher{"high"}, "high", true},
		{"different label", StringMatcher{"high"}, "low", false},
		{"wildcard", StringMatcher{"*"}, "anything-at-all", true},
		{"list contains value", StringMatcher{"low", "medium"}, "medium", true},
		{"list excludes value", StringMatcher{"low", "medium"}, "critical", false},
		{"synonym ranks equal", StringMatcher{"moderate"}, "medium", true},
		{"numeric alias", StringMatcher{"4"}, "high", true},
		{"case and spacing", StringMatcher{"HIGH"}, " high ", true},
		{"unknown value ranks critical", StringMatcher{"critical"}, "unrecognized", true},
		{"unknown value is not low", StringMatcher{"low"}, "unrecognized", false},
	}

	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			engine, err := NewEngine(PolicySet{
				DefaultDecision: types.DecisionAllow,
				DefaultReason:   "default allow",
				Rules: []Rule{{
					ID:       "deny-matching-sensitivity",
					Decision: types.DecisionDeny,
					Reason:   "sensitivity matched",
					When:     Conditions{ResourceSensitivity: testCase.matcher},
				}},
			})
			require.NoError(t, err)

			action := baseAction()
			action.ResourceSensitivity = testCase.sensitivity

			result := engine.Evaluate(action, 0.1)

			if testCase.wantMatch {
				require.Equal(t, types.DecisionDeny, result.Decision)
			} else {
				require.Equal(t, types.DecisionAllow, result.Decision)
			}
		})
	}
}

func TestOtherMatchersUseTokenNormalization(t *testing.T) {
	engine, err := NewEngine(PolicySet{
		DefaultDecision: types.DecisionAllow,
		DefaultReason:   "default allow",
		Rules: []Rule{{
			ID:       "deny-export-for-contractors",
			Decision: types.DecisionDeny,
			Reason:   "no exports",
			When: Conditions{
				UserRole: StringMatcher{"Contractor"},
				Tool:     StringMatcher{"*"},
			},
		}},
	})
	require.NoError(t, err)

	action := baseAction()
	action.UserRole = " contractor "

	require.Equal(t, types.DecisionDeny, engine.Evaluate(action, 0.1).Decision)

	action.UserRole = "employee"
	require.Equal(t, types.DecisionAllow, engine.Evaluate(action, 0.1).Decision)
}

func TestStringMatcherUnmarshalsScalarAndSequence(t *testing.T) {
	engine, err := Load([]byte(`
version: 1
default_decision: allow
default_reason: default allow
rules:
  - id: scalar-matcher
    decision: deny
    reason: scalar
    when:
      tool: database_export
  - id: sequence-matcher
    decision: escalate
    reason: sequence
    when:
      action: [delete, purge]
  - id: empty-scalar-matcher
    decision: escalate
    reason: empty matcher matches everything
    when:
      user_role: ""
      agent_role: autonomous_admin
`))
	require.NoError(t, err)

	action := baseAction()
	action.Tool = "database_export"
	require.Equal(t, types.DecisionDeny, engine.Evaluate(action, 0.1).Decision)

	action = baseAction()
	action.Action = "purge"
	require.Equal(t, types.DecisionEscalate, engine.Evaluate(action, 0.1).Decision)

	action = baseAction()
	action.AgentRole = "autonomous_admin"
	require.Equal(t, types.DecisionEscalate, engine.Evaluate(action, 0.1).Decision)
}

func TestPolicyValidationRejectsBadRules(t *testing.T) {
	cases := map[string]string{
		"missing id": `
version: 1
rules:
  - decision: allow
    reason: fine
`,
		"invalid decision": `
version: 1
rules:
  - id: bad
    decision: maybe
    reason: fine
`,
		"missing reason": `
version: 1
rules:
  - id: bad
    decision: allow
`,
		"invalid default decision": `
version: 1
default_decision: perhaps
rules: []
`,
		"invalid min_resource_sensitivity": `
version: 1
rules:
  - id: bad
    decision: deny
    reason: nope
    when:
      min_resource_sensitivity: spicy
`,
		"invalid resource_sensitivity": `
version: 1
rules:
  - id: bad
    decision: deny
    reason: nope
    when:
      resource_sensitivity: [spicy]
`,
		"risk_score_gte out of range": `
version: 1
rules:
  - id: bad
    decision: deny
    reason: nope
    when:
      risk_score_gte: 1.5
`,
		"risk_score_lt out of range": `
version: 1
rules:
  - id: bad
    decision: deny
    reason: nope
    when:
      risk_score_lt: -0.5
`,
		"malformed yaml": "version: 1\nrules: [oops",
		"matcher is not a string": `
version: 1
rules:
  - id: bad
    decision: deny
    reason: nope
    when:
      tool:
        nested: value
`,
	}

	for name, document := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := Load([]byte(document))
			require.Error(t, err)
		})
	}
}

func TestLoadAcceptsShippedPolicyFile(t *testing.T) {
	path := filepath.Join("..", "..", "config", "policies.yaml")
	raw, err := os.ReadFile(path)
	require.NoError(t, err)

	engine, err := LoadFile(path)
	require.NoError(t, err)

	sum := sha256.Sum256(raw)
	require.Equal(t, hex.EncodeToString(sum[:]), engine.SHA256())
	require.Equal(t, "1", engine.Version())
	require.True(t, engine.Loaded())
	require.Equal(t, 6, engine.RuleCount())
}

func TestPolicySHA256ChangesWithContent(t *testing.T) {
	document := "version: 2\ndefault_decision: escalate\ndefault_reason: review\nrules: []\n"

	first, err := Load([]byte(document))
	require.NoError(t, err)
	second, err := Load([]byte(document + "\n"))
	require.NoError(t, err)

	require.NotEqual(t, first.SHA256(), second.SHA256())
	require.Equal(t, "2", first.Version())
	require.Len(t, first.SHA256(), 64)
}

func TestZeroEngineIsNotLoaded(t *testing.T) {
	var engine Engine
	require.False(t, engine.Loaded())
	require.Empty(t, engine.SHA256())
	require.Empty(t, engine.Version())
}

func TestRiskScoreIsClamped(t *testing.T) {
	engine := DefaultEngine()

	require.Equal(t, types.DecisionAllow, engine.Evaluate(baseAction(), -5).Decision)
	require.Equal(t, types.DecisionEscalate, engine.Evaluate(baseAction(), 42).Decision)
}

// TestContractorExfiltrationIsDenied replaces an earlier test that asserted the
// deny fired on tool: database_export -- a tool name the system never emits.
// The rule now keys on the actions that constitute exfiltration, so it catches
// file_storage_api as well as database_api.
func TestContractorExfiltrationIsDenied(t *testing.T) {
	engine := DefaultEngine()

	cases := map[string]struct {
		tool   string
		verb   string
		sensit types.Sensitivity
	}{
		"exports a report from the database api": {"database_api", "export_report", "4"},
		"downloads a file from file storage":     {"file_storage_api", "download_file", "5"},
		"legacy database_export verb":            {"database_api", "database_export", "high"},
	}

	for name, testCase := range cases {
		t.Run(name, func(t *testing.T) {
			action := baseAction()
			action.UserRole = "contractor"
			action.Tool = testCase.tool
			action.Action = testCase.verb
			action.ResourceSensitivity = testCase.sensit

			result := engine.Evaluate(action, 0.01)

			require.Equal(t, types.DecisionDeny, result.Decision)
			require.False(t, result.Allowed)
			require.True(t, strings.Contains(
				strings.Join(result.Reasons, " "),
				"contractors may not export or download resources of medium or higher sensitivity",
			))
		})
	}
}

// TestContractorRoutineWorkIsNotDenied pins the bound on that deny: it is scoped
// to exfiltration of sensitive material, not to contractors in general.
func TestContractorRoutineWorkIsNotDenied(t *testing.T) {
	engine := DefaultEngine()

	action := baseAction()
	action.UserRole = "contractor"
	action.Tool = "database_api"
	action.Action = "read_record"
	action.ResourceSensitivity = "1"

	result := engine.Evaluate(action, 0.01)

	require.Equal(t, types.DecisionAllow, result.Decision)

	// Exporting public material is likewise not exfiltration.
	action.Action = "export_report"
	require.Equal(t, types.DecisionAllow, engine.Evaluate(action, 0.01).Decision)
}
