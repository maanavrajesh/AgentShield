package policy

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"strconv"
	"strings"

	"gopkg.in/yaml.v3"

	"github.com/maanavrajesh/AgentShield/gateway/internal/types"
)

const (
	defaultDecision = types.DecisionEscalate
	defaultReason   = "no allow, deny, or escalation policy matched; route to human review"

	// maxSensitivityRank is the rank assigned to any sensitivity label the
	// gateway cannot parse. Unknown sensitivity is treated as the most
	// sensitive tier so an unrecognized label can never widen access.
	maxSensitivityRank = 5
)

type StringMatcher []string

func (m *StringMatcher) UnmarshalYAML(value *yaml.Node) error {
	switch value.Kind {
	case yaml.ScalarNode:
		text := strings.TrimSpace(value.Value)
		if text == "" {
			*m = nil
			return nil
		}
		*m = []string{text}
		return nil
	case yaml.SequenceNode:
		values := make([]string, 0, len(value.Content))
		for _, item := range value.Content {
			if item.Kind != yaml.ScalarNode {
				return fmt.Errorf("matcher values must be strings")
			}
			text := strings.TrimSpace(item.Value)
			if text != "" {
				values = append(values, text)
			}
		}
		*m = values
		return nil
	default:
		return fmt.Errorf("matcher must be a string or list of strings")
	}
}

func (m StringMatcher) matches(value string) bool {
	if len(m) == 0 {
		return true
	}
	for _, pattern := range m {
		if pattern == "*" || normalizeToken(pattern) == normalizeToken(value) {
			return true
		}
	}
	return false
}

func (m StringMatcher) matchesSensitivity(value string) bool {
	if len(m) == 0 {
		return true
	}
	actualRank := sensitivityRank(value)
	for _, pattern := range m {
		if pattern == "*" {
			return true
		}
		if expectedRank, ok := parseSensitivity(pattern); ok && expectedRank == actualRank {
			return true
		}
		if normalizeToken(pattern) == normalizeToken(value) {
			return true
		}
	}
	return false
}

type Conditions struct {
	UserRole               StringMatcher `yaml:"user_role"`
	AgentRole              StringMatcher `yaml:"agent_role"`
	Tool                   StringMatcher `yaml:"tool"`
	Action                 StringMatcher `yaml:"action"`
	ResourceSensitivity    StringMatcher `yaml:"resource_sensitivity"`
	MinResourceSensitivity string        `yaml:"min_resource_sensitivity"`
	RiskScoreGTE           *float64      `yaml:"risk_score_gte"`
	RiskScoreLT            *float64      `yaml:"risk_score_lt"`
}

type Rule struct {
	ID       string     `yaml:"id"`
	Decision string     `yaml:"decision"`
	Reason   string     `yaml:"reason"`
	When     Conditions `yaml:"when"`
}

type PolicySet struct {
	Version         int    `yaml:"version"`
	DefaultDecision string `yaml:"default_decision"`
	DefaultReason   string `yaml:"default_reason"`
	Rules           []Rule `yaml:"rules"`
}

type Engine struct {
	set    PolicySet
	sha256 string
	loaded bool
}

func LoadFile(path string) (Engine, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Engine{}, fmt.Errorf("read policy file %s: %w", path, err)
	}
	return Load(data)
}

// Load parses policy YAML and records the SHA-256 of the raw bytes so every
// decision can be traced back to the exact policy document that produced it.
func Load(data []byte) (Engine, error) {
	var set PolicySet
	if err := yaml.Unmarshal(data, &set); err != nil {
		return Engine{}, fmt.Errorf("parse policy YAML: %w", err)
	}
	engine, err := NewEngine(set)
	if err != nil {
		return Engine{}, err
	}
	sum := sha256.Sum256(data)
	engine.sha256 = hex.EncodeToString(sum[:])
	return engine, nil
}

func NewEngine(set PolicySet) (Engine, error) {
	applyDefaults(&set)
	if err := validatePolicySet(set); err != nil {
		return Engine{}, err
	}
	return Engine{set: set, loaded: true}, nil
}

func DefaultEngine() Engine {
	engine, err := NewEngine(DefaultPolicySet())
	if err != nil {
		return Engine{set: PolicySet{DefaultDecision: defaultDecision, DefaultReason: defaultReason}, loaded: true}
	}
	return engine
}

// Version reports the policy document version as a string for provenance
// records. It is empty when no version was declared.
func (e Engine) Version() string {
	if e.set.Version == 0 {
		return ""
	}
	return strconv.Itoa(e.set.Version)
}

// SHA256 is the hex SHA-256 of the raw policy YAML. It is empty for engines
// built programmatically (no source document).
func (e Engine) SHA256() string {
	return e.sha256
}

// Loaded reports whether this engine came from a successful policy load.
// The zero Engine is not loaded, which readiness checks treat as degraded.
func (e Engine) Loaded() bool {
	return e.loaded
}

// RuleCount is the number of rules the engine evaluates.
func (e Engine) RuleCount() int {
	return len(e.set.Rules)
}

func DefaultPolicySet() PolicySet {
	return PolicySet{
		Version:         1,
		DefaultDecision: types.DecisionEscalate,
		DefaultReason:   defaultReason,
		Rules: []Rule{
			{
				ID:       "contractor-database-export-deny",
				Decision: types.DecisionDeny,
				Reason:   "contractors may not export or download resources of medium or higher sensitivity",
				When: Conditions{
					UserRole:               StringMatcher{"contractor"},
					Action:                 StringMatcher{"export_report", "download_file", "database_export"},
					MinResourceSensitivity: "medium",
				},
			},
			{
				ID:       "high-sensitive-risk-escalate",
				Decision: types.DecisionEscalate,
				Reason:   "high-sensitivity resources with risk score >= 0.80 require human review",
				When: Conditions{
					MinResourceSensitivity: "high",
					RiskScoreGTE:           floatPtr(0.80),
				},
			},
			{
				ID:       "delete-sensitive-resource-escalate",
				Decision: types.DecisionEscalate,
				Reason:   "record deletions against medium or higher sensitivity resources require human review",
				When: Conditions{
					Action:                 StringMatcher{"delete_record", "delete"},
					MinResourceSensitivity: "medium",
				},
			},
			{
				ID:       "autonomous-admin-risk-escalate",
				Decision: types.DecisionEscalate,
				Reason:   "privileged release and security agents with elevated risk require human review",
				When: Conditions{
					AgentRole:    StringMatcher{"devops_release_agent", "security_monitoring_agent", "autonomous_admin"},
					RiskScoreGTE: floatPtr(0.45),
				},
			},
			{
				ID:       "elevated-risk-escalate",
				Decision: types.DecisionEscalate,
				Reason:   "risk score >= 0.65 requires human review",
				When: Conditions{
					RiskScoreGTE: floatPtr(0.65),
				},
			},
			{
				ID:       "low-risk-allow",
				Decision: types.DecisionAllow,
				Reason:   "risk score < 0.30 and no hard policy matched",
				When: Conditions{
					RiskScoreLT: floatPtr(0.30),
				},
			},
		},
	}
}

func (e Engine) Evaluate(action types.AgentAction, riskScore float64) types.PolicyResult {
	riskScore = normalizeRiskScore(riskScore)

	hardDecision := ""
	hardMatches := make([]string, 0)
	hardReasons := make([]string, 0)
	allowMatches := make([]string, 0)
	allowReasons := make([]string, 0)

	for _, rule := range e.set.Rules {
		if !rule.When.matches(action, riskScore) {
			continue
		}

		switch rule.Decision {
		case types.DecisionDeny:
			hardDecision = types.DecisionDeny
			hardMatches = append(hardMatches, rule.ID)
			hardReasons = append(hardReasons, rule.Reason)
		case types.DecisionEscalate:
			if hardDecision != types.DecisionDeny {
				hardDecision = types.DecisionEscalate
			}
			hardMatches = append(hardMatches, rule.ID)
			hardReasons = append(hardReasons, rule.Reason)
		case types.DecisionAllow:
			allowMatches = append(allowMatches, rule.ID)
			allowReasons = append(allowReasons, rule.Reason)
		}
	}

	var result types.PolicyResult
	switch {
	case hardDecision != "":
		result = buildResult(hardDecision, hardMatches, hardReasons)
	case len(allowMatches) > 0:
		result = buildResult(types.DecisionAllow, allowMatches, allowReasons)
	default:
		decision := e.set.DefaultDecision
		if decision == "" {
			decision = defaultDecision
		}
		reason := e.set.DefaultReason
		if reason == "" {
			reason = defaultReason
		}
		result = buildResult(decision, []string{"default"}, []string{reason})
	}

	// Surface the fact that the request carried a sensitivity label we do not
	// understand; it was ranked at the maximum during matching.
	if _, ok := parseSensitivity(action.ResourceSensitivity.String()); !ok {
		result.Reasons = dedupe(append(result.Reasons, UnknownSensitivityReason(action.ResourceSensitivity.String())))
	}
	return result
}

// UnknownSensitivityReason is the audit reason attached when a request carries
// a sensitivity label the gateway cannot parse.
func UnknownSensitivityReason(value string) string {
	return fmt.Sprintf(
		"resource_sensitivity %q is not recognized; evaluated at the maximum sensitivity rank %d",
		value,
		maxSensitivityRank,
	)
}

// SensitivityRank reports the rank of a sensitivity label and whether the label
// was recognized. Unrecognized labels rank at the maximum (fail-closed).
func SensitivityRank(value string) (int, bool) {
	if rank, ok := parseSensitivity(value); ok {
		return rank, true
	}
	return maxSensitivityRank, false
}

func (c Conditions) matches(action types.AgentAction, riskScore float64) bool {
	if !c.UserRole.matches(action.UserRole) {
		return false
	}
	if !c.AgentRole.matches(action.AgentRole) {
		return false
	}
	if !c.Tool.matches(action.Tool) {
		return false
	}
	if !c.Action.matches(action.Action) {
		return false
	}
	if !c.ResourceSensitivity.matchesSensitivity(action.ResourceSensitivity.String()) {
		return false
	}
	if c.MinResourceSensitivity != "" && sensitivityRank(action.ResourceSensitivity.String()) < sensitivityRank(c.MinResourceSensitivity) {
		return false
	}
	if c.RiskScoreGTE != nil && riskScore < *c.RiskScoreGTE {
		return false
	}
	if c.RiskScoreLT != nil && riskScore >= *c.RiskScoreLT {
		return false
	}
	return true
}

func buildResult(decision string, matches []string, reasons []string) types.PolicyResult {
	return types.PolicyResult{
		Decision: decision,
		// Only an explicit allow is allowed. Escalate means "a human must
		// decide", which is not permission to act.
		Allowed:  decision == types.DecisionAllow,
		Escalate: decision == types.DecisionEscalate,
		Matches:  dedupe(matches),
		Reasons:  dedupe(reasons),
	}
}

func applyDefaults(set *PolicySet) {
	if set.DefaultDecision == "" {
		set.DefaultDecision = defaultDecision
	}
	if set.DefaultReason == "" {
		set.DefaultReason = defaultReason
	}
}

func validatePolicySet(set PolicySet) error {
	if !validDecision(set.DefaultDecision) {
		return fmt.Errorf("default_decision must be allow, deny, or escalate")
	}
	for index, rule := range set.Rules {
		if strings.TrimSpace(rule.ID) == "" {
			return fmt.Errorf("rule %d missing id", index)
		}
		if !validDecision(rule.Decision) {
			return fmt.Errorf("rule %s has invalid decision %q", rule.ID, rule.Decision)
		}
		if strings.TrimSpace(rule.Reason) == "" {
			return fmt.Errorf("rule %s missing reason", rule.ID)
		}
		if err := validateConditions(rule.ID, rule.When); err != nil {
			return err
		}
	}
	return nil
}

func validateConditions(ruleID string, c Conditions) error {
	if c.MinResourceSensitivity != "" {
		if _, ok := parseSensitivity(c.MinResourceSensitivity); !ok {
			return fmt.Errorf("rule %s has invalid min_resource_sensitivity %q", ruleID, c.MinResourceSensitivity)
		}
	}
	for _, value := range c.ResourceSensitivity {
		if value == "*" {
			continue
		}
		if _, ok := parseSensitivity(value); !ok {
			return fmt.Errorf("rule %s has invalid resource_sensitivity %q", ruleID, value)
		}
	}
	if c.RiskScoreGTE != nil && (*c.RiskScoreGTE < 0 || *c.RiskScoreGTE > 1) {
		return fmt.Errorf("rule %s risk_score_gte must be between 0 and 1", ruleID)
	}
	if c.RiskScoreLT != nil && (*c.RiskScoreLT < 0 || *c.RiskScoreLT > 1) {
		return fmt.Errorf("rule %s risk_score_lt must be between 0 and 1", ruleID)
	}
	return nil
}

func validDecision(decision string) bool {
	switch decision {
	case types.DecisionAllow, types.DecisionDeny, types.DecisionEscalate:
		return true
	default:
		return false
	}
}

func normalizeToken(value string) string {
	return strings.ToLower(strings.TrimSpace(value))
}

func normalizeRiskScore(value float64) float64 {
	if value < 0 {
		return 0
	}
	if value > 1 {
		return 1
	}
	return value
}

func sensitivityRank(value string) int {
	rank, _ := SensitivityRank(value)
	return rank
}

func parseSensitivity(value string) (int, bool) {
	text := strings.ToLower(strings.TrimSpace(value))
	text = strings.ReplaceAll(text, "-", "_")
	text = strings.ReplaceAll(text, " ", "_")
	switch text {
	case "none", "public", "0":
		return 0, true
	case "low", "1", "2":
		return 1, true
	case "medium", "moderate", "3":
		return 3, true
	case "high", "4":
		return 4, true
	case "critical", "secret", "5":
		return 5, true
	}
	numeric, err := strconv.Atoi(text)
	if err != nil {
		return 0, false
	}
	if numeric < 0 || numeric > 5 {
		return 0, false
	}
	return numeric, true
}

func dedupe(values []string) []string {
	seen := make(map[string]struct{}, len(values))
	out := make([]string, 0, len(values))
	for _, value := range values {
		value = strings.TrimSpace(value)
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

func floatPtr(value float64) *float64 {
	return &value
}
