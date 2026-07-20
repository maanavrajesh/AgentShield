package types

import "time"

const (
	DecisionAllow    = "allow"
	DecisionDeny     = "deny"
	DecisionEscalate = "escalate"
)

type AgentAction struct {
	AgentID             string            `json:"agent_id"`
	UserID              string            `json:"user_id"`
	UserRole            string            `json:"user_role"`
	AgentRole           string            `json:"agent_role"`
	Tool                string            `json:"tool"`
	Resource            string            `json:"resource"`
	ResourceSensitivity string            `json:"resource_sensitivity"`
	Action              string            `json:"action"`
	Timestamp           string            `json:"timestamp,omitempty"`
	Metadata            map[string]string `json:"metadata,omitempty"`
}

type TopFeature struct {
	Feature    string   `json:"feature"`
	Value      *float64 `json:"value,omitempty"`
	Importance *float64 `json:"importance,omitempty"`
	Direction  string   `json:"direction,omitempty"`
}

type ModelScore struct {
	RiskScore         float64      `json:"risk_score"`
	PredictedLabel    string       `json:"predicted_label"`
	DecisionThreshold float64      `json:"decision_threshold,omitempty"`
	ModelName         string       `json:"model_name,omitempty"`
	TopFeatures       []TopFeature `json:"top_features,omitempty"`
	Reasons           []string     `json:"reasons,omitempty"`
}

type PolicyResult struct {
	Decision string   `json:"decision"`
	Allowed  bool     `json:"allowed"`
	Escalate bool     `json:"escalate"`
	Matches  []string `json:"matches"`
	Reasons  []string `json:"reasons"`
}

type AuthorizeResponse struct {
	Decision      string   `json:"decision"`
	RiskScore     float64  `json:"risk_score"`
	Reasons       []string `json:"reasons"`
	PolicyMatches []string `json:"policy_matches"`
	AuditEventID  string   `json:"audit_event_id"`
}

type AuditEvent struct {
	ID        string            `json:"id"`
	Timestamp time.Time         `json:"timestamp"`
	Action    AgentAction       `json:"action"`
	Model     ModelScore        `json:"model"`
	Policy    PolicyResult      `json:"policy"`
	Response  AuthorizeResponse `json:"response"`
	PrevHash  string            `json:"prev_hash"`
	Hash      string            `json:"hash"`
}

type PolicyDecisionRecord struct {
	PolicyID string `json:"policy_id"`
	Decision string `json:"decision"`
	Reason   string `json:"reason"`
}

type AuditEventRecord struct {
	ID                  string                 `json:"id"`
	Timestamp           time.Time              `json:"timestamp"`
	AgentIDHash         string                 `json:"agent_id_hash"`
	UserIDHash          string                 `json:"user_id_hash"`
	UserRole            string                 `json:"user_role"`
	AgentRole           string                 `json:"agent_role"`
	Tool                string                 `json:"tool"`
	ResourceHash        string                 `json:"resource_hash"`
	ResourceSensitivity string                 `json:"resource_sensitivity"`
	Action              string                 `json:"action"`
	RiskScore           float64                `json:"risk_score"`
	Decision            string                 `json:"decision"`
	Reasons             []string               `json:"reasons"`
	PolicyDecisions     []PolicyDecisionRecord `json:"policy_decisions,omitempty"`
	PreviousHash        string                 `json:"previous_hash"`
	EventHash           string                 `json:"event_hash"`
}

type AuditVerification struct {
	Valid                  bool     `json:"valid"`
	FirstInvalidEventID    string   `json:"first_invalid_event_id,omitempty"`
	TotalEventsVerified    int      `json:"total_events_verified"`
	VerificationDurationMS int64    `json:"verification_duration_ms"`
	Errors                 []string `json:"errors,omitempty"`
	LatestHash             string   `json:"latest_hash,omitempty"`
}
