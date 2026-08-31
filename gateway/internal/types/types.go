package types

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strconv"
	"time"
)

const (
	DecisionAllow    = "allow"
	DecisionDeny     = "deny"
	DecisionEscalate = "escalate"
)

// ChainSchemaVersion values understood by the audit canonicalizer. Version 1 is
// the original field set and MUST stay byte-for-byte stable so historical rows
// keep verifying. Version 2 appends provenance fields.
const (
	ChainSchemaVersionV1 int16 = 1
	ChainSchemaVersionV2 int16 = 2
	// ChainSchemaVersionCurrent is the version written for new events.
	ChainSchemaVersionCurrent = ChainSchemaVersionV2
)

// MaxSensitivityLevel is the highest numeric sensitivity level the wire format
// accepts. The source dataset encodes sensitivity as 1-5; 0 is the "none" /
// "public" tier the policy engine already understands.
const MaxSensitivityLevel = 5

// Sensitivity is a resource sensitivity label. On the wire it accepts either a
// JSON string ("high", "4") or a JSON number (4, 4.0), because the dataset this
// system is trained on encodes sensitivity numerically while policy documents
// name the tiers. It normalizes to the canonical string form the policy engine
// already parses -- a number becomes its decimal string, a string is kept
// verbatim -- so the stored and hashed representation is unchanged.
//
// Numbers are range-checked here (0..MaxSensitivityLevel) because a number
// outside that range is a client bug, not a label. Strings stay permissive, as
// they always have been: an unrecognized label is not rejected at the wire but
// ranked at the maximum by the policy engine, which also surfaces a reason.
type Sensitivity string

func (s Sensitivity) String() string {
	return string(s)
}

// UnmarshalJSON accepts a JSON string or a JSON number and rejects every other
// JSON type with a message naming the field and what it expected.
func (s *Sensitivity) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 {
		return errors.New("resource_sensitivity must be a string or a number, but was empty")
	}

	switch trimmed[0] {
	case '"':
		var text string
		if err := json.Unmarshal(trimmed, &text); err != nil {
			return fmt.Errorf("resource_sensitivity is not a valid JSON string: %w", err)
		}
		*s = Sensitivity(text)
		return nil
	case 'n':
		return errors.New("resource_sensitivity must be a string or a number, but was null")
	case 't', 'f':
		return errors.New("resource_sensitivity must be a string or a number, but was a boolean")
	case '{':
		return errors.New("resource_sensitivity must be a string or a number, but was an object")
	case '[':
		return errors.New("resource_sensitivity must be a string or a number, but was an array")
	}

	var number float64
	if err := json.Unmarshal(trimmed, &number); err != nil {
		return fmt.Errorf("resource_sensitivity must be a string or a number: %w", err)
	}
	// Truncating a risk-relevant field would be worse than refusing it.
	if number != math.Trunc(number) {
		return fmt.Errorf("resource_sensitivity must be a whole number, but was %s", strconv.FormatFloat(number, 'f', -1, 64))
	}
	if number < 0 || number > MaxSensitivityLevel {
		return fmt.Errorf(
			"resource_sensitivity must be between 0 and %d when given as a number, but was %s",
			MaxSensitivityLevel,
			strconv.FormatFloat(number, 'f', -1, 64),
		)
	}

	*s = Sensitivity(strconv.FormatInt(int64(number), 10))
	return nil
}

// MarshalJSON always emits a JSON string, so audit records, API responses and
// the payload sent to the model service keep the representation they have
// always had.
func (s Sensitivity) MarshalJSON() ([]byte, error) {
	return json.Marshal(string(s))
}

type AgentAction struct {
	AgentID             string            `json:"agent_id"`
	UserID              string            `json:"user_id"`
	UserRole            string            `json:"user_role"`
	AgentRole           string            `json:"agent_role"`
	Tool                string            `json:"tool"`
	Resource            string            `json:"resource"`
	ResourceSensitivity Sensitivity       `json:"resource_sensitivity"`
	Action              string            `json:"action"`
	Timestamp           string            `json:"timestamp,omitempty"`
	RequestID           string            `json:"request_id,omitempty"`
	Nonce               string            `json:"nonce,omitempty"`
	Metadata            map[string]string `json:"metadata,omitempty"`
}

type TopFeature struct {
	Feature    string   `json:"feature"`
	Value      *float64 `json:"value,omitempty"`
	Importance *float64 `json:"importance,omitempty"`
	Direction  string   `json:"direction,omitempty"`
}

// ModelScore mirrors the ML service /score response. Every provenance field is
// optional: an older ML build simply leaves them zero-valued.
type ModelScore struct {
	RiskScore               float64      `json:"risk_score"`
	PredictedLabel          string       `json:"predicted_label"`
	DecisionThreshold       float64      `json:"decision_threshold,omitempty"`
	ModelName               string       `json:"model_name,omitempty"`
	ModelVersion            string       `json:"model_version,omitempty"`
	ModelArtifactSHA256     string       `json:"model_artifact_sha256,omitempty"`
	OOVRatio                float64      `json:"oov_ratio,omitempty"`
	OutOfVocabularyFeatures []string     `json:"out_of_vocabulary_features,omitempty"`
	AttributionMethod       string       `json:"attribution_method,omitempty"`
	TopFeatures             []TopFeature `json:"top_features,omitempty"`
	Reasons                 []string     `json:"reasons,omitempty"`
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
	RequestID     string   `json:"request_id,omitempty"`
}

type AuditEvent struct {
	ID                string            `json:"id"`
	Timestamp         time.Time         `json:"timestamp"`
	Action            AgentAction       `json:"action"`
	Model             ModelScore        `json:"model"`
	Policy            PolicyResult      `json:"policy"`
	Response          AuthorizeResponse `json:"response"`
	PolicyVersion     string            `json:"policy_version,omitempty"`
	PolicySHA256      string            `json:"policy_sha256,omitempty"`
	GatewayVersion    string            `json:"gateway_version,omitempty"`
	DecisionLatencyMS int64             `json:"decision_latency_ms,omitempty"`
	PrevHash          string            `json:"prev_hash"`
	Hash              string            `json:"hash"`
}

type PolicyDecisionRecord struct {
	PolicyID string `json:"policy_id"`
	Decision string `json:"decision"`
	Reason   string `json:"reason"`
}

type AuditEventRecord struct {
	ID                  string                 `json:"id"`
	ChainPosition       int64                  `json:"chain_position"`
	ChainSchemaVersion  int16                  `json:"chain_schema_version"`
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
	RequestID           string                 `json:"request_id,omitempty"`
	ModelVersion        string                 `json:"model_version,omitempty"`
	ModelArtifactSHA256 string                 `json:"model_artifact_sha256,omitempty"`
	PolicyVersion       string                 `json:"policy_version,omitempty"`
	PolicySHA256        string                 `json:"policy_sha256,omitempty"`
	GatewayVersion      string                 `json:"gateway_version,omitempty"`
	DecisionLatencyMS   int64                  `json:"decision_latency_ms,omitempty"`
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
	FromPosition           int64    `json:"from_position,omitempty"`
	LatestPosition         int64    `json:"latest_position,omitempty"`
}

// ChainHead is the checkpoint an external verifier pins to: where the chain
// currently ends, and where it still begins (retention pruning can move the
// first position, and backward pagination needs it to know when it is done).
type ChainHead struct {
	Position      int64     `json:"position"`
	FirstPosition int64     `json:"first_position"`
	EventID       string    `json:"event_id,omitempty"`
	EventHash     string    `json:"event_hash,omitempty"`
	Timestamp     time.Time `json:"timestamp,omitempty"`
	Empty         bool      `json:"empty"`
}
