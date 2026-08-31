package types

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"
)

// TestSensitivityAcceptsStringsAndNumbers covers the wire forms a client may
// send. The dataset this system trains on encodes sensitivity as an integer
// 1-5, while policy documents name the tiers, so both must decode.
func TestSensitivityAcceptsStringsAndNumbers(t *testing.T) {
	cases := map[string]struct {
		raw      string
		expected Sensitivity
	}{
		"named label":            {`"high"`, "high"},
		"mixed case label":       {`"HIGH"`, "HIGH"},
		"label with spaces":      {`" high "`, " high "},
		"numeric string":         {`"4"`, "4"},
		"unrecognized label":     {`"banana"`, "banana"},
		"empty string":           {`""`, ""},
		"integer":                {`4`, "4"},
		"lowest level":           {`0`, "0"},
		"highest level":          {`5`, "5"},
		"integral float":         {`4.0`, "4"},
		"integral float zero":    {`0.0`, "0"},
		"exponent form":          {`5e0`, "5"},
		"negative zero":          {`-0`, "0"},
		"whitespace around json": {"  3  ", "3"},
	}

	for name, testCase := range cases {
		t.Run(name, func(t *testing.T) {
			var sensitivity Sensitivity
			require.NoError(t, json.Unmarshal([]byte(testCase.raw), &sensitivity))
			require.Equal(t, testCase.expected, sensitivity)
			require.Equal(t, string(testCase.expected), sensitivity.String())
		})
	}
}

func TestSensitivityRejectsUnusableForms(t *testing.T) {
	cases := map[string]struct {
		raw    string
		detail string
	}{
		"fractional":        {`4.5`, "must be a whole number"},
		"tiny fraction":     {`0.0001`, "must be a whole number"},
		"negative fraction": {`-2.5`, "must be a whole number"},
		"above maximum":     {`6`, "must be between 0 and 5"},
		"far above maximum": {`1000000`, "must be between 0 and 5"},
		"negative":          {`-1`, "must be between 0 and 5"},
		"huge exponent":     {`1e300`, "must be between 0 and 5"},
		"null":              {`null`, "but was null"},
		"true":              {`true`, "but was a boolean"},
		"false":             {`false`, "but was a boolean"},
		"object":            {`{"level":4}`, "but was an object"},
		"array":             {`[4]`, "but was an array"},
	}

	for name, testCase := range cases {
		t.Run(name, func(t *testing.T) {
			var sensitivity Sensitivity
			err := json.Unmarshal([]byte(testCase.raw), &sensitivity)

			require.Error(t, err)
			require.Contains(t, err.Error(), "resource_sensitivity", "the error must name the field at fault")
			require.Contains(t, err.Error(), testCase.detail)
			require.Empty(t, sensitivity, "a rejected value must not be partially applied")
		})
	}
}

// TestSensitivityFractionalValueIsNeverTruncated pins the choice to fail rather
// than silently round a risk-relevant field.
func TestSensitivityFractionalValueIsNeverTruncated(t *testing.T) {
	var sensitivity Sensitivity

	err := json.Unmarshal([]byte(`4.9`), &sensitivity)

	require.Error(t, err)
	require.Contains(t, err.Error(), "4.9")
	require.NotEqual(t, Sensitivity("4"), sensitivity)
	require.NotEqual(t, Sensitivity("5"), sensitivity)
}

// TestSensitivityAlwaysMarshalsAsString guards the stored and hashed
// representation: whatever the wire form was, the value leaves as a JSON
// string.
func TestSensitivityAlwaysMarshalsAsString(t *testing.T) {
	for _, raw := range []string{`"high"`, `4`, `4.0`, `"4"`} {
		t.Run(raw, func(t *testing.T) {
			var sensitivity Sensitivity
			require.NoError(t, json.Unmarshal([]byte(raw), &sensitivity))

			encoded, err := json.Marshal(sensitivity)
			require.NoError(t, err)
			require.Equal(t, byte('"'), encoded[0], "must round-trip as a JSON string")
			require.Equal(t, byte('"'), encoded[len(encoded)-1])

			// Re-decoding the emitted form yields the same value.
			var again Sensitivity
			require.NoError(t, json.Unmarshal(encoded, &again))
			require.Equal(t, sensitivity, again)
		})
	}

	encoded, err := json.Marshal(Sensitivity("high"))
	require.NoError(t, err)
	require.JSONEq(t, `"high"`, string(encoded))
}

// TestSensitivityNumericAndStringFormsConverge proves 4 and "4" produce an
// identical value, so the two wire forms cannot diverge downstream.
func TestSensitivityNumericAndStringFormsConverge(t *testing.T) {
	var fromNumber, fromString Sensitivity
	require.NoError(t, json.Unmarshal([]byte(`4`), &fromNumber))
	require.NoError(t, json.Unmarshal([]byte(`"4"`), &fromString))

	require.Equal(t, fromString, fromNumber)

	numberJSON, err := json.Marshal(fromNumber)
	require.NoError(t, err)
	stringJSON, err := json.Marshal(fromString)
	require.NoError(t, err)
	require.Equal(t, stringJSON, numberJSON)
}

func TestAgentActionDecodesNumericSensitivity(t *testing.T) {
	const body = `{
		"agent_id": "agent-1",
		"user_id": "user-1",
		"user_role": "analyst",
		"agent_role": "assistant",
		"tool": "database_api",
		"resource": "customers/pii",
		"resource_sensitivity": 4,
		"action": "read"
	}`

	var action AgentAction
	require.NoError(t, json.Unmarshal([]byte(body), &action))

	require.Equal(t, Sensitivity("4"), action.ResourceSensitivity)
	require.Equal(t, "4", action.ResourceSensitivity.String())

	// The action re-serializes with a string sensitivity, which is what the
	// model service and the audit record see.
	encoded, err := json.Marshal(action)
	require.NoError(t, err)
	require.Contains(t, string(encoded), `"resource_sensitivity":"4"`)
}

func TestAgentActionRejectsBadSensitivityWithFieldName(t *testing.T) {
	const body = `{"agent_id":"a","resource_sensitivity":{"level":4}}`

	var action AgentAction
	err := json.Unmarshal([]byte(body), &action)

	require.Error(t, err)
	require.Contains(t, err.Error(), "resource_sensitivity")
	require.Contains(t, err.Error(), "object")
}
