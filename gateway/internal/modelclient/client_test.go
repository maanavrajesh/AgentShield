package modelclient

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/maanavrajesh/AgentShield/gateway/internal/types"
)

func TestHTTPClientDecodesProvenanceFields(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		require.Equal(t, "/score", r.URL.Path)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"risk_score": 0.42,
			"predicted_label": "suspicious",
			"decision_threshold": 0.5,
			"model_name": "gradient-boosting",
			"model_version": "3.1.0",
			"model_artifact_sha256": "deadbeef",
			"oov_ratio": 0.75,
			"out_of_vocabulary_features": ["tool=warp_drive"],
			"attribution_method": "shap",
			"reasons": ["unfamiliar tool"]
		}`))
	}))
	defer server.Close()

	score, err := NewHTTPClient(server.URL, time.Second).Score(context.Background(), types.AgentAction{})

	require.NoError(t, err)
	require.Equal(t, 0.42, score.RiskScore)
	require.Equal(t, "3.1.0", score.ModelVersion)
	require.Equal(t, "deadbeef", score.ModelArtifactSHA256)
	require.Equal(t, 0.75, score.OOVRatio)
	require.Equal(t, []string{"tool=warp_drive"}, score.OutOfVocabularyFeatures)
	require.Equal(t, "shap", score.AttributionMethod)
}

// TestHTTPClientToleratesAnOlderMLService proves the new provenance fields are
// optional: a response without them still scores.
func TestHTTPClientToleratesAnOlderMLService(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"risk_score": 0.1, "predicted_label": "safe"}`))
	}))
	defer server.Close()

	score, err := NewHTTPClient(server.URL, time.Second).Score(context.Background(), types.AgentAction{})

	require.NoError(t, err)
	require.Equal(t, 0.1, score.RiskScore)
	require.Zero(t, score.OOVRatio)
	require.Empty(t, score.ModelVersion)
}

func TestHTTPClientRejectsOutOfRangeValues(t *testing.T) {
	cases := map[string]string{
		"risk score above one": `{"risk_score": 1.5, "predicted_label": "safe"}`,
		"negative risk score":  `{"risk_score": -0.2, "predicted_label": "safe"}`,
		"oov ratio above one":  `{"risk_score": 0.2, "oov_ratio": 4}`,
		"negative oov ratio":   `{"risk_score": 0.2, "oov_ratio": -1}`,
	}
	for name, body := range cases {
		t.Run(name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				_, _ = w.Write([]byte(body))
			}))
			defer server.Close()

			_, err := NewHTTPClient(server.URL, time.Second).Score(context.Background(), types.AgentAction{})

			require.Error(t, err)
		})
	}
}

func TestHTTPClientReportsUpstreamFailure(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte("model exploded"))
	}))
	defer server.Close()

	_, err := NewHTTPClient(server.URL, time.Second).Score(context.Background(), types.AgentAction{})

	require.Error(t, err)
	require.Contains(t, err.Error(), "model exploded")
}

func TestHTTPClientHealth(t *testing.T) {
	var requestedPath string
	status := http.StatusOK
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requestedPath = r.URL.Path
		w.WriteHeader(status)
	}))
	defer server.Close()

	client := NewHTTPClient(server.URL+"/", time.Second)

	require.NoError(t, client.Health(context.Background()))
	require.Equal(t, "/health", requestedPath)

	status = http.StatusServiceUnavailable
	err := client.Health(context.Background())
	require.Error(t, err)
	require.Contains(t, err.Error(), "503")
}

func TestHTTPClientHealthReportsUnreachableService(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	url := server.URL
	server.Close()

	err := NewHTTPClient(url, 200*time.Millisecond).Health(context.Background())

	require.Error(t, err)
}

func TestStaticClientIsADeterministicSeam(t *testing.T) {
	client := NewStaticClient(0.33, "risky", "because")
	client.OOVRatio = 0.6
	client.ModelVersion = "static-1"

	score, err := client.Score(context.Background(), types.AgentAction{})

	require.NoError(t, err)
	require.Equal(t, 0.33, score.RiskScore)
	require.Equal(t, "risky", score.PredictedLabel)
	require.Equal(t, []string{"because"}, score.Reasons)
	require.Equal(t, 0.6, score.OOVRatio)
	require.Equal(t, "static-1", score.ModelVersion)
	require.NoError(t, client.Health(context.Background()))
}

func TestStaticClientDefaultsLabelAndPropagatesErrors(t *testing.T) {
	client := &StaticClient{ScoreValue: 0.1}
	score, err := client.Score(context.Background(), types.AgentAction{})
	require.NoError(t, err)
	require.Equal(t, "safe", score.PredictedLabel)

	client.Err = errors.New("scoring offline")
	client.HealthErr = errors.New("health offline")

	_, err = client.Score(context.Background(), types.AgentAction{})
	require.EqualError(t, err, "scoring offline")
	require.EqualError(t, client.Health(context.Background()), "health offline")
}

func TestClientInterfaceIsSatisfied(t *testing.T) {
	var _ Client = (*HTTPClient)(nil)
	var _ Client = (*StaticClient)(nil)
}
