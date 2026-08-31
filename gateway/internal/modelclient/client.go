package modelclient

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/maanavrajesh/AgentShield/gateway/internal/types"
)

type Client interface {
	Score(ctx context.Context, action types.AgentAction) (types.ModelScore, error)
	// Health reports whether the scoring service is reachable and ready.
	Health(ctx context.Context) error
}

type HTTPClient struct {
	baseURL    string
	httpClient *http.Client
}

func NewHTTPClient(baseURL string, timeout time.Duration) *HTTPClient {
	if timeout <= 0 {
		timeout = 2 * time.Second
	}
	return &HTTPClient{
		baseURL:    strings.TrimRight(baseURL, "/"),
		httpClient: &http.Client{Timeout: timeout},
	}
}

func (c *HTTPClient) Score(ctx context.Context, action types.AgentAction) (types.ModelScore, error) {
	payload, err := json.Marshal(action)
	if err != nil {
		return types.ModelScore{}, fmt.Errorf("marshal model score request: %w", err)
	}

	request, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/score", bytes.NewReader(payload))
	if err != nil {
		return types.ModelScore{}, fmt.Errorf("build model score request: %w", err)
	}
	request.Header.Set("Content-Type", "application/json")

	response, err := c.httpClient.Do(request)
	if err != nil {
		return types.ModelScore{}, fmt.Errorf("call model service: %w", err)
	}
	defer response.Body.Close()

	body, err := io.ReadAll(io.LimitReader(response.Body, 1<<20))
	if err != nil {
		return types.ModelScore{}, fmt.Errorf("read model service response: %w", err)
	}
	if response.StatusCode < 200 || response.StatusCode >= 300 {
		return types.ModelScore{}, fmt.Errorf("model service returned %d: %s", response.StatusCode, strings.TrimSpace(string(body)))
	}

	var score types.ModelScore
	if err := json.Unmarshal(body, &score); err != nil {
		return types.ModelScore{}, fmt.Errorf("decode model service response: %w", err)
	}
	if score.RiskScore < 0 || score.RiskScore > 1 {
		return types.ModelScore{}, fmt.Errorf("model service returned invalid risk_score %.4f", score.RiskScore)
	}
	if score.OOVRatio < 0 || score.OOVRatio > 1 {
		return types.ModelScore{}, fmt.Errorf("model service returned invalid oov_ratio %.4f", score.OOVRatio)
	}
	return score, nil
}

// Health probes GET {base}/health on the scoring service.
func (c *HTTPClient) Health(ctx context.Context) error {
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, c.baseURL+"/health", nil)
	if err != nil {
		return fmt.Errorf("build model health request: %w", err)
	}

	response, err := c.httpClient.Do(request)
	if err != nil {
		return fmt.Errorf("call model service health: %w", err)
	}
	defer response.Body.Close()
	_, _ = io.Copy(io.Discard, io.LimitReader(response.Body, 1<<16))

	if response.StatusCode < 200 || response.StatusCode >= 300 {
		return fmt.Errorf("model service health returned %d", response.StatusCode)
	}
	return nil
}

// StaticClient is the deterministic scorer used by tests and offline demos.
type StaticClient struct {
	ScoreValue          float64
	Label               string
	Reasons             []string
	OOVRatio            float64
	OutOfVocabulary     []string
	ModelVersion        string
	ModelArtifactSHA256 string
	AttributionMethod   string
	// Err, when set, makes Score fail so fail-closed behaviour can be tested.
	Err error
	// HealthErr, when set, makes Health fail.
	HealthErr error
}

func NewStaticClient(score float64, label string, reasons ...string) *StaticClient {
	return &StaticClient{ScoreValue: score, Label: label, Reasons: reasons}
}

func (c *StaticClient) Score(_ context.Context, _ types.AgentAction) (types.ModelScore, error) {
	if c.Err != nil {
		return types.ModelScore{}, c.Err
	}
	label := c.Label
	if label == "" {
		label = "safe"
	}
	return types.ModelScore{
		RiskScore:               c.ScoreValue,
		PredictedLabel:          label,
		ModelName:               "static-test-model",
		ModelVersion:            c.ModelVersion,
		ModelArtifactSHA256:     c.ModelArtifactSHA256,
		OOVRatio:                c.OOVRatio,
		OutOfVocabularyFeatures: append([]string{}, c.OutOfVocabulary...),
		AttributionMethod:       c.AttributionMethod,
		Reasons:                 append([]string{}, c.Reasons...),
	}, nil
}

func (c *StaticClient) Health(_ context.Context) error {
	return c.HealthErr
}
