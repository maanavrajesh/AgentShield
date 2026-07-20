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

	"github.com/agent-shield/agent-shield/gateway/internal/types"
)

type Client interface {
	Score(ctx context.Context, action types.AgentAction) (types.ModelScore, error)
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
	return score, nil
}

type StaticClient struct {
	ScoreValue float64
	Label      string
	Reasons    []string
}

func NewStaticClient(score float64, label string, reasons ...string) *StaticClient {
	return &StaticClient{ScoreValue: score, Label: label, Reasons: reasons}
}

func (c *StaticClient) Score(_ context.Context, _ types.AgentAction) (types.ModelScore, error) {
	label := c.Label
	if label == "" {
		label = "safe"
	}
	return types.ModelScore{
		RiskScore:      c.ScoreValue,
		PredictedLabel: label,
		ModelName:      "static-test-model",
		Reasons:        append([]string{}, c.Reasons...),
	}, nil
}
