package config

import (
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"
)

const (
	// EnvironmentProduction is the only environment where Validate is fatal.
	EnvironmentProduction = "production"

	// InsecureDefaultPseudonymSecret is the placeholder secret shipped for
	// local development. It must never be used in production.
	InsecureDefaultPseudonymSecret = "local-development-only"

	// DeprecatedPseudonymSecretEnv is the pre-HMAC variable name. It is still
	// honoured (with a warning) so existing deployments keep verifying.
	DeprecatedPseudonymSecretEnv = "AGENTSHIELD_AUDIT_HASH_SALT"

	// PseudonymSecretEnv is the current variable name.
	PseudonymSecretEnv = "AGENTSHIELD_AUDIT_PSEUDONYM_SECRET"

	defaultDatabaseURL = "postgres://agentshield:agentshield@localhost:5432/agentshield?sslmode=disable"
)

type Config struct {
	Addr            string
	DatabaseURL     string
	ModelServiceURL string
	ModelTimeout    time.Duration
	PolicyPath      string
	MigrationsPath  string

	// AuditPseudonymSecret keys the HMAC used to pseudonymize identifiers.
	AuditPseudonymSecret string
	// UsedDeprecatedPseudonymEnv is true when the secret came from the
	// deprecated AGENTSHIELD_AUDIT_HASH_SALT variable.
	UsedDeprecatedPseudonymEnv bool

	Environment    string
	GatewayVersion string
	MaxClockSkew   time.Duration
	MaxOOVRatio    float64
}

func Load() Config {
	secret, usedDeprecated := loadPseudonymSecret()
	return Config{
		Addr:                       getenv("AGENTSHIELD_ADDR", ":8080"),
		DatabaseURL:                getenv("AGENTSHIELD_DATABASE_URL", defaultDatabaseURL),
		ModelServiceURL:            getenv("AGENTSHIELD_MODEL_SERVICE_URL", "http://localhost:8081"),
		ModelTimeout:               getenvDuration("AGENTSHIELD_MODEL_TIMEOUT", 2*time.Second),
		PolicyPath:                 getenv("AGENTSHIELD_POLICY_PATH", "config/policies.yaml"),
		MigrationsPath:             getenv("AGENTSHIELD_MIGRATIONS_PATH", "migrations"),
		AuditPseudonymSecret:       secret,
		UsedDeprecatedPseudonymEnv: usedDeprecated,
		Environment:                strings.ToLower(strings.TrimSpace(getenv("AGENTSHIELD_ENV", "development"))),
		GatewayVersion:             getenv("AGENTSHIELD_GATEWAY_VERSION", "dev"),
		MaxClockSkew:               getenvDuration("AGENTSHIELD_MAX_CLOCK_SKEW", 5*time.Minute),
		MaxOOVRatio:                getenvFloat("AGENTSHIELD_MAX_OOV_RATIO", 0.5),
	}
}

func loadPseudonymSecret() (string, bool) {
	if value := strings.TrimSpace(os.Getenv(PseudonymSecretEnv)); value != "" {
		return value, false
	}
	if value := strings.TrimSpace(os.Getenv(DeprecatedPseudonymSecretEnv)); value != "" {
		return value, true
	}
	return InsecureDefaultPseudonymSecret, false
}

// IsProduction reports whether the gateway is configured for production, where
// unsafe settings are fatal rather than advisory.
func (c Config) IsProduction() bool {
	return strings.EqualFold(strings.TrimSpace(c.Environment), EnvironmentProduction)
}

// Warnings lists every unsafe setting found, regardless of environment. In
// production these are returned as an error by Validate; in development they
// are logged.
func (c Config) Warnings() []string {
	warnings := make([]string, 0, 4)
	if strings.TrimSpace(c.AuditPseudonymSecret) == "" {
		warnings = append(warnings, PseudonymSecretEnv+" is empty; audit identifiers would be pseudonymized with an empty key")
	} else if c.AuditPseudonymSecret == InsecureDefaultPseudonymSecret {
		warnings = append(warnings, PseudonymSecretEnv+" is still the development placeholder "+strconv.Quote(InsecureDefaultPseudonymSecret))
	}
	if usesDisabledTLS(c.DatabaseURL) {
		warnings = append(warnings, "AGENTSHIELD_DATABASE_URL disables TLS (sslmode=disable)")
	}
	if usesBuiltinCredentials(c.DatabaseURL) {
		warnings = append(warnings, "AGENTSHIELD_DATABASE_URL uses the built-in agentshield:agentshield credentials")
	}
	if c.UsedDeprecatedPseudonymEnv {
		warnings = append(warnings, DeprecatedPseudonymSecretEnv+" is deprecated; set "+PseudonymSecretEnv+" instead")
	}
	if c.MaxOOVRatio < 0 || c.MaxOOVRatio > 1 {
		warnings = append(warnings, "AGENTSHIELD_MAX_OOV_RATIO must be between 0 and 1")
	}
	if c.MaxClockSkew <= 0 {
		warnings = append(warnings, "AGENTSHIELD_MAX_CLOCK_SKEW must be positive")
	}
	return warnings
}

// Validate fails closed: in production any unsafe setting is an error. Outside
// production the same findings are advisory (see Warnings).
func (c Config) Validate() error {
	problems := make([]string, 0, 4)
	if strings.TrimSpace(c.AuditPseudonymSecret) == "" {
		problems = append(problems, PseudonymSecretEnv+" must be set in production")
	} else if c.AuditPseudonymSecret == InsecureDefaultPseudonymSecret {
		problems = append(problems, PseudonymSecretEnv+" must not be the development placeholder "+strconv.Quote(InsecureDefaultPseudonymSecret))
	}
	if usesDisabledTLS(c.DatabaseURL) {
		problems = append(problems, "AGENTSHIELD_DATABASE_URL must not use sslmode=disable in production")
	}
	if usesBuiltinCredentials(c.DatabaseURL) {
		problems = append(problems, "AGENTSHIELD_DATABASE_URL must not use the built-in agentshield:agentshield credentials in production")
	}
	if c.MaxOOVRatio < 0 || c.MaxOOVRatio > 1 {
		problems = append(problems, "AGENTSHIELD_MAX_OOV_RATIO must be between 0 and 1")
	}
	if c.MaxClockSkew <= 0 {
		problems = append(problems, "AGENTSHIELD_MAX_CLOCK_SKEW must be positive")
	}

	if !c.IsProduction() {
		return nil
	}
	if len(problems) == 0 {
		return nil
	}
	return fmt.Errorf("%w: %s", ErrInsecureProductionConfig, strings.Join(problems, "; "))
}

// ErrInsecureProductionConfig is returned (wrapped) for unsafe production
// settings so callers can branch on the class of failure.
var ErrInsecureProductionConfig = errors.New("insecure production configuration")

func usesDisabledTLS(databaseURL string) bool {
	return strings.Contains(strings.ToLower(databaseURL), "sslmode=disable")
}

func usesBuiltinCredentials(databaseURL string) bool {
	return strings.Contains(databaseURL, "agentshield:agentshield@")
}

func getenv(key string, fallback string) string {
	if value := os.Getenv(key); value != "" {
		return value
	}
	return fallback
}

func getenvDuration(key string, fallback time.Duration) time.Duration {
	value := os.Getenv(key)
	if value == "" {
		return fallback
	}
	parsed, err := time.ParseDuration(value)
	if err == nil {
		return parsed
	}
	seconds, err := strconv.ParseFloat(value, 64)
	if err != nil {
		return fallback
	}
	return time.Duration(seconds * float64(time.Second))
}

func getenvFloat(key string, fallback float64) float64 {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return fallback
	}
	parsed, err := strconv.ParseFloat(value, 64)
	if err != nil {
		return fallback
	}
	return parsed
}
