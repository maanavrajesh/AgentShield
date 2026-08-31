package config

import (
	"errors"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func safeProductionConfig() Config {
	return Config{
		Environment:          EnvironmentProduction,
		AuditPseudonymSecret: "a-real-secret-from-the-vault",
		DatabaseURL:          "postgres://gateway:strong-password@db.internal:5432/agentshield?sslmode=verify-full",
		MaxClockSkew:         5 * time.Minute,
		MaxOOVRatio:          0.5,
	}
}

func TestValidatePassesForSafeProductionConfig(t *testing.T) {
	require.NoError(t, safeProductionConfig().Validate())
	require.Empty(t, safeProductionConfig().Warnings())
}

func TestValidateRejectsEachUnsafeProductionSetting(t *testing.T) {
	cases := map[string]struct {
		mutate  func(*Config)
		message string
	}{
		"empty pseudonym secret": {
			mutate:  func(c *Config) { c.AuditPseudonymSecret = "" },
			message: PseudonymSecretEnv + " must be set in production",
		},
		"blank pseudonym secret": {
			mutate:  func(c *Config) { c.AuditPseudonymSecret = "   " },
			message: PseudonymSecretEnv + " must be set in production",
		},
		"placeholder pseudonym secret": {
			mutate:  func(c *Config) { c.AuditPseudonymSecret = InsecureDefaultPseudonymSecret },
			message: "must not be the development placeholder",
		},
		"sslmode disabled": {
			mutate: func(c *Config) {
				c.DatabaseURL = "postgres://gateway:strong-password@db.internal:5432/agentshield?sslmode=disable"
			},
			message: "must not use sslmode=disable in production",
		},
		"built-in credentials": {
			mutate: func(c *Config) {
				c.DatabaseURL = "postgres://agentshield:agentshield@db.internal:5432/agentshield?sslmode=verify-full"
			},
			message: "must not use the built-in agentshield:agentshield credentials",
		},
		"oov ratio out of range": {
			mutate:  func(c *Config) { c.MaxOOVRatio = 1.7 },
			message: "AGENTSHIELD_MAX_OOV_RATIO must be between 0 and 1",
		},
		"negative oov ratio": {
			mutate:  func(c *Config) { c.MaxOOVRatio = -0.2 },
			message: "AGENTSHIELD_MAX_OOV_RATIO must be between 0 and 1",
		},
		"non-positive clock skew": {
			mutate:  func(c *Config) { c.MaxClockSkew = 0 },
			message: "AGENTSHIELD_MAX_CLOCK_SKEW must be positive",
		},
	}

	for name, testCase := range cases {
		t.Run(name, func(t *testing.T) {
			cfg := safeProductionConfig()
			testCase.mutate(&cfg)

			err := cfg.Validate()

			require.Error(t, err)
			require.ErrorIs(t, err, ErrInsecureProductionConfig)
			require.Contains(t, err.Error(), testCase.message)
			require.NotEmpty(t, cfg.Warnings())
		})
	}
}

func TestValidateReportsEveryProblemAtOnce(t *testing.T) {
	cfg := Config{
		Environment:          EnvironmentProduction,
		AuditPseudonymSecret: InsecureDefaultPseudonymSecret,
		DatabaseURL:          defaultDatabaseURL,
		MaxClockSkew:         5 * time.Minute,
		MaxOOVRatio:          0.5,
	}

	err := cfg.Validate()

	require.Error(t, err)
	require.Contains(t, err.Error(), "development placeholder")
	require.Contains(t, err.Error(), "sslmode=disable")
	require.Contains(t, err.Error(), "built-in agentshield:agentshield credentials")
}

func TestValidateIsAdvisoryOutsideProduction(t *testing.T) {
	for _, environment := range []string{"development", "staging", "test", ""} {
		t.Run("environment="+environment, func(t *testing.T) {
			cfg := Config{
				Environment:          environment,
				AuditPseudonymSecret: InsecureDefaultPseudonymSecret,
				DatabaseURL:          defaultDatabaseURL,
				MaxClockSkew:         5 * time.Minute,
				MaxOOVRatio:          0.5,
			}

			require.NoError(t, cfg.Validate(), "unsafe settings must only be fatal in production")
			require.NotEmpty(t, cfg.Warnings(), "but they must still be surfaced as warnings")
			require.False(t, cfg.IsProduction())
		})
	}
}

func TestIsProductionIsCaseInsensitive(t *testing.T) {
	for _, environment := range []string{"production", "Production", "PRODUCTION", " production "} {
		cfg := safeProductionConfig()
		cfg.Environment = environment
		require.True(t, cfg.IsProduction(), environment)
	}
}

func TestWarningsFlagDeprecatedPseudonymEnv(t *testing.T) {
	cfg := safeProductionConfig()
	cfg.UsedDeprecatedPseudonymEnv = true

	warnings := cfg.Warnings()

	require.Len(t, warnings, 1)
	require.Contains(t, warnings[0], DeprecatedPseudonymSecretEnv+" is deprecated")
	require.NoError(t, cfg.Validate(), "the deprecated variable is a warning, not a startup failure")
}

func TestLoadUsesDefaults(t *testing.T) {
	clearEnvironment(t)

	cfg := Load()

	require.Equal(t, ":8080", cfg.Addr)
	require.Equal(t, "development", cfg.Environment)
	require.Equal(t, "dev", cfg.GatewayVersion)
	require.Equal(t, 5*time.Minute, cfg.MaxClockSkew)
	require.Equal(t, 0.5, cfg.MaxOOVRatio)
	require.Equal(t, InsecureDefaultPseudonymSecret, cfg.AuditPseudonymSecret)
	require.False(t, cfg.UsedDeprecatedPseudonymEnv)
	require.False(t, cfg.IsProduction())
}

func TestLoadReadsEnvironment(t *testing.T) {
	clearEnvironment(t)
	t.Setenv("AGENTSHIELD_ENV", "PRODUCTION")
	t.Setenv("AGENTSHIELD_GATEWAY_VERSION", "1.4.0-rc1")
	t.Setenv("AGENTSHIELD_MAX_CLOCK_SKEW", "90s")
	t.Setenv("AGENTSHIELD_MAX_OOV_RATIO", "0.25")
	t.Setenv(PseudonymSecretEnv, "vault-secret")

	cfg := Load()

	require.Equal(t, "production", cfg.Environment)
	require.True(t, cfg.IsProduction())
	require.Equal(t, "1.4.0-rc1", cfg.GatewayVersion)
	require.Equal(t, 90*time.Second, cfg.MaxClockSkew)
	require.Equal(t, 0.25, cfg.MaxOOVRatio)
	require.Equal(t, "vault-secret", cfg.AuditPseudonymSecret)
}

func TestLoadFallsBackToDeprecatedSaltVariable(t *testing.T) {
	clearEnvironment(t)
	t.Setenv(DeprecatedPseudonymSecretEnv, "legacy-salt")

	cfg := Load()

	require.Equal(t, "legacy-salt", cfg.AuditPseudonymSecret)
	require.True(t, cfg.UsedDeprecatedPseudonymEnv)
	require.Contains(t, cfg.Warnings(), DeprecatedPseudonymSecretEnv+" is deprecated; set "+PseudonymSecretEnv+" instead")
}

func TestLoadPrefersCurrentSecretOverDeprecatedSalt(t *testing.T) {
	clearEnvironment(t)
	t.Setenv(PseudonymSecretEnv, "new-secret")
	t.Setenv(DeprecatedPseudonymSecretEnv, "legacy-salt")

	cfg := Load()

	require.Equal(t, "new-secret", cfg.AuditPseudonymSecret)
	require.False(t, cfg.UsedDeprecatedPseudonymEnv)
}

func TestLoadDurationAcceptsBareSeconds(t *testing.T) {
	clearEnvironment(t)
	t.Setenv("AGENTSHIELD_MODEL_TIMEOUT", "1.5")
	t.Setenv("AGENTSHIELD_MAX_CLOCK_SKEW", "not-a-duration")

	cfg := Load()

	require.Equal(t, 1500*time.Millisecond, cfg.ModelTimeout)
	require.Equal(t, 5*time.Minute, cfg.MaxClockSkew, "an unparseable duration falls back to the default")
}

func TestLoadFloatFallsBackOnGarbage(t *testing.T) {
	clearEnvironment(t)
	t.Setenv("AGENTSHIELD_MAX_OOV_RATIO", "half")

	require.Equal(t, 0.5, Load().MaxOOVRatio)
}

func TestErrInsecureProductionConfigIsMatchable(t *testing.T) {
	cfg := safeProductionConfig()
	cfg.AuditPseudonymSecret = ""

	require.True(t, errors.Is(cfg.Validate(), ErrInsecureProductionConfig))
}

func clearEnvironment(t *testing.T) {
	t.Helper()
	for _, key := range []string{
		"AGENTSHIELD_ADDR",
		"AGENTSHIELD_DATABASE_URL",
		"AGENTSHIELD_MODEL_SERVICE_URL",
		"AGENTSHIELD_MODEL_TIMEOUT",
		"AGENTSHIELD_POLICY_PATH",
		"AGENTSHIELD_MIGRATIONS_PATH",
		"AGENTSHIELD_ENV",
		"AGENTSHIELD_GATEWAY_VERSION",
		"AGENTSHIELD_MAX_CLOCK_SKEW",
		"AGENTSHIELD_MAX_OOV_RATIO",
		PseudonymSecretEnv,
		DeprecatedPseudonymSecretEnv,
	} {
		t.Setenv(key, "")
	}
}
