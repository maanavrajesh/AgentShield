package config

import (
	"os"
	"strconv"
	"time"
)

type Config struct {
	Addr            string
	DatabaseURL     string
	ModelServiceURL string
	ModelTimeout    time.Duration
	PolicyPath      string
	MigrationsPath  string
	AuditHashSalt   string
}

func Load() Config {
	return Config{
		Addr:            getenv("AGENTSHIELD_ADDR", ":8080"),
		DatabaseURL:     getenv("AGENTSHIELD_DATABASE_URL", "postgres://agentshield:agentshield@localhost:5432/agentshield?sslmode=disable"),
		ModelServiceURL: getenv("AGENTSHIELD_MODEL_SERVICE_URL", "http://localhost:8081"),
		ModelTimeout:    getenvDuration("AGENTSHIELD_MODEL_TIMEOUT", 2*time.Second),
		PolicyPath:      getenv("AGENTSHIELD_POLICY_PATH", "config/policies.yaml"),
		MigrationsPath:  getenv("AGENTSHIELD_MIGRATIONS_PATH", "migrations"),
		AuditHashSalt:   getenv("AGENTSHIELD_AUDIT_HASH_SALT", "local-development-only"),
	}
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
