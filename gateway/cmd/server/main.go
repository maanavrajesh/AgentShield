package main

import (
	"context"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/maanavrajesh/AgentShield/gateway/internal/api"
	"github.com/maanavrajesh/AgentShield/gateway/internal/audit"
	"github.com/maanavrajesh/AgentShield/gateway/internal/authz"
	"github.com/maanavrajesh/AgentShield/gateway/internal/config"
	"github.com/maanavrajesh/AgentShield/gateway/internal/db"
	"github.com/maanavrajesh/AgentShield/gateway/internal/modelclient"
	"github.com/maanavrajesh/AgentShield/gateway/internal/policy"
)

func main() {
	cfg := config.Load()
	logger := slog.New(slog.NewJSONHandler(os.Stdout, nil))
	ctx := context.Background()

	for _, warning := range cfg.Warnings() {
		logger.Warn("insecure configuration", "environment", cfg.Environment, "detail", warning)
	}
	if err := cfg.Validate(); err != nil {
		logger.Error("refusing to start with an unsafe configuration", "environment", cfg.Environment, "error", err)
		os.Exit(1)
	}

	pool, err := db.OpenPool(ctx, cfg.DatabaseURL)
	if err != nil {
		logger.Error("failed to open database pool", "error", err)
		os.Exit(1)
	}
	defer pool.Close()

	if err := db.Migrate(ctx, pool, cfg.MigrationsPath); err != nil {
		logger.Error("failed to run database migrations", "path", cfg.MigrationsPath, "error", err)
		os.Exit(1)
	}

	auditStore := audit.NewPostgresStore(pool, cfg.AuditPseudonymSecret)
	policyEngine, err := policy.LoadFile(cfg.PolicyPath)
	if err != nil {
		logger.Error("failed to load policy file", "path", cfg.PolicyPath, "error", err)
		os.Exit(1)
	}

	scorer := modelclient.NewHTTPClient(cfg.ModelServiceURL, cfg.ModelTimeout)
	authorizer := authz.New(authz.Options{
		Policy:         policyEngine,
		Scorer:         scorer,
		AuditStore:     auditStore,
		Logger:         logger,
		MaxOOVRatio:    cfg.MaxOOVRatio,
		GatewayVersion: cfg.GatewayVersion,
	})

	handler := api.New(api.Options{
		Authorizer:     authorizer,
		AuditStore:     auditStore,
		Logger:         logger,
		DB:             pool,
		Policy:         policyEngine,
		Model:          scorer,
		MaxClockSkew:   cfg.MaxClockSkew,
		GatewayVersion: cfg.GatewayVersion,
	}).Routes()

	server := &http.Server{
		Addr:              cfg.Addr,
		Handler:           handler,
		ReadHeaderTimeout: 3 * time.Second,
		ReadTimeout:       5 * time.Second,
		WriteTimeout:      10 * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	errs := make(chan error, 1)
	go func() {
		logger.Info(
			"gateway listening",
			"addr", cfg.Addr,
			"environment", cfg.Environment,
			"gateway_version", cfg.GatewayVersion,
			"model_service_url", cfg.ModelServiceURL,
			"policy_path", cfg.PolicyPath,
			"policy_version", policyEngine.Version(),
			"policy_sha256", policyEngine.SHA256(),
		)
		errs <- server.ListenAndServe()
	}()

	shutdownSignals := make(chan os.Signal, 1)
	signal.Notify(shutdownSignals, syscall.SIGINT, syscall.SIGTERM)

	select {
	case err := <-errs:
		if err != nil && err != http.ErrServerClosed {
			logger.Error("gateway stopped unexpectedly", "error", err)
			os.Exit(1)
		}
	case <-shutdownSignals:
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := server.Shutdown(shutdownCtx); err != nil {
			logger.Error("gateway shutdown failed", "error", err)
			os.Exit(1)
		}
	}
}
