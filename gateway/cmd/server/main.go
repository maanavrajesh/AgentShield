package main

import (
	"context"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/agent-shield/agent-shield/gateway/internal/api"
	"github.com/agent-shield/agent-shield/gateway/internal/audit"
	"github.com/agent-shield/agent-shield/gateway/internal/authz"
	"github.com/agent-shield/agent-shield/gateway/internal/config"
	"github.com/agent-shield/agent-shield/gateway/internal/db"
	"github.com/agent-shield/agent-shield/gateway/internal/modelclient"
	"github.com/agent-shield/agent-shield/gateway/internal/policy"
)

func main() {
	cfg := config.Load()
	logger := slog.New(slog.NewJSONHandler(os.Stdout, nil))
	ctx := context.Background()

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

	auditStore := audit.NewPostgresStore(pool, cfg.AuditHashSalt)
	policyEngine, err := policy.LoadFile(cfg.PolicyPath)
	if err != nil {
		logger.Error("failed to load policy file", "path", cfg.PolicyPath, "error", err)
		os.Exit(1)
	}

	authorizer := authz.New(authz.Options{
		Policy:     policyEngine,
		Scorer:     modelclient.NewHTTPClient(cfg.ModelServiceURL, cfg.ModelTimeout),
		AuditStore: auditStore,
		Logger:     logger,
	})

	server := &http.Server{
		Addr:              cfg.Addr,
		Handler:           api.New(authorizer, auditStore, logger).Routes(),
		ReadHeaderTimeout: 3 * time.Second,
		ReadTimeout:       5 * time.Second,
		WriteTimeout:      10 * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	errs := make(chan error, 1)
	go func() {
		logger.Info("gateway listening", "addr", cfg.Addr, "model_service_url", cfg.ModelServiceURL, "policy_path", cfg.PolicyPath)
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
