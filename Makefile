# AgentShield developer workflow.
#
# Portable POSIX sh recipes only: this must run from the repo root on Linux,
# macOS and Windows (Git Bash). Every knob below is overridable, e.g.
#   make test GO_TEST_FLAGS=-cover
#   make simulate GATEWAY_URL=http://127.0.0.1:18080 SIMULATE_COUNT=200

SHELL := /bin/sh
.DEFAULT_GOAL := help

# python3 on Linux/macOS, python on Windows (miniconda).
PYTHON ?= $(shell command -v python3 >/dev/null 2>&1 && echo python3 || echo python)
GO ?= go
NPM ?= npm
COMPOSE ?= docker compose

GATEWAY_DIR := gateway
ML_DIR := ml
FRONTEND_DIR := frontend
SCRIPTS_DIR := scripts

GO_TEST_FLAGS ?= -race -cover
GATEWAY_URL ?= http://127.0.0.1:18080
SIMULATE_COUNT ?= 1000
LOADTEST_REQUESTS ?= 1000
LOADTEST_CONCURRENCY ?= 20
LOADTEST_TIMEOUT ?= 10

.PHONY: help setup test test-go test-python test-frontend bench train lint \
        lint-go lint-frontend up down logs simulate loadtest clean

help:
	@echo "AgentShield make targets"
	@echo "  setup     Install Go modules, the ML package (editable, with dev extras), and frontend deps"
	@echo "  test      Go tests (-race), Python tests, frontend lint + typecheck"
	@echo "  bench     Go benchmarks (audit hash-chain verification)"
	@echo "  train     Run the ML pipeline: ingest -> features -> train"
	@echo "  lint      go vet + gofmt check, frontend eslint"
	@echo "  up        docker compose up -d --build"
	@echo "  down      docker compose down"
	@echo "  logs      Follow compose logs"
	@echo "  simulate  Run scripts/simulate_agent_actions.py against GATEWAY_URL"
	@echo "  loadtest  Run scripts/load_test.py against GATEWAY_URL"
	@echo "  clean     Remove build output and caches (keeps trained model artifacts)"

# --- setup ------------------------------------------------------------------

setup:
	@echo "==> gateway: downloading Go modules"
	cd $(GATEWAY_DIR) && $(GO) mod download
	@echo "==> ml: installing agentshield-ml[dev]"
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e "./$(ML_DIR)[dev]"
	@echo "==> frontend: installing npm dependencies"
	cd $(FRONTEND_DIR) && $(NPM) ci
	@echo "==> setup complete"

# --- tests ------------------------------------------------------------------

test: test-go test-python test-frontend

test-go:
	@echo "==> go test $(GO_TEST_FLAGS)"
	cd $(GATEWAY_DIR) && $(GO) test ./... $(GO_TEST_FLAGS)

# pytest exits 5 when it collects nothing; that is not a failure here.
test-python:
	@echo "==> pytest"
	@cd $(ML_DIR) && PYTHONPATH=src $(PYTHON) -m pytest tests -q; \
	status=$$?; \
	if [ $$status -eq 5 ]; then echo "no Python tests collected"; exit 0; fi; \
	exit $$status

test-frontend:
	@echo "==> frontend lint + typecheck"
	cd $(FRONTEND_DIR) && $(NPM) run lint && $(NPM) run typecheck

bench:
	@echo "==> go benchmarks"
	cd $(GATEWAY_DIR) && $(GO) test ./... -run '^$$' -bench=. -benchmem

# --- ml pipeline ------------------------------------------------------------

train:
	@echo "==> ingest"
	cd $(ML_DIR) && PYTHONPATH=src $(PYTHON) -m agentshield_ml.ingest
	@echo "==> features"
	cd $(ML_DIR) && PYTHONPATH=src $(PYTHON) -m agentshield_ml.features
	@echo "==> train"
	cd $(ML_DIR) && PYTHONPATH=src $(PYTHON) -m agentshield_ml.train
	@echo "==> artifacts written to $(ML_DIR)/data/processed"

# --- lint -------------------------------------------------------------------

lint: lint-go lint-frontend

lint-go:
	@echo "==> go vet"
	cd $(GATEWAY_DIR) && $(GO) vet ./...
	@echo "==> gofmt"
	@cd $(GATEWAY_DIR) && unformatted=$$(gofmt -l .); \
	if [ -n "$$unformatted" ]; then \
	  echo "gofmt needed for:"; echo "$$unformatted"; exit 1; \
	fi

lint-frontend:
	@echo "==> eslint"
	cd $(FRONTEND_DIR) && $(NPM) run lint

# --- local stack ------------------------------------------------------------

up:
	$(COMPOSE) up -d --build

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f --tail=100

# --- exercises --------------------------------------------------------------

simulate:
	$(PYTHON) $(SCRIPTS_DIR)/simulate_agent_actions.py --base-url $(GATEWAY_URL) --count $(SIMULATE_COUNT)

loadtest:
	$(PYTHON) $(SCRIPTS_DIR)/load_test.py --base-url $(GATEWAY_URL) --requests $(LOADTEST_REQUESTS) --concurrency $(LOADTEST_CONCURRENCY) --timeout $(LOADTEST_TIMEOUT)

# --- housekeeping -----------------------------------------------------------

clean:
	rm -rf $(FRONTEND_DIR)/.next $(FRONTEND_DIR)/out $(FRONTEND_DIR)/tsconfig.tsbuildinfo
	rm -rf $(GATEWAY_DIR)/bin $(GATEWAY_DIR)/coverage.out $(GATEWAY_DIR)/gateway $(GATEWAY_DIR)/gateway.exe
	rm -rf $(ML_DIR)/src/agentshield_ml/__pycache__ $(ML_DIR)/tests/__pycache__ $(SCRIPTS_DIR)/__pycache__
	rm -rf $(ML_DIR)/src/agentshield_ml.egg-info $(ML_DIR)/.pytest_cache .pytest_cache
	@echo "==> cleaned (ml/data/processed left intact; rerun 'make train' to regenerate)"
