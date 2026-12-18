.DEFAULT_GOAL := help
PYTHON := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)

.PHONY: help check check-backend check-frontend fix sync-api lint guardrails frontend test-fast test

help: ## Show available one-command developer & guardrail shortcuts
	@echo "quick_pp developer shortcuts (Windows / no-make: python scripts/qpp_dev.py <cmd>):"
	@echo ""
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  make %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

check: ## Fast pre-PR check (Ruff + security + guardrails + Svelte zero-warning/a11y check)
	$(PYTHON) scripts/qpp_dev.py check

check-backend: ## Fast backend-only check (Ruff + security + guardrails)
	$(PYTHON) scripts/qpp_dev.py check --backend-only

check-frontend: ## Fast frontend-only Svelte/TS/a11y zero-warning check
	$(PYTHON) scripts/qpp_dev.py check --frontend-only

fix: ## Auto-fix Ruff lint issues
	$(PYTHON) scripts/qpp_dev.py fix

sync-api: ## Export FastAPI OpenAPI schema and regenerate frontend openapi.generated.d.ts
	$(PYTHON) scripts/qpp_dev.py sync-api

lint: ## Run Ruff lint and targeted security (--select S) checks
	$(PYTHON) scripts/qpp_dev.py lint

guardrails: ## Run static architecture guardrails & mutation audit middleware tests
	$(PYTHON) scripts/qpp_dev.py guardrails

frontend: ## Run frontend npm test, npm run check, and npm run build
	$(PYTHON) scripts/qpp_dev.py frontend

test-fast: ## Fast backend guardrails/golden tests + frontend npm test & svelte-check
	$(PYTHON) scripts/qpp_dev.py test-fast

test: ## Full CI parity suite (lint + all pytest + sync-api + frontend test/check/build)
	$(PYTHON) scripts/qpp_dev.py test
