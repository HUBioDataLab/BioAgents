.PHONY: help install dev format lint type-check arch security audit test test-cov e2e e2e-image mutation mutation-gate policy check bench sandbox-image hooks clean all

help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

install:  ## Install runtime dependencies
	uv sync

dev:  ## Install runtime and development dependencies
	uv sync --all-groups

format:  ## Format and autofix
	uv run ruff format .
	uv run ruff check --fix .

lint:  ## Lint, format check and every pre-commit hook (what CI's lint job runs)
	uv lock --check
	uv run pre-commit run --all-files

type-check:  ## mypy, strict, over bioagents, biokit and scripts
	uv run mypy

arch:  ## Check the import-layer contracts in pyproject.toml
	uv run lint-imports

security:  ## Static security analysis
	uv run bandit -r bioagents biokit scripts -c pyproject.toml

# CVE-2026-137940 (pillow, via rdkit) has no fixed release; see ci.yml. Drop once one ships.
audit:  ## Known vulnerabilities in the locked dependencies
	uv export --frozen --all-groups --no-hashes --no-emit-project -o .audit-requirements.txt
	uv run pip-audit -r .audit-requirements.txt --disable-pip --no-deps --ignore-vuln CVE-2026-137940; status=$$?; rm -f .audit-requirements.txt; exit $$status

test:  ## Run the offline unit/integration suite
	uv run pytest

test-cov:  ## Run the suite and write an HTML coverage report
	uv run pytest --cov-report=html

E2E_IMAGE ?= bioagents-sandbox
e2e:  ## Run all three E2E layers against E2E_IMAGE (needs Docker + Chromium)
	BIOAGENTS_E2E_IMAGE=$(E2E_IMAGE) uv run pytest --rune2e tests/e2e --no-cov

mutation:  ## Run full mutation testing over bioagents/core
	uv run mutmut run

BASE ?= origin/main
mutation-gate:  ## Run PR mutation gate on lines changed vs BASE (85% threshold)
	uv run python scripts/mutation_gate.py --base $(BASE) --threshold 85

policy:  ## The PR policy against BASE (make policy BASE=origin/main TITLE="fix: ...")
	uv run python scripts/ci/pr_policy.py --base $(BASE) $(if $(TITLE),--title "$(TITLE)",)

check: lint type-check arch audit test  ## Everything CI's gate requires, except Docker E2E

sandbox-image:  ## Build the full scientific image agents execute code in
	docker build -f docker/coder.Dockerfile -t bioagents-sandbox .

e2e-image:  ## Build the lightweight (~300 MB, ~10s) sandbox image for E2E tests
	docker build -f docker/e2e.Dockerfile -t bioagents-sandbox:e2e .

bench:  ## Run the 7-task benchmark (make bench CASE=task6_bbbp_classification)
	uv run bioagents-bench $(if $(CASE),--case $(CASE),)

hooks:  ## Install the pre-commit hooks
	uv run pre-commit install

clean:  ## Remove caches and coverage output
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov coverage.xml mutants
	find . -type d -name "__pycache__" -not -path "./.venv/*" -exec rm -rf {} +
	find . -type f -name "*.pyc" -not -path "./.venv/*" -delete

all: format check  ## Format, then run every check
