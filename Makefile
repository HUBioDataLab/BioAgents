.PHONY: help install dev format lint type-check security test test-cov bench sandbox-image hooks clean all

help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

install:  ## Install runtime dependencies
	uv sync

dev:  ## Install runtime and development dependencies
	uv sync --all-groups

format:  ## Format and autofix
	uv run ruff format .
	uv run ruff check --fix .

lint:  ## Lint
	uv run ruff check .

type-check:  ## Type-check both packages
	uv run mypy bioagents biokit

security:  ## Static security analysis
	uv run bandit -r bioagents biokit -c pyproject.toml

test:  ## Run the test suite
	uv run pytest

test-cov:  ## Run the suite and write an HTML coverage report
	uv run pytest --cov-report=html

sandbox-image:  ## Build the image agents execute code in
	docker build -f docker/coder.Dockerfile -t bioagents-sandbox:v2 .

bench:  ## Run the 7-task benchmark (make bench CASE=task6_bbbp_classification)
	uv run bioagents-bench $(if $(CASE),--case $(CASE),)

hooks:  ## Install the pre-commit hooks
	uv run pre-commit install

clean:  ## Remove caches and coverage output
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov coverage.xml
	find . -type d -name "__pycache__" -not -path "./.venv/*" -exec rm -rf {} +
	find . -type f -name "*.pyc" -not -path "./.venv/*" -delete

all: format lint type-check security test  ## Run every check
