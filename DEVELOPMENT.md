# Development Guide

## Setup

Dependencies are managed with `uv`, quality gates with `pre-commit`.

```bash
uv sync --all-groups      # or: make dev
uv run pre-commit install # or: make hooks
cp .env.example .env      # then fill in a provider key
```

Agents run their code in a container, so building the sandbox image once is
part of setup:

```bash
make sandbox-image        # docker build -f docker/coder.Dockerfile -t bioagents-sandbox:v2 .
```

Without it, `bioagents-web` and `bioagents-bench` start but every run fails at
the first attempt to execute code. The test suite does not need it: tests that
want a real container are gated behind `--runintegration`.

## Make commands

```bash
make help            # list every target
make dev             # install runtime + dev dependencies
make format          # ruff format and autofix
make lint            # ruff check
make type-check      # mypy over bioagents and biokit
make security        # bandit
make test            # pytest
make test-cov        # pytest with an HTML coverage report
make sandbox-image   # build the sandbox image
make bench           # run the 7-task benchmark
make all             # format, lint, type-check, security, test
```

## Tests

A plain `pytest` never reaches the network, starts a container or spends
money. Three flags open the gates, declared in `tests/conftest.py`:

```bash
uv run pytest                     # the default: offline, no containers
uv run pytest --runintegration    # also run tests needing a real container or model
uv run pytest --runlive           # also run tests that call external services
uv run pytest --runslow           # also run the slow ones
uv run pytest -k "scaffold"       # by name
```

Coverage is measured over both `bioagents` and `biokit`, and reported in the
terminal on every run.

## Pre-commit hooks

They run on `git commit`: whitespace and file checks, ruff (lint and format),
bandit, mypy, and a `uv sync` check that the lockfile matches `pyproject.toml`.
The tests are not among them — run `make test` yourself before pushing.

A hook that rewrites a file makes the commit exit non-zero without committing.
Review what it changed, `git add -u`, and commit again.

Do not bypass the hooks. They are the only thing standing between a careless
change and a red CI run.

### mypy and RDKit

RDKit has no `py.typed` and builds much of its API dynamically at import time,
so a local `make type-check` reports `Descriptors.MolWt` and friends as
missing attributes. The pre-commit hook runs mypy in an isolated environment
where RDKit is absent, so those symbols resolve to `Any` and the gate is
unaffected. Trust the hook, not the local run, for RDKit code.

## Code quality

- Line length 100, enforced by ruff.
- Python 3.12+.
- Type hints on public signatures; mypy runs in strict mode.
- Docstrings on public functions and classes, explaining why rather than what.
- Tests for new behaviour.

## Dependencies

```bash
uv add package-name          # runtime dependency
uv add --dev package-name    # development dependency
uv sync --upgrade            # update everything
uv run pre-commit autoupdate # update the hooks
```

`pyproject.toml` carries the dependencies of two programs: the orchestrator
(`bioagents`) and the library agents import inside the sandbox (`biokit`). The
sandbox image does not install this project — it copies `biokit` in and pins
its own environment in `bioagents/sandbox/requirements/`, so adding a package
here does not make it available to an agent.

## Configuration files

- `pyproject.toml` — metadata, dependencies, and every tool's configuration,
  pytest included.
- `.pre-commit-config.yaml` — the commit gate.
- `docker/coder.Dockerfile` — the sandbox image.
- `Makefile` — the commands above.
- `.python-version` — the interpreter uv provisions.
