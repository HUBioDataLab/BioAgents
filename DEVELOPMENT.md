# Development Guide

## Setup

Dependencies are managed with `uv`, quality gates with `pre-commit` and GitHub Actions.

```bash
uv sync --all-groups      # or: make dev
uv run pre-commit install # or: make hooks
cp .env.example .env      # then fill in a provider key
```

Agents execute code inside a container, so building the sandbox image once is
part of local setup (and required for E2E tests):

```bash
make sandbox-image        # docker build -f docker/coder.Dockerfile -t bioagents-sandbox .
```

To run the browser E2E layer locally, install Playwright's Chromium binary once:

```bash
uv run playwright install chromium
```

## Make commands

```bash
make help            # list every target
make dev             # install runtime + dev dependencies
make format          # ruff format and autofix
make lint            # lockfile check + all pre-commit hooks
make type-check      # strict mypy over bioagents, biokit and scripts
make arch            # enforce import-linter architectural boundaries
make security        # bandit static security analysis
make audit           # pip-audit known-vulnerability scan on uv.lock
make test            # offline unit suite (random order, no network, >=95% branch floor)
make test-cov        # unit suite with HTML coverage report
make e2e             # all 3 E2E layers (Docker sandbox, live server, browser)
make mutation        # full mutmut mutation run over bioagents/core
make mutation-gate   # PR mutation gate on changed lines vs BASE (85% threshold)
make policy          # PR policy check against BASE
make check           # everything CI's gate requires except Docker E2E
make sandbox-image   # build the sandbox image
make bench           # run the 7-task benchmark
make all             # format, then run make check
```

## Testing & Quality Gates

### Unit & Integration Suite (`make test`)

A plain `uv run pytest` is configured in `pyproject.toml` to refuse shortcuts:

- **Random order (`pytest-randomly`)**: every run uses a fresh seed (CI runs the suite twice in two different random orders).
- **Offline by default (`pytest-socket --disable-socket`)**: loopback (`127.0.0.1`, `localhost`, `::1`) and Unix sockets stay open for in-process servers; any outbound network call fails immediately.
- **Per-test timeout (`pytest-timeout`)**: 60 seconds.
- **Warnings are errors (`filterwarnings = error`)** and **`xfail_strict = true`**.
- **Branch coverage floor**: `fail_under = 95` across `bioagents` and `biokit`, plus **90% `diff-cover`** on lines changed in a PR.

Four opt-in flags declared in `tests/conftest.py` unlock gated suites:

```bash
uv run pytest                     # default: offline, no containers, no network
uv run pytest --rune2e tests/e2e --no-cov  # Docker sandbox + live server + browser E2E
uv run pytest --runintegration    # tests needing a real container or model
uv run pytest --runlive           # tests that call external APIs over the network
uv run pytest --runslow           # slow tests
```

### End-to-End Suite (`make e2e`)

`tests/e2e/` exercises the real system across three layers with only the LLM
provider replaced by a deterministic scripted model (`tests/e2e/scripted_model.py`):

1. **Pipeline (`tests/e2e/test_pipeline.py`)**: drives `run_task` against a real Docker sandbox container, verifying deliverables, prompt context flow, cell recovery, shared container reuse, and zero leaked containers.
2. **Live server (`tests/e2e/test_server.py`)**: runs Uvicorn on a loopback port over real HTTP and WebSockets, checking streaming frames, downloads, mid-run steering, crash recovery, and `/api/query` fallback.
3. **Browser (`tests/e2e/test_browser.py`)**: drives headless Chromium via `pytest-playwright`, verifying query submission, rendered output, artifact preview/download, Escape dismissal, steering, REST fallback, and zero console/page/HTTP errors.

Override the image tag with `BIOAGENTS_E2E_IMAGE` (or `make e2e E2E_IMAGE=bioagents-sandbox:e2e` after `make e2e-image`, which builds the ~300 MB E2E sandbox in ~10s). Passing `--rune2e` without a reachable Docker daemon or image **fails** rather than silently skipping. In CI, every PR runs the full 3-layer E2E suite against `docker/e2e.Dockerfile` as a blocking check, while the ~15 GB `docker/coder.Dockerfile` builds on `main`, manual `workflow_dispatch` runs, and PRs touching Docker, sandbox requirements/environments, or `biokit/`.

### Mutation Testing (`make mutation` / `make mutation-gate`)

`mutmut` 3.x checks that tests assert behaviour rather than merely executing lines:

```bash
make mutation                                             # full bioagents/core run
uv run mutmut results                                     # list surviving mutants
uv run mutmut show <mutant_key>                           # inspect a survivor's diff
make mutation-gate BASE=origin/main                       # PR gate: changed lines >= 85%
```

CI runs `scripts/mutation_gate.py --base origin/<base> --threshold 85 --max-children 2` on every PR touching `bioagents/` or `biokit/`.

### Types, Linting, Architecture & Security

- **mypy (strict)**: runs inside the real project environment (`uv run mypy` and pre-commit), covering `bioagents`, `biokit`, and `scripts`. Dynamic RDKit symbols are isolated in `biokit/_rdkit.py`.
- **ruff**: enforces formatting, imports, bugbear, complexity (`C90 <= 10`, `PLR0911/12/15`), blind-except (`BLE`), no `print` outside CLIs (`T20`), no commented-out code (`ERA`), no blanket suppressions (`PGH`), and full `pytest` style (`PT`).
- **import-linter (`make arch`)**: enforces layer direction (`server | benchmarks -> core -> sandbox`), standalone `biokit`, and host-independent in-container REPL.
- **bandit + pip-audit**: static security checks on source code and CVE scanning against `uv.lock`.
- **workflow lint**: `actionlint` and `check-jsonschema` validate `.github/workflows/*.yml` and `.github/dependabot.yml`.

## PR Policy, Maintainer Review & Overrides

Every pull request must pass two required checks: **`policy`** (`.github/workflows/pr-policy.yml`) and **`gate`** (`.github/workflows/ci.yml`).

### PR Policy Rules (`scripts/ci/pr_policy.py`)

1. **Conventional commit title** (`<= 72` chars, e.g. `fix(planner): respect the run budget`).
2. **Reviewable size**: at most **400 production lines** and **1,200 total lines** (excluding lockfiles and fixtures).
3. **Tests accompany code**: adding/changing production code requires a test change.
4. **Protected gates**: lowering `fail_under` is refused; touching `.github/`, `.pre-commit-config.yaml`, `tests/conftest.py`, `scripts/ci/`, `scripts/mutation_gate.py`, or `[tool.*]` gate config requires `gates:approved`.
5. **Justified suppressions**: every new `# noqa`, `# type: ignore`, `# pragma: no cover`, `# nosec`, or `pytest.skip`/`xfail` must state *why* on the same line or the line above.
6. **Mandatory maintainer review**: any PR opened by someone other than `@mert-ergun` automatically requests `@mert-ergun` as a reviewer and fails `policy` until `@mert-ergun` submits an `APPROVED` review on the PR's current head commit (pushing new commits invalidates prior approval).

### Override Labels (Maintainer-Only)

All override labels are verified against the GitHub issue-events API; only `@mert-ergun` can apply them (an override label applied by any other collaborator is rejected and ignored):

- `size:approved` — accept a PR over the 400 / 1,200 line limit.
- `tests:not-needed` — accept a pure refactor with no test change.
- `gates:approved` — approve intentional changes to CI/gate configuration.
- `suppressions:approved` — accept suppressions without inline reasons.
- `admin:override` — **force-pass all non-test checks** (`policy`, `lint`, `audit`, coverage floor, `diff-cover`, `mypy`, `import-linter`, `mutation`). **Unit tests and E2E tests are never overridable** and must always pass.

### Recommended GitHub Branch Protection (`main`)

On a public repository or GitHub Team/Pro plan, enable branch protection on `main` with:

- Require a pull request before merging + **Require review from Code Owners** (`.github/CODEOWNERS`) + **Dismiss stale pull request approvals when new commits are pushed**.
- Require status checks to pass before merging: **`gate`** and **`policy`**.
- Require branches to be up to date before merging.

## Dependencies

```bash
uv add package-name          # runtime dependency
uv add --dev package-name    # development dependency
uv sync --upgrade            # update everything
uv run pre-commit autoupdate # update the hooks
```

`pyproject.toml` carries the dependencies of both the orchestrator (`bioagents`)
and the sandbox library (`biokit`). The sandbox container does not install this
project directly — it copies `biokit` in and pins its own environment in
`bioagents/sandbox/requirements/`.
