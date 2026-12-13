# AGENTS.md — BioAgents Agentic Coding Guide

This file defines the architecture, invariants, CI gates, and hard constraints for AI coding agents working in this repository. Follow every rule here strictly; CI enforces almost all of them automatically.

---

## 1. Project Mental Model

BioAgents (v2) is a multi-agent computational biology system built around five core ideas:

1. **One-shot DAG planning (`bioagents/core/planner.py`, `plan.py`):** A single planner LLM call emits a `TaskGraph`. Edges are derived automatically from file data flow (`inputs` ↔ `deliverables`) via `wire()`, not hand-ordered.
2. **Deterministic, LLM-free scheduling (`bioagents/core/scheduler.py`):** `Scheduler` dispatches all ready nodes concurrently via `ThreadPoolExecutor`, dynamically funds each node from remaining run budget minus descendant reserves, retries failures (`max_attempts=2`), and skips descendants of failed nodes.
3. **Code-as-capability in one shared Docker sandbox (`bioagents/core/agent.py`, `bioagents/sandbox/`):** There are **no JSON tool schemas, LangChain, LangGraph, or smolagents**. Every agent writes Python cells against `biokit` in a persistent per-node REPL session (`ReplClient` ↔ in-container `ReplServer` on port `8899` with 1s heartbeats). All nodes share `/workspace`, `/models`, and `/opt/toolbox/toolbox`, with isolated Python namespaces.
4. **Disk-based verification (`bioagents/core/verify.py`):** Success is judged by non-empty, substantive files created on disk in `/workspace` after node start — never by agent prose. Empty JSON (`{}`, `[]`, `""`) and header-only CSV/TSV files are rejected.
5. **Scoped blackboard & prefix caching (`bioagents/core/blackboard.py`, `agent.py`, `llm.py`):** Each node sees only upstream facts (`<= 2000` chars) and artifact refs (except global mid-run `steer()` notes). `SYSTEM_PROMPT` stays byte-identical across nodes/runs for prompt caching; role notes go in the user message. Models route by tier (`plan`/`execute` → strong, `report` → mid, `retrieve`/`assure` → cheap).

---

## 2. Repository Layout & Enforced Architectural Boundaries

`uv run lint-imports` (`make arch`) fails CI if any import crosses a boundary defined in `pyproject.toml`:

```
bioagents.server | bioagents.benchmarks   (entry points — never import each other)
                 │
                 ▼
          bioagents.core                  (orchestrator runtime)
                 │
                 ▼
         bioagents.sandbox                (Docker container & REPL client)
```

**Hard import rules (never violate):**
- `biokit` **MUST NEVER** import anything from `bioagents`. (`biokit` is copied standalone into the Docker image.)
- `bioagents.sandbox.repl.server` and `bioagents.sandbox.repl.protocol` **MUST remain Python stdlib only** — never import `bioagents.core`, `bioagents.server`, `bioagents.benchmarks`, `biokit`, or third-party packages.
- **No relative imports anywhere** (`ruff TID252`: `ban-relative-imports = "all"`). Always use absolute imports.

Key directories:
- `bioagents/core/`: `run.py`, `plan.py`, `planner.py`, `scheduler.py`, `agent.py`, `blackboard.py`, `verify.py`, `llm.py`, `pricing.py`, `reference.py`, `biokit_api.txt` (generated), `env.py`.
- `bioagents/sandbox/`: `container.py`, `install_environments.py`, `python_environments.py`, `requirements/{coder,boltz,pytdc}{,.lock}.txt`, `repl/{protocol,server,client}.py`.
- `bioagents/server/`: `__main__.py`, `app.py`, `events.py`, `admin/{auth,store,panel}.py`.
- `bioagents/benchmarks/`: `cli.py`, `v2_runner.py`, `judge.py`, `summarise.py`, `use_case_loader.py`, `use_case_models.py`.
- `biokit/`: `_http.py`, `_rdkit.py`, `chem.py`, `struct.py`, `dock.py`, `esm.py`, `fold.py`, `homology.py`, `toolbox.py`, `data/{pdb,chembl,uniprot,blast,pubmed,variants}.py`.
- `frontend/`: `index.html`, `admin.html`, `static/js/{app,render,admin}.js`, `static/css/{run-view,admin}.css` (note: `main.css` is **not** loaded by `index.html`).
- `docker/`: `coder.Dockerfile` (~15 GB full scientific image), `e2e.Dockerfile` (~300 MB fast CI E2E image).
- `scripts/`: `ci/pr_policy.py`, `mutation_gate.py`, `export_run.py`.
- `tests/`: unit/integration/contract tests + `tests/e2e/` (`conftest.py`, `scripted_model.py`, `test_pipeline.py`, `test_server.py`, `test_browser.py`).

---

## 3. Non-Negotiable CI & PR Policy Constraints

Two GitHub Actions checks gate `main`: **`gate`** (`.github/workflows/ci.yml`) and **`policy`** (`.github/workflows/pr-policy.yml`).

### 3.1. Never Weaken or Touch Quality Gates Unasked
- **DO NOT** modify `.github/`, `.pre-commit-config.yaml`, `tests/conftest.py`, `scripts/ci/`, `scripts/mutation_gate.py`, or any `[tool.*]` gate table in `pyproject.toml` (`ruff`, `mypy`, `pytest`, `coverage`, `importlinter`, `bandit`, `mutmut`) unless explicitly asked by the user. Touching any of them blocks `policy` without maintainer `gates:approved`.
- **NEVER** lower `[tool.coverage.report] fail_under` (currently `95`). It is unconditionally rejected.
- **NEVER** rely on `admin:override`: unit tests and E2E tests are **never overridable**.

### 3.2. PR Scope, Size, Title & Tests
- **PR size limits:** `<= 400` changed production lines (`bioagents/`, `biokit/`, `scripts/`) and `<= 1,200` total changed lines (excluding `uv.lock`, `*.lock.txt`, `bioagents/core/biokit_api.txt`, and `tests/fixtures/`). Keep changes focused and split large tasks.
- **Tests must accompany production code:** Any PR adding lines under `bioagents/`, `biokit/`, or `scripts/` **must** modify or add tests under `tests/*.py`. Write tests that fail without your fix and pass with it.
- **Conventional Commit PR title (`<= 72` chars):**
  `^(feat|fix|refactor|perf|test|docs|build|ci|chore|revert)(\([a-z0-9][a-z0-9._/-]*\))?!?: \S.{3,}$`
- **Suppression justification rule:** Every added `# noqa`, `# type: ignore`, `# pragma: no cover`, `# nosec`, `pytest.mark.skip`, `pytest.mark.skipif`, `pytest.mark.xfail`, `pytest.skip(`, or `pytest.xfail(` **MUST**:
  1. Specify explicit error codes (blanket `# noqa` or `# type: ignore` fails Ruff `PGH`).
  2. Include a human-readable reason (at least 2 letters of explanation outside the directive) on the **same line** or the **line directly above it**, or `reason=...` for pytest marks.

### 3.3. Coverage & Mutation Gates
- **Global branch coverage:** `>= 95%` across `bioagents` and `biokit` (`branch = true`).
- **PR diff coverage:** `>= 90%` on added/modified lines (`diff-cover`).
- **PR mutation testing gate (`scripts/mutation_gate.py`):** Every modified Python source file (non-`__init__.py`) under `bioagents/` or `biokit/` must achieve **`>= 85%` mutation kill rate** on its changed lines.
  - **Implication for agents:** Smoke tests that merely execute code lines will **fail** mutation testing. Assert exact return values, boundary conditions (`<` vs `<=`, `0` vs `1`), error messages/types, side effects, and default arguments.

---

## 4. Coding Standards, Typing & Security

- **Tooling:** Always use `uv` (`uv run ...`, `uv add ...`, `uv sync --frozen`). Never run bare `pip` on the host. Keep `uv.lock` in sync (`uv lock --check`).
- **Formatting:** Python 3.12, line length `100`, double quotes (`ruff format`).
- **Strict typing (`mypy`):** `strict = true` across `bioagents`, `biokit`, and `scripts`.
  - Annotate all functions, methods, and containers.
  - Place type-only imports inside `if TYPE_CHECKING:` (`ruff TCH`).
  - Access dynamically populated RDKit modules (`AllChem`, `Crippen`, `Descriptors`, `Lipinski`, `RDLogger`) via `biokit/_rdkit.py`.
- **Ruff rules that frequently trip generated code:**
  - `C901` (cyclomatic complexity `<= 10`), `PLR0911` (max returns), `PLR0912` (max branches), `PLR0915` (max statements) — decompose into clean helper functions instead of adding `# noqa`.
  - `BLE001` — no blind `except Exception:`; catch specific exceptions (or justify with comment + `# noqa: BLE001` only at genuine isolation boundaries).
  - `T20` — no `print()` outside CLI entrypoints (`benchmarks/cli.py`, `benchmarks/summarise.py`, `core/reference.py`, `sandbox/repl/server.py`, `scripts/`). Use `logging.getLogger(__name__)`.
  - `ERA001` — no commented-out code.
  - `RUF100` — no unused `# noqa`.
  - `PTH` — use `pathlib.Path` instead of `os.path` / `open()`.
  - `DTZ` — always use timezone-aware datetimes (`datetime.now(tz=UTC)`).
  - `ASYNC` — no blocking calls inside `async def`; offload synchronous work with `asyncio.to_thread`.
  - `PT` — follow pytest style rules (e.g., `pytest.raises(Exc, match=...)`, proper fixture syntax).
- **Security invariants (`bandit` + `pip-audit` + project policy):**
  - Never use `shell=True`; pass explicit argument lists to `subprocess.run`.
  - Never use `eval`/`exec` outside `bioagents/sandbox/repl/server.py`; use `ast.literal_eval` for parsing literal data.
  - All external network access in `biokit.data.*` **must** go through `biokit._http.HttpClient` (HTTPS-only, explicit `allowed_hosts` re-checked on redirects, rate limits, bounded `paginate()` returning `Page`). Use `defusedxml` for XML.
  - Validate every user- or agent-supplied path inside a workspace with `target = (root / rel).resolve(); target.is_relative_to(root)`.
  - Never send API keys to the browser, never log `.env` values, never store raw visitor IP addresses in `AdminStore` (use `client_fingerprint`), and never hardcode default admin passwords.

---

## 5. High-Trap Coupled Contracts (Read Before Editing!)

These invariants are pinned by automated tests and will break CI if overlooked:

1. **`biokit/` public API ↔ `bioagents/core/biokit_api.txt`:**
   - Whenever you add, rename, or change the signature/docstring of any public function, class, method, or property in a `REFERENCED_MODULES` module of `biokit/`, **immediately run:**
     ```bash
     uv run python -m bioagents.core.reference
     ```
   - `tests/test_core_reference.py` AND `docker/coder.Dockerfile` both fail if `biokit_api.txt` does not match `build_api_reference()` byte-for-byte.
   - Keep `len(api_reference()) < 32_000`, keep `> 90%` of entries with a first-line docstring, and give every referenced module a clear module docstring (`> 20` chars) for `capability_digest()`.
2. **Prompt prefix caching (`bioagents/core/agent.py`):**
   - Never interpolate per-node or per-run variables into `SYSTEM_PROMPT` — it must remain byte-identical across nodes and runs. Put role-specific guidance in `ROLE_NOTES` (sent in the user message). Learned toolbox entries must always be appended at the very end.
3. **WebSocket frame contract (`bioagents/server/events.py` ↔ `frontend/static/js/app.js`):**
   - `CLIENT_VOCABULARY` in `bioagents/server/events.py` **must exactly equal** the `case '<type>':` branches inside `function handleMessage(data)` in `frontend/static/js/app.js` (`tests/test_server_events.py`).
4. **Frontend contracts (`tests/test_frontend_contract.py` & `tests/test_frontend_render.py`):**
   - Every full-screen overlay (`fixed inset-0`) in `app.js` (except `pointer-events-none` toast rail) **must** include class `modal-overlay` so `Escape` closes it.
   - Never use `alert()` or reference `api_keys` / `apiKeyOpenAI` in `app.js`.
   - Put pure HTML-generating/formatting helpers in `frontend/static/js/render.js` (loaded **before** `app.js` in `frontend/index.html`) and always escape untrusted text with `escapeForHtml()` before adding markup.
   - Put styles for `index.html` (including `.tok-*` syntax classes) in `frontend/static/css/run-view.css` — **not** `main.css` (unlinked).
   - Every `frontend/static/js/*.js` file must pass `node --check`.
5. **Agent roles synchronization:**
   - If you add/rename a role in `bioagents/core/plan.py` (`ROLES`), also update `ROLE_NOTES` in `bioagents/core/agent.py` (if applicable) and `AGENTS` in `frontend/static/js/app.js`.
6. **Sandbox dependencies vs host dependencies:**
   - `docker/coder.Dockerfile` does **not** install `pyproject.toml`; it builds 3 isolated venvs (`coder`, `boltz`, `pytdc` [Python 3.11]) from `bioagents/sandbox/requirements/*.lock.txt` and copies `biokit/` as source.
   - Touching `docker/coder.Dockerfile`, `bioagents/sandbox/requirements/`, `bioagents/sandbox/{install,python}_environments.py`, or `biokit/` triggers the full ~15 GB `sandbox-image` CI build.
7. **Test isolation & offline guarantees (`tests/conftest.py`):**
   - `uv run pytest` enforces `--disable-socket` (loopback & unix sockets allowed), `pytest-randomly` (order shuffled; CI runs twice), `timeout=60`, `filterwarnings=error`, `xfail_strict=true`.
   - Tests must be deterministic and order-independent. Never make outbound network calls in unit tests; inject fakes/mocks (`Chat`, `CellRunner`, `clock`, `monkeypatch`).
   - E2E tests (`tests/e2e/`) assert zero leaked Docker containers and use `ScriptedModel` (`tests/e2e/scripted_model.py`).

---

## 6. Mandatory Verification Workflow

Run targeted tests while iterating:

```bash
uv run pytest tests/test_<module>.py --no-cov
```

Before concluding any task or opening a PR, run the full verification suite matching CI:

```bash
# 1. Regenerate biokit_api.txt if any biokit public API or docstring changed
uv run python -m bioagents.core.reference

# 2. Format and run lint, mypy, import-linter, pip-audit, and unit suite (>=95% branch cov)
make all

# 3. Verify frontend JS syntax (required whenever frontend/static/js/*.js is touched)
for f in frontend/static/js/*.js; do node --check "$f"; done

# 4. Run a second shuffled unit pass (catches hidden test-order coupling)
uv run pytest --no-cov -q

# 5. Check >=90% diff coverage on changed lines (against origin/main)
uv run pytest --cov-report=xml --cov-fail-under=0 -q
uv run diff-cover coverage.xml --compare-branch=origin/main --fail-under=90

# 6. Run mutation gate (>=85% kill rate per changed bioagents/ or biokit/ file)
make mutation-gate BASE=origin/main

# 7. Validate PR policy rules locally
make policy BASE=origin/main TITLE="<type>(<scope>): <subject>"

# 8. Run 3-layer E2E suite when touching core/sandbox/server/frontend/docker
make e2e-image && make e2e E2E_IMAGE=bioagents-sandbox:e2e
```

If any check fails, fix the root cause — never suppress warnings without justification and never relax a gate to make CI green.
