<div align="center">

# BioAgents

**A multi-agent AI system for computational biology research.**

[![Status](https://img.shields.io/badge/status-active%20development-blueviolet.svg)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Docker](https://img.shields.io/badge/docker-required-2496ED.svg?logo=docker&logoColor=white)](#install)
[![uv](https://img.shields.io/badge/packaged%20with-uv-DE5FE9.svg)](https://github.com/astral-sh/uv)

</div>

BioAgents answers a computational-biology question by planning the work as a
graph, running the independent parts of it at the same time in a container, and
checking what landed on disk before it answers.

> Built as the BBM479 final-year project at Hacettepe University.

---

## Table of contents

- [The idea](#the-idea)
- [How a run works](#how-a-run-works)
- [Install](#install)
- [Use](#use)
- [The web UI](#the-web-ui)
- [The agents](#the-agents)
- [biokit](#biokit)
- [Configuration](#configuration)
- [Repository layout](#repository-layout)
- [Benchmark](#benchmark)
- [Development](#development)
- [Team](#team)
- [License](#license)

---

## The idea

The obvious way to build a multi-agent system is a supervisor that calls one
specialist, reads its answer, decides who is next, and repeats. That shape is a
**serial star**, and it loses to a single competent coding agent on every axis
that matters: each hop costs a full model round-trip, nothing runs in parallel,
every agent sees a different set of tools, and the only shared state is a
message list that grows without bound.

The claim this project tests is that the problem is the star, not the
multi-agent part:

> A planner emits a task DAG once. A deterministic scheduler — no model in the
> loop — runs independent nodes concurrently. Every agent shares one sandbox,
> one workspace and one blackboard, so no agent redoes another's work and no
> agent can claim a capability is absent. A verifier checks the deliverables on
> disk and re-queues what is missing; it does not pattern-match prose.

Two decisions follow from that and account for most of the difference:

**Capability comes from code, not from tool schemas.** An agent does not pick
from a list of 200 JSON tools; it writes Python against `biokit`, this repo's
scientific library, already installed in the sandbox. Scoring 190 protein
variants is a `for` loop in one cell, not 190 model turns.

**A node sees only its upstream.** The blackboard scopes context by position in
the graph, so a parallel branch is not charged for its sibling's transcript.
The deliberate exception is steering: a note you type mid-run reaches every
node, because that is the point of typing it.

## How a run works

```
     task
      │
      ▼
  ┌────────┐   one model call, once
  │ planner│──────────────────────────► task DAG  (role, deps, deliverables)
  └────────┘
      │
      ▼
  ┌──────────┐  no model in the loop
  │ scheduler│  runs ready nodes concurrently, funds each from the run budget
  └──────────┘
      │
      ├──► agent (execute)  ─┐
      ├──► agent (retrieve) ─┼─►  one sandbox container
      ├──► agent (assure)   ─┘    one /workspace
      │                            one blackboard
      ▼
  ┌────────┐  reads the disk, not the transcript
  │ verify │  re-queues a node whose deliverable is missing
  └────────┘
      │
      ▼
  synthesizer ──► answer
```

The planner's `budget_sec` on a node is an estimate. The **run** budget is the
cap: each attempt is funded from what is left of the run, minus what its
descendants still need, so one slow node cannot starve the graph behind it and
a cheap planner guess cannot cut a node short.

Models are routed by what a node does, not by who it is: `plan` and `execute`
get the strong model, `report`, `retrieve` and `assure` get a cheap one.

## Install

Requires Python 3.12+, [uv](https://github.com/astral-sh/uv) and Docker.

```bash
uv sync --all-groups          # or: make dev
make sandbox-image            # build the image agents execute code in
cp .env.example .env          # then export a provider API key
```

The sandbox image carries rdkit, torch, scikit-learn, AutoDock Vina and
`biokit`. Building it takes a while and only has to happen once. Without it
everything starts, but every run fails at the first attempt to execute code.

## Use

**Web UI** — a chat with a live view of the graph, the code each agent runs and
the files it produces. You can steer a run while it is going.

```bash
uv run bioagents-web           # http://127.0.0.1:8000
```

**Benchmark** — the seven tasks in `use_cases/benchmark7.yaml`, scored on
whether the deliverables exist, with wall-clock and token counts recorded per
run.

```bash
uv run bioagents-bench                              # all seven
uv run bioagents-bench --case task6_bbbp_classification
make bench CASE=task7_esol_regression
```

**Library** — one call, no server.

```python
from bioagents.core.run import RunConfig, run_task

result = run_task(
    "Train a BBBP classifier with a scaffold split and report test AUROC.",
    RunConfig(budget_sec=900),
)
print(result.answer)
print(result.workspace)  # everything the run wrote
```

## The web UI

One page, no build step: `frontend/index.html`, one stylesheet and one
`app.js`, served by the same FastAPI app that runs the graph. A run opens a
WebSocket; the server translates run events into frames in
`bioagents/server/events.py`, and a test parses the shipped `app.js` to check
that the two vocabularies still agree — a frame the client does not name is
dropped in silence, which is the one failure mode a browser cannot show you.

What it does:

| | |
| --- | --- |
| Chat | the question, the agents' progress, the final answer |
| Agents | the seventeen roles, lighting up as the scheduler starts them |
| Code | each agent's cells and their output, as they execute |
| Artifacts | every file the run wrote, downloadable, with previews |
| Structure | NGL viewer; drop a PDB file on it to look at one without a run |
| Logs | the raw event stream, retries and failures included |
| Steering | type during a run and the agents see it on their next step |

What it does not do, so that nothing on the page claims otherwise: there is no
citation or reference panel (the server emits no citations), no tool-approval
prompt (agents write code, they do not call approved tools), and no API-key
form (keys are read from `.env` on the server and never reach the browser).
Panels for all of those existed and were deleted rather than left to look
functional.

`/admin` is a second page over the same server — every run, the node that
failed in it, what it cost, who has been using it — and is closed until
`BIOAGENTS_ADMIN_PASSWORD` is set. See [the admin dashboard](#the-admin-dashboard).

## The agents

Seventeen roles, grouped by the tier that decides which model they get. A role
is a job description and a set of notes about the mistakes that job tends to
make — not a separate process or a separate tool list.

| Tier | Roles |
| --- | --- |
| `plan` | planner, replanner |
| `execute` | coder, ml, dl, docking, structure, cheminformatics, protein_design |
| `retrieve` | retrieval, literature, genomics, mutation_db |
| `assure` | verifier, critic |
| `report` | synthesizer, reporter |

Each role carries the warnings that matter for its work. The docking agent is
told to build its box from the co-crystallised ligand, because a box guessed
from the protein silently docks into the wrong pocket. The protein-design agent
is told that `biokit.esm.EsmScorer` refuses a variant whose stated wild type
disagrees with the sequence, because that is the error that invalidates a whole
scan without failing.

## biokit

The library agents import inside the sandbox. It is a normal Python package
with no model in it, which means every capability is testable on its own.

| Module | What it does |
| --- | --- |
| `biokit.chem` | descriptors, canonicalisation, scaffold splits |
| `biokit.struct` | structures, alignment, pose RMSD |
| `biokit.dock` | AutoDock Vina, boxes from a reference ligand |
| `biokit.esm` | ESM variant scoring at a pinned revision |
| `biokit.fold` | Boltz-2 co-folding of a protein with its ligands |
| `biokit.homology` | local pairwise alignment, conservation across organisms |
| `biokit.toolbox` | tools the agents wrote, published once their tests passed |
| `biokit.data.pdb` | RCSB |
| `biokit.data.chembl` | ChEMBL |
| `biokit.data.uniprot` | UniProt |
| `biokit.data.blast` | NCBI BLAST, submit/poll/fetch |
| `biokit.data.pubmed` | PubMed, batched |
| `biokit.data.variants` | ClinVar, matched on protein change |
| `biokit.data.crossbar` | CROssBAR v2 biomedical knowledge graph (via read-only host proxy) |

`biokit.fold` is the clearest case for the library existing at all. Boltz is
installed in the image, in its own virtualenv because its pins conflict with
the coder environment's — and for one benchmark run that made it invisible: the
agent probed for a folding model, found nothing importable, and reported the
capability missing. A module makes it one call, and `fold.available()` says
whether a prediction is worth planning before an hour is spent discovering it
is not.

Every data function is capped and says so when it truncates, so an unbounded
paginated read cannot quietly become the whole run. The HTTP client requires
HTTPS and an allowlisted host, re-checked on each redirect, and identifies
itself generically — it never sends a user's name or address to an external
service.

## Configuration

Everything has a default; see `.env.example` for the full list.

| Variable | Default | Meaning |
| --- | --- | --- |
| `BIOAGENTS_MODEL_STRONG` | `gpt-5.1` | planning and code |
| `BIOAGENTS_MODEL_MID` | `gpt-5.1-mini` | reporting |
| `BIOAGENTS_MODEL_CHEAP` | `gpt-5.1-mini` | retrieval and checking |
| `BIOAGENTS_SANDBOX_IMAGE` | `bioagents-sandbox` | where code runs |
| `BIOAGENTS_HOST` / `BIOAGENTS_PORT` | `127.0.0.1` / `8000` | web server |
| `BIOAGENTS_WORKSPACE_ROOT` | `generated_artifacts/sessions` | where files land |
| `BIOAGENTS_GPUS` | `auto` | `auto`, `on` or `off` |
| `BIOAGENTS_ADMIN_PASSWORD` | — | unset keeps `/admin` closed |
| `NCBI_API_KEY` | — | raises NCBI's rate limit from 3/s to 10/s |
| `CROSSBAR_API_KEY` | — | enables `biokit.data.crossbar` via a read-only host Unix socket proxy |

Model names are LiteLLM's `provider/model`, so set whichever provider key
matches what you choose.

`bioagents-web` and `bioagents-bench` read `.env` on startup, searching upward
from the working directory. A variable exported in your shell wins over the
file, so a one-off `BIOAGENTS_MODEL_STRONG=... bioagents-bench` still does
what it says.

The server binds to loopback. Binding it to `0.0.0.0` publishes an
unauthenticated service that can start containers and run code; put something
that authenticates in front of it first.

### GPUs

The sandbox asks Docker for the GPU by default and carries on without one if
the host refuses, so nothing breaks on a machine that has none. Actually
getting one needs two more things, and the image ships neither by default:

**1. The host must be able to hand a container a device.** Install your
distribution's NVIDIA container toolkit, point Docker at it, and restart:

```bash
sudo pacman -S --needed nvidia-container-toolkit   # or apt/dnf equivalent
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker run --rm --gpus all bioagents-sandbox nvidia-smi
```

If that last line says `Driver/library version mismatch`, a driver upgrade
is installed but not running: reboot. The check fails on the host too, which
is how to tell it apart from a Docker problem.

**2. The image must hold a CUDA build of torch** — one compiled for *your*
card, which is the part that is easy to get wrong:

```bash
nvidia-smi --query-gpu=compute_cap --format=csv,noheader    # e.g. 12.0
docker build -f docker/coder.Dockerfile -t bioagents-sandbox \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130 .
```

A wheel built before your architecture existed installs cleanly, reports
`torch.cuda.is_available() == True`, and then fails on the first kernel
launch. Compute capability 12.0 (Blackwell, `sm_120`) needs the `cu130`
index; `cu124` does not carry it, and for torch 2.14.1 there is no `cu128`
or `cu129` x86_64 wheel at all. Confirm before building a whole image:

```bash
docker run --rm --gpus all -it python:3.12-slim sh -c \
  'pip install -q --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1 &&
   python -c "import torch; print(torch.cuda.get_arch_list())"'
```

Your card's `sm_` number must appear in that list.

Without both, ESM scoring, Boltz folding and every torch workload run on the
CPU. That is the single largest difference in wall-clock on the compute-heavy
benchmark cases, and it is not something the agent graph can make up for.

### The admin dashboard

`/admin` is the operations view: every run with its plan, every node with its
role, status, retries and elapsed time, the event log behind a failure, and a
`Failures` tab that answers "which specialist is breaking, and with what
message" without opening runs one at a time.

It is closed unless `BIOAGENTS_ADMIN_PASSWORD` is set — there is no default
password. Wrong guesses lock the door for five minutes, comparison is
constant-time, and a session lasts twelve hours or until you sign out.

Runs are recorded whether or not the dashboard is readable, because the
history is worth having either way; `bioagents-web --no-admin` records
nothing. A visitor is stored as a salted hash of address and user agent, so
the database can tell two visitors apart without holding anything that
identifies either.

## Repository layout

```
bioagents/
  core/         planner, scheduler, agent, blackboard, verify, llm, run
  sandbox/      container lifecycle and the in-container REPL
  server/       FastAPI app, WebSocket, the event translator, admin dashboard
  benchmarks/   the 7-task harness and its judge
biokit/         the scientific library agents import inside the sandbox
frontend/       the web UI
docker/         coder.Dockerfile — the sandbox image
use_cases/      benchmark7.yaml
tests/
```

## Benchmark

Seven tasks, scored on deliverables that exist on disk rather than on prose
that sounds finished. Both systems run the same model through OpenRouter
(`z-ai/glm-5.3-flash`), so wall clock and dollars compare directly:

| Task | OpenCode | BioAgents | OpenCode $ | BioAgents $ |
| --- | --- | --- | --- | --- |
| 1. 4GV1 ligand RMSD | complete, 502 s | complete, 272 s | $0.0847 | **$0.0269** |
| 2. AKT1 docking | complete, 1598 s | complete, 2350 s | **$0.1447** | $0.3181 |
| 3. MPXV target selection | complete, 22775 s | **complete, 2565 s** | $0.2987 | **$0.0746** |
| 4. CDK2 ESM-1b scan | complete, 263 s | complete, 361 s | **$0.0397** | $0.0572 |
| 5. Capivasertib analogues | complete, 3155 s | **complete, 379 s** | $0.2448 | **$0.0483** |
| 6. BBBP classification | complete, 195 s | **complete, 147 s** | $0.0290 | **$0.0241** |
| 7. ESOL regression | complete, 152 s | **complete, 105 s** | $0.0242 | **$0.0122** |
| **All seven** | **28,440 s** | **6,179 s** | **$0.8658** | **$0.5613** |

Seven of seven, **4.6× faster and 1.5× cheaper** than OpenCode on the same
model, with OpenCode's own prompt-cache discount applied to the 16.3M cached
tokens its records show. Runs are recorded under `runs/`, which is not in
the repository — the records stay on the machine that produced them. Rebuild
the table for one with `bioagents-table runs/<dir>`, or export a run as
readable Markdown with `python scripts/export_run.py runs/<dir> --out <dest>`.

Three things that number does not say:

- **One run is weak evidence.** Task 2 has been measured at $0.0621,
  $0.2263 and $0.3181 across three runs of substantially the same system —
  a 5x spread, on the task that dominates the suite's cost. That alone moves
  the seven-task total between roughly $0.30 and $0.56, so read the margin
  over OpenCode as "clearly cheaper, somewhere between 1.5x and 3x", not as
  the figure above. The table is one run, recorded honestly; it is not a
  mean, and nothing here has error bars yet.

- **The hardware is not matched.** OpenCode's runs were recorded on a slower
  machine, so the margin on the tool-bound tasks — 3 and 5, where the clock
  is mostly waiting — reads better than it is. The token and dollar columns
  are the fair comparison; the seconds are indicative.
- **Task 1 completed with a wrong number.** It reported a 24.0 A ligand RMSD
  for a pose about 1 A out, because the predicted complex and the crystal
  were measured in different coordinate frames without superposing first.
  The harness scores deliverables, not plausibility, so it passed. `pose_rmsd`
  now refuses that comparison outright; by a scientific standard this run is
  six of seven, and it is recorded here as such.

Where it wins it wins on both axes: task 5 is 8× faster and 5× cheaper, task
3 is 9× faster and a quarter of the cost — and task 3 used to fail outright,
waiting out an NCBI BLAST queue that NCBI itself estimated at six hours. It now reports that failure and computes the
conservation another way, labelled as the substitute it is. Task 2 is where
it loses: 2.2× OpenCode's cost, and a quarter of that went to a node whose
REPL session died and which spent eleven cells writing to it.

Science, on the two tasks with a ground truth: ESOL scaffold-split RMSE
1.757 against OpenCode's 1.846, random-split 1.264 against 1.358; BBBP
scaffold AUROC 0.917 against 0.853 — better on all three.

Tokens: 3.8M across the suite against OpenCode's 18.3M, every call counted on
both sides. Records of every run are kept under `runs/`.

## Development

See [DEVELOPMENT.md](DEVELOPMENT.md). In short: `make dev`, `make hooks`,
`make test`. A plain `pytest` never reaches the network, starts a container or
spends money — three flags open those gates.

Commits follow [Conventional Commits](https://www.conventionalcommits.org/):
`<type>: <subject>`, type ∈ `feat | fix | docs | refactor | test | chore |
perf | ci`.

## Team

| Name | GitHub |
| --- | --- |
| Mert Ergun | [@mert-ergun](https://github.com/mert-ergun) |
| Doğukan Dinçoğuz | [@dogukandincoguz](https://github.com/dogukandincoguz) |
| Nilsu Doğancı | [@nilsu-exe](https://github.com/nilsu-exe) |

## License

[MIT](LICENSE).
