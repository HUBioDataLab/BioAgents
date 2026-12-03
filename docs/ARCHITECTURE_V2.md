# BioAgents v2 — Architecture

**Status:** design, branch `rewrite/core-v2`
**Date:** 2026-12-02

---

## 1. Why a rewrite

A 7-task computational-biology benchmark was run against BioAgents and against
OpenCode (a generic single-loop coding agent), on the **same** model
(`openrouter / z-ai/glm-5.3-flash`). OpenCode completed 7/7. BioAgents completed
3/7, with 2 partials and 2 timeouts, and was 2.4×–12.6× slower on the three
tasks both finished.

Reading the full per-step telemetry (`runs/task*/run.json`, 18.6k lines of
`console.log`) gives a precise accounting of the 16,977s the benchmark took.

### 1.1 Where the time actually went

| # | Root cause | Cost | Evidence |
|---|---|---|---|
| 1 | **Sandbox execute-reply confirmation is lost.** Completed cells are declared failed at the deadline, the kernel is destroyed, state is lost. | **5,855s — 34.5%** | T7 cell 2 (`pd.read_csv` on 90 KB) = 606.6s, killed; cell 3 runs identical code in **3.75s**. T4 cell 10 (`json.loads` + `exists()` checks) = 604.1s → cell 11 = 2.97s. T5 cell 36 (`print(len(x))`) = 636.4s. The killed cells' files are **on disk** — the work succeeded, the reply was lost. |
| 2 | **The `research` node is a write-off.** It runs on a different tool catalogue than the code agents and authors confident impossibility reports. | **4,356s — 25.7%**, 100% discarded | T4 research (587.8s): *"no sandbox execution tool is registered … ESM-1b fitness ratios were never computed"* — the DL node then scores all 190 variants. T6 and T7 have no research node and are the only fast tasks. |
| 3 | **Unbounded tool fan-out, no state compaction.** Raw tool JSON appended verbatim to graph state. | T2: 1,626s → HTTP 400 | 1,925 of 1,936 `ChEMBL_search_activities` calls carried **no `target_chembl_id`** — the agent paginated the whole activity table. 17.6 MB / ~4.4M tokens of `ToolMessage`, every one `"truncated": false`, ending in `requested about 10518315 tokens` against a 1,048,576 limit. |
| 4 | **4–9 specialists before any execution; no fast path.** | 9,031s (53%) elapsed before a code agent ran | Handoffs before first code: T2=47, T5=35, T3=31, T4=19, T1=9 — **T6/T7=1**. T4's 1,242s preamble alone is 4.7× OpenCode's entire 263s run. |
| 5 | **The anti-loop guard is both too aggressive and ineffective.** Breaks on 2 consecutive *identical* calls. | T3 total failure | Resuming a BLAST job *requires* re-calling with the same RID → `Loop detected for agent 'Genomics' … Breaking loop`. The system prompt instructs the agent to *"vary timeout_sec … so successive calls are not identical"* — **the system teaches the agent to evade its own harness.** Meanwhile 1,925 near-identical calls passed through. |
| 6 | **Deadline accounting breaks at the boundaries.** | T3: partial → 0-file timeout | At t=3588s the supervisor routed to the coder: `About 12s remain` → the harness still booted a fresh Docker container → `LLM invoke exceeded 0s`. |
| 7 | **Argument dropping and schema enum mismatches the agent cannot self-correct.** | T4 lost the structure; T5 lost both fallbacks | `download_structure_file` called 3× as `{"file_format": "pdb"}` with `pdb_id` absent, the agent narrating *"retrying with the correct arguments now"* each time. `ZINC_search_by_smiles: 'search' is not one of ['search_by_smiles']` — 6/6 supplier calls rejected on a string literal. |
| 8 | **Tool granularity forces one LLM round-trip per scientific datum.** | 262s to score 3 of 190 | `ESM2_score_missense_variant` is one-variant-per-call. The Analysis agent made 37 calls over 262s and scored **3 of 190** — with a silent ESM-1b/ESM-2 model mix making even those 3 unusable. |
| 9 | **`summary`/`report` re-execute and are identity-confused.** | 241s | T6 summary = 28.5% of the run: *"I received this same task earlier in this run … I must not rebuild a pipeline whose outputs already exist"*, then re-verifies because the ML agent's reported AUROC (0.8891) disagrees with the artifacts (0.9805). |

**Supervisor LLM turns cost only 366s across all 7 tasks (2.2%).** The problem was
never the cost of routing *decisions*. It is that routing *reaches* nodes that
redo or pre-fail the work, over a sandbox that loses completed work.

### 1.2 Structural findings

- `BIOAGENTS_TOOL_MODE=selected` (shipped default) exposes **20 of 110** local
  `@tool` definitions. 17 were ever called; **5 were local code.** The other
  ~12,600 LOC of `tools/` is unreachable.
- **The 7-task driver script does not exist in the repo.** Its banner string,
  its prompt suffix and its task ids appear nowhere in the tree. The benchmark
  is unreproducible as shipped.
- `llms/adapters.py` **synthesizes `final_answer(...)` into the transcript**, and
  the harness classifies completion by reading that same transcript. The harness
  can mark a task complete on a marker it wrote itself.
- `workflows/` (8,744 LOC) has **zero imports** from the agent core, and ~2,400
  LOC of its drug-discovery "science" is seeded-RNG stubs that say so in their
  own docstrings — docking, co-folding, ADMET and retrosynthesis included.
- One sandbox container serves **every task in a run**; kernel state and pip
  installs leak across tasks. `cleanup()` has zero callers.
- RFdiffusion ships 923 MB of weights and has **no working execution path**.
  ESM-3 and SaProt silently delegate to ESM-2. AlphaFold2/Boltz/UniMol return
  `hosted_model_unavailable` stubs.
- `main.py` runs the graph **twice** (`stream`, then `invoke` on the same state).

---

## 2. The thesis

> The failure mode above is not multi-agent. It is a **serial star**: every hop
> funnels through one supervisor, each hop costs a full LLM round-trip, each
> agent sees a different capability surface, and nothing is shared except a
> message list that grows without bound.
>
> **v2 keeps multi-agent and makes it parallel.** A planner emits a task DAG
> once. A deterministic scheduler — no LLM — runs independent nodes
> concurrently. Every agent shares one sandbox, one workspace and one
> blackboard, so no agent can redo work, and no agent can claim a capability is
> absent. A verifier checks deliverables and re-queues; it does not pattern-match
> prose.

This is also the defensible research claim: *a planner-produced task DAG executed
by parallel specialist agents over a shared sandbox and blackboard beats both a
serial supervisor star and a single-loop coding agent, on wall-clock, cost and
completion rate.* Each of those three is measured by the same harness.

---

## 3. Target architecture

```
                      user query
                           │
                   ┌───────▼────────┐
                   │    Planner     │  1 LLM call, strong model
                   └───────┬────────┘  emits a typed TaskGraph:
                           │           nodes = {role, inputs, deliverables,
                           │                    acceptance, budget}
                   ┌───────▼────────┐
                   │   Scheduler    │  deterministic. NO LLM.
                   │                │  topological + budget-aware,
                   │                │  dispatches every ready node at once
                   └───┬───┬───┬────┘
          ┌────────────┘   │   └────────────┐
          ▼                ▼                ▼
   ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
   │ Retrieval   │  │  Coder /    │  │ Literature  │   …specialist roles,
   │ agent       │  │  ML / DL    │  │ agent       │    small models where
   │ (cheap)     │  │  (strong)   │  │ (cheap)     │    the work is narrow
   └──────┬──────┘  └──────┬──────┘  └──────┬──────┘
          │                │                │
          └────────┬───────┴────────┬───────┘
                   ▼                ▼
        ┌──────────────────────────────────────┐
        │  Blackboard (facts + artifact refs)  │  never raw tool JSON
        │  Workspace  (files, one per run)     │  the real shared state
        │  Sandbox    (one container per task) │  every agent can execute
        └──────────────────┬───────────────────┘
                           │
                   ┌───────▼────────┐
                   │   Verifier     │  checks declared deliverables exist
                   │                │  and satisfy acceptance; re-queues a
                   └───────┬────────┘  node with the failure attached
                           │
                   ┌───────▼────────┐
                   │  Synthesizer   │  1 LLM call over the blackboard
                   └────────────────┘
```

### 3.1 How each root cause is closed

| Root cause | Closed by |
|---|---|
| 1 — lost execute-reply | **§4.** Hand-rolled Jupyter websocket client is deleted. A purpose-built REPL server in the container heartbeats while running; the host never kills a cell that is alive. |
| 2 — research pre-fails | **Every agent shares one sandbox and one capability surface.** No role can be in a state where execution is unavailable to it. The planner never schedules a "go find out whether this is possible" node. |
| 3 — unbounded fan-out | **§5.** One data layer with hard pagination caps, disk caching, and explicit truncation markers. The blackboard stores an artifact *reference* and a summary, never the payload. |
| 4 — 4–9 hops before execution | Scheduler is deterministic and dispatches in parallel from t=0. A one-node plan dispatches a code agent immediately. |
| 5 — loop guard | Deleted. Replaced by per-node attempt budgets and a verifier that re-queues with the concrete failure. Idempotent polling (BLAST RID resume) is a first-class, supported pattern in the data layer. |
| 6 — deadline boundaries | Scheduler owns one budget and refuses to dispatch a node it cannot fund. No container is started for a node without budget. |
| 7 — argument dropping | **§6.** Capability is reached from *code*, not from JSON tool schemas, so there is no enum/arg-name surface to get wrong. The few remaining LLM tools get strict validation with the valid values in the error. |
| 8 — per-datum round-trips | **§6.** `biokit` is importable inside the sandbox: 190 variants is one loop in one cell, not 190 LLM turns. |
| 9 — summary re-executes | Synthesizer is read-only over the blackboard and has no executor. It cannot re-run anything. |

---

## 4. Execution substrate

**Deleted:** `sandbox/websocket_runner.py`, `sandbox/resilient_executor.py`,
`sandbox/checkpoint.py`, `sandbox/pip_guard.py` — ~1,100 LOC that exists only
because the unit of durability is a live kernel namespace reached over a
hand-rolled Jupyter wire protocol.

**Replaced by** a small REPL server that runs inside the sandbox image and
speaks one length-prefixed JSON protocol:

- `exec` → runs code in a persistent namespace.
- Streams `stdout`/`stderr` incrementally so the host sees progress.
- **Emits a heartbeat every second while a cell is running.** The host kills a
  cell only on genuine silence or on a hard wall-clock budget — never because a
  completion reply went missing. This alone recovers ~34.5% of benchmark time.
- Reports completion explicitly, with the exception and traceback as data.

One container **per task**, torn down after it, so state cannot leak between
benchmark cases. Files are the durable unit; the namespace is a cache.

---

## 5. One data layer

UniProt, ChEMBL, RCSB/PDB, PubMed/NCBI, BLAST, PubChem are currently implemented
2–3× over (`tools/`, `tools/custom_tools/`, `workflows/drug_discovery/`), and the
recent retry/backoff fixes landed in only one copy.

v2 has exactly one, in `biokit.data`, with:

- retries with `Retry-After` honoured, per-host rate limits;
- on-disk response caching keyed by request (a re-run is free);
- **hard pagination caps** with an explicit `truncated: true` marker and the
  total count, so an agent can never silently paginate 16,000 records;
- idempotent long-job support (BLAST submit → RID → resume) as a supported call
  shape rather than something the loop guard fights.

---

## 6. Capability model — hybrid

**Primary surface: `biokit`, a Python package installed into the sandbox image.**
The agent writes `from biokit import dock, esm_score, scaffold_split` and calls
it in a loop. Batch work costs one cell, not one LLM turn per item.

`biokit` is where the surviving scientific code goes:

| module | content | provenance |
|---|---|---|
| `biokit.dock` | AutoDock Vina + meeko receptor/ligand prep, interaction extraction | salvaged from `tools/docking_tools.py` — the crown jewel, vina 1.2.7 + meeko installed |
| `biokit.esm` | ESM-1b / ESM-2 masked-marginal scoring, **batched** | salvaged from `tools/esm_tools.py`, `esm_model_loader.py`; 19 GB of pinned HF weights already cached |
| `biokit.chem` | RDKit: QED, SA, logP, ECFP4, Bemis-Murcko scaffold splits, t-SNE | salvaged from `tools/rdkit_tools.py` |
| `biokit.struct` | structure IO, ligand extraction, SMILES conversion, RMSD, ESMFold | salvaged from `tools/structural_tools.py` |
| `biokit.design` | ProteinMPNN (6.6 GB weights, torch+numpy only) | salvaged from `tools/protein_design_tools.py` |
| `biokit.fold` | Boltz co-folding via its own venv | `tools/cofold_tools.py`; **checkpoint provisioning must be fixed** — T1 failed on an evicted 2 GB `.ckpt` |
| `biokit.data` | §5 | consolidation of three copies |

**Secondary surface: a small set of real LLM tools** — literature search,
structure fetch, a few lookups — so the UI keeps showing `tool_call` events and
narrow agents stay cheap. Strictly validated, with valid enum values echoed in
every rejection.

**Deleted as tools:** the entire tool-builder / registry / discovery stack, the
`custom_tools/` generated corpus, the code-string-generating "tools"
(`ml_tools.py`, `visualization_tools.py`, `transcriptomics_tools.py` emit
f-string templates, not computation), and every `hosted_model_unavailable` stub.
RFdiffusion is removed until it has a working execution path; shipping 923 MB of
weights behind a dead `conda activate` is worse than not shipping it.

---

## 7. Agent roster

Many agents — but each is a **role** (prompt + capability subset + model tier)
over one shared executor, not a 40-line copy of the same file. The current tree
has ~20 agents that are byte-for-byte the same boilerplate, and 17 that never
fired in any benchmark run.

| tier | roles | model |
|---|---|---|
| plan | planner, replanner | strong |
| execute | coder, ml, dl, docking, structure, cheminformatics, protein-design | strong |
| retrieve | uniprot/pdb/chembl retrieval, literature, genomics/BLAST, mutation-db | cheap |
| assure | verifier, critic | cheap |
| report | synthesizer, reporter | mid |

Cost comes down because the cheap tier does the high-volume narrow work — this
is where multi-agent genuinely beats a single loop, which must pay strong-model
prices for every token it reads.

---

## 8. Keeping the UI alive

The entire FastAPI app currently lives in `frontend/server.py` (2,549 LOC);
nothing under `bioagents/` registers a route. The browser code (11,538 LOC,
zero-dependency vanilla ES2020) stays **verbatim**.

The contract is the WebSocket event vocabulary: 5 inbound types and **19
outbound**, consumed by an unvalidated 60-line `switch` in `app.js`. A field-name
drift fails silently.

**A conformance test is written against that switch before the server is
touched**, and the new runtime emits exactly those events.

`workflows/`: the DAG engine, the real compute nodes and the gate logic are kept
and moved onto the shared data layer. The ~2,400 LOC of seeded-RNG stub lanes are
deleted — a fake docking score presented as a result is worse than an error.

---

## 9. Sequencing

Each stage is independently verifiable, and the benchmark is the gate.

1. ✅ **Rebuild the 7-task driver** against the *current* code, producing a
   reproducible baseline. Nothing is measurable until this exists, and it is
   cheap: the schema, batch runner and argparse shell all exist unwired.
2. ✅ **Replace the execution substrate** (§4). Largest single win; measurable
   on its own against the baseline.
3. ✅ **`biokit`** — data layer first (§5), then salvage the science (§6).
   `_http`, `chembl`, `uniprot`, `pdb`, `blast`, `pubmed`, `chem`, `esm`,
   `struct`, `dock`.
4. ✅ **New runtime** — planner, scheduler, agents, verifier, synthesizer (§3),
   tied together by `bioagents/core/run.py` and reachable from the benchmark
   with `bioagents-bench --engine v2`.
5. ✅ **Port the server**, WS conformance test first (§8). The vocabulary is
   checked against the switch parsed out of `app.js`, so neither side can
   drift in silence.
6. ⬜ **Delete the old tree** in one commit, once v2 passes.

### Success criteria

Against the same model and the same 7 tasks:

- **completion** ≥ 6/7 full (baseline: 3/7)
- **wall clock** faster than OpenCode on every task both complete
- **cost** below OpenCode's 18.3M tokens, with a prefix-stable system prompt so
  prompt caching actually applies
- **no fabrication** — preserved from the current system, which scored zero
  fabrications and zero false retractions and should keep that property
