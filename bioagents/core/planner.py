"""Turning a user's question into a plan, and a finished run into an answer.

Two LLM calls per run, at the two ends. Everything between them is the
scheduler, which has no model in it.

The planner is where the honesty about *when not to decompose* lives. The
previous system took four to nine agent hops before any code ran, even for a
task that was one step. A plan is worth making when the work genuinely has
independent branches; otherwise one node dispatched immediately is both faster
and cheaper, and :func:`plan_run` says so by falling back to exactly that.

The synthesizer is read-only over the blackboard and has no sandbox. The
previous summary step had an executor and re-ran analyses while writing them
up, which made the write-up one of the most expensive parts of a run.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from bioagents.core.agent import DEFAULT_MAX_STEPS
from bioagents.core.llm import Message, Usage, model_for
from bioagents.core.plan import ALL_ROLES, ROLES, PlanError, TaskGraph, single_node_plan
from bioagents.core.reference import capability_digest

if TYPE_CHECKING:
    from bioagents.core.blackboard import Blackboard
    from bioagents.core.llm import Chat

logger = logging.getLogger(__name__)

#: Attempts to get a valid plan out of the model. Each retry carries the
#: validation error, which is written to be repairable.
MAX_PLAN_ATTEMPTS = 3

#: A plan this size or larger, with nothing in it able to run beside
#: anything else, is questioned once. Benchmark task 5 ran as one 11-step
#: node in 126s and as a four-node chain in 805s: every link bought a
#: model call and a cold sandbox namespace and bought back no parallelism.
#: Sandbox time alone went 22s to 164s, re-importing and re-deriving what
#: the previous node had in memory.
CHAIN_LENGTH = 3

CHAIN_COMPLAINT = (
    "No two nodes in that plan can run at the same time: each one waits for "
    "a file the one before it writes. A chain pays a model call per link and "
    "starts each node with a cold sandbox -- nothing it imported, downloaded "
    "or computed carries over -- and buys no parallelism for it. Either name "
    "inputs and deliverables so that independent work really is independent, "
    "or write fewer nodes and let one agent do the chain in one namespace. "
    "If the work is genuinely sequential, send the same plan back unchanged."
)

#: What each group of roles is for, in the planner's words rather than the
#: scheduler's. The tier names (``execute``, ``retrieve``) are deliberately
#: not shown: the first live run emitted ``"role": "execute"`` — the group
#: name instead of a role — and paid a repair call for it.
_ROLE_GROUPS: dict[str, str] = {
    "execute": "computing and writing code",
    "retrieve": "fetching data from outside",
    "assure": "checking what others produced",
}

#: What the library does, a line per module. The planner is told not to
#: plan around tool availability, which also left it blind to what biokit
#: already makes in one call -- so it named deliverables an agent then
#: spent most of its cells building by hand.
_CAPABILITIES = capability_digest()

_ROLE_TABLE = "\n".join(
    f"  {_ROLE_GROUPS[tier] + ':':<32}{', '.join(ROLES[tier])}" for tier in _ROLE_GROUPS
)

PLANNER_SYSTEM = f"""You plan computational biology work for a team of agents.

Reply with one JSON object and nothing else:

{{"goal": "<restate the task in one line>",
  "nodes": [
    {{"id": "fetch_structure",
      "role": "retrieval",
      "goal": "what this agent must achieve, in one or two sentences",
      "inputs": [],
      "deliverables": ["4gv1.pdb"],
      "acceptance": "the structure file exists and parses",
      "budget_sec": 300}}
  ]}}

Roles. Use one of these exact names as a node's "role"; the text on the left
is a grouping, never a value:
{_ROLE_TABLE}

Every agent writes and runs Python in a shared sandbox with the project's
`biokit` library, rdkit, torch and a shared /workspace directory. They are not
limited to a fixed tool list, so never leave work out for want of a tool.

{_CAPABILITIES}

How to plan well:
- An agent gets {DEFAULT_MAX_STEPS} code cells to finish its node, and that
  is a great deal of work: one cell of a past run fetched the BBBP dataset,
  featurised it, split it, trained a random forest, scored it and wrote the
  ROC plot. Size a node by what the work is, not by how many files come out
  of it — files produced by the same computation belong to the same node,
  and splitting them makes the next agent load from disk what this one had
  in memory. The cap is a real limit all the same: a node asking for four
  unrelated files and ten separate analyses runs out of cells and reports
  nothing, not even the parts it finished.
- You do not order the work. `inputs` and `deliverables` are filenames in
  /workspace, and a node waits for another only when it reads a file that
  one writes. So name the files exactly: a node that reads
  `cdk2_sequence.fasta` will wait for whichever node delivers it, and a
  node that reads nothing starts immediately. You never state an order:
  there is no field for one, and the files decide it.
- Everything that can run at the same time will, so prefer several nodes
  over one when they do not feed each other. An ESM scan and a literature
  search over the same protein share no file: as two nodes they cost the
  longer of the two, as one node they cost the sum. This is what the team
  of agents is for.
- But do not split a single line of work into a chain. Five nodes where each
  reads the last one's file is one node pretending to be five, and it pays
  a model call per link.
- Ask for what was asked for. Do not expand "analyse this protein" into ten
  named analyses the user never mentioned; that cost is real and it is spent
  before anything is reported.
- `deliverables` are the files the node must leave in /workspace; globs are
  allowed but concrete names wire the plan together better. The run is
  judged on these files, so declare them for any node that produces a
  result.
- `budget_sec` is wall-clock. Be realistic: a web lookup is ~120s, docking a
  handful of ligands ~600s, training a model ~1800s.
- Do not add a reporting node. The run writes its own summary.
"""

SYNTHESIZER_SYSTEM = """You write the final answer for a computational biology run.

You are given the task and what the agents established. You have no tools and
cannot run anything: report what was found, nothing more.

- Lead with the answer to the question that was asked.
- Give the actual numbers, with units, and say which file each came from.
- If something failed or was not done, say so plainly in one line. Do not
  present a partial run as a complete one.
- Never state a quantity that is not in the findings below. If a value was
  never computed, say it was not computed.
- No preamble, no restating the task, no offers to do more.
"""


def _does_not_fit(graph: TaskGraph, budget_sec: float | None) -> bool:
    """True when the plan's best case is already longer than the run."""
    return budget_sec is not None and graph.critical_path_sec > budget_sec


def _budget_complaint(graph: TaskGraph, budget_sec: float) -> str:
    """Say what the plan costs and what there is, and leave the fix open."""
    return (
        f"That plan cannot finish. Its longest dependency chain needs "
        f"{graph.critical_path_sec:.0f}s and the whole run has {budget_sec:.0f}s, "
        f"so the last nodes would be skipped unfunded and their work would "
        f"simply not happen. This is arithmetic, not a preference: shorten the "
        f"chain, give the nodes budgets that add up to less than the run, or do "
        f"the work in fewer nodes. Spending the budget on nodes that cannot run "
        f"is worse than planning less and finishing it."
    )


def _is_a_chain(graph: TaskGraph) -> bool:
    """True when the plan is several nodes and no two can run together."""
    return len(graph.nodes) >= CHAIN_LENGTH and graph.width == 1


def _planning_prompt(
    task: str, *, budget_sec: float | None = None, max_steps: int | None = None
) -> str:
    """Attach the run's real limits to the user message, keeping the system prefix cached.

    Without the run budget in the first turn, every interactive run (300s) is
    planned against the system prompt's batch examples, rejected by
    :func:`_does_not_fit`, and forced to pay a second strong-model call just
    to learn what the budget was.
    """
    limits: list[str] = []
    if budget_sec is not None:
        limits.append(
            f"Wall-clock budget for this run: {budget_sec:.0f}s "
            "(keep the plan's critical path within it)."
        )
    if max_steps is not None and max_steps != DEFAULT_MAX_STEPS:
        limits.append(f"Each node gets {max_steps} code cells.")
    if not limits:
        return task
    return task + "\n\n" + " ".join(limits)


def plan_run(
    chat: Chat,
    task: str,
    *,
    usage: Usage | None = None,
    max_attempts: int = MAX_PLAN_ATTEMPTS,
    budget_sec: float | None = None,
    max_steps: int | None = None,
) -> TaskGraph:
    """Ask the model for a plan, validating and repairing it.

    A rejected plan goes back with the validation error attached, because
    those messages name the node and suggest the fix. After *max_attempts* the
    run falls back to a single coder node rather than failing: a task that
    cannot be decomposed is still a task that can be done.

    Args:
        budget_sec: What the run has to spend. Given, a plan whose critical
            path exceeds it is rejected and sent back, as many times as
            there are attempts -- unlike the chain question, which is asked
            once because a chain can be the right shape. A plan that cannot
            fit is not a matter of opinion, and accepting one means the
            scheduler funds what it can afford and skips the rest, which is
            how a co-folding node was dropped from a run that then reported
            a structure and no RMSD.
    """
    counter = usage if usage is not None else Usage()
    messages = [
        Message("system", PLANNER_SYSTEM),
        Message("user", _planning_prompt(task, budget_sec=budget_sec, max_steps=max_steps)),
    ]
    last_error = ""
    questioned = False

    for attempt in range(1, max_attempts + 1):
        reply = chat(messages, model=model_for("plan"))
        counter.add(reply)
        try:
            graph = TaskGraph.from_json(reply.text)
        except PlanError as exc:
            last_error = str(exc)
            logger.info("plan attempt %d rejected: %s", attempt, last_error)
            messages.append(Message("assistant", reply.text))
            messages.append(
                Message(
                    "user", f"That plan was rejected: {last_error}\nReply with a corrected plan."
                )
            )
            continue

        if _does_not_fit(graph, budget_sec):
            assert budget_sec is not None
            last_error = (
                f"critical path {graph.critical_path_sec:.0f}s exceeds the {budget_sec:.0f}s run"
            )
            logger.info("plan attempt %d rejected: %s", attempt, last_error)
            messages.append(Message("assistant", reply.text))
            messages.append(Message("user", _budget_complaint(graph, budget_sec)))
            continue

        if not questioned and _is_a_chain(graph):
            # Once. Some work really is sequential -- tasks 1 and 3 are --
            # and a planner that stands by its answer is taken at its word.
            questioned = True
            logger.info("plan is %d nodes wide 1; asking once for a reason", len(graph.nodes))
            messages.append(Message("assistant", reply.text))
            messages.append(Message("user", CHAIN_COMPLAINT))
            continue

        if not graph.goal:
            graph = TaskGraph(nodes=graph.nodes, goal=task)
        return graph

    logger.warning("planner failed %d times (%s); running a single node", max_attempts, last_error)
    # The escape hatch from "this plan does not fit the run" must itself
    # fit the run. single_node_plan carries a 1800s default of its own,
    # which under an interactive budget is six times the whole run.
    if budget_sec is not None:
        return single_node_plan(task, budget_sec=budget_sec)
    return single_node_plan(task)


#: Suffixes whose contents the synthesizer may quote. A result worth stating
#: is a number in a table; a structure or a sequence is neither quotable nor
#: small, and pasting one buys nothing but tokens.
QUOTABLE_SUFFIXES = frozenset({".json", ".csv", ".tsv", ".txt", ".md", ".yaml", ".yml"})

#: Characters taken from any one result file.
MAX_QUOTED_FILE_CHARS = 4_000

#: Characters of result files in total, across the whole answer.
MAX_QUOTED_CHARS = 16_000


def quote_results(blackboard: Blackboard, workspace: Path | str) -> str:
    """The small result files, verbatim, for the synthesizer to quote from.

    A fact is clipped at :data:`~bioagents.core.blackboard.MAX_FACT_CHARS`,
    which is right for node-to-node context and wrong for the last step: the
    agent that computed a table of properties passes on a stump, and the
    write-up then cites "the files" instead of stating what is in them. The
    synthesizer is read-only and runs once, so here the bytes may travel with
    the reference.

    Smallest first, so a fixed budget buys as many files as possible. Returns
    an empty string when there is nothing quotable, and never raises: an
    unreadable file costs the answer a number, not the run.
    """
    root = Path(workspace).resolve()
    readable: list[tuple[int, str, str]] = []
    for ref in blackboard.artifacts:
        target = (root / ref.path).resolve()
        if not target.is_relative_to(root):
            # record_artifact keeps an absolute path when the file was not
            # under the workspace. The answer quotes the run's own output,
            # not whatever else that path happens to reach.
            logger.debug("not quoting %s: outside the workspace", ref.path)
            continue
        if target.suffix.lower() not in QUOTABLE_SUFFIXES:
            continue
        try:
            text = target.read_text(errors="replace")
        except OSError as exc:
            logger.debug("could not quote %s to the synthesizer: %s", ref.path, exc)
            continue
        if text.strip():
            readable.append((len(text), ref.path, text))

    lines: list[str] = []
    spent = 0
    for size, path, text in sorted(readable):
        body = text if size <= MAX_QUOTED_FILE_CHARS else text[:MAX_QUOTED_FILE_CHARS] + "\n[...]"
        if spent + len(body) > MAX_QUOTED_CHARS:
            continue
        spent += len(body)
        lines.extend([f"Contents of {path}:", body, ""])
    return "\n".join(lines).strip()


def synthesize(
    chat: Chat,
    task: str,
    blackboard: Blackboard,
    *,
    usage: Usage | None = None,
    failures: tuple[str, ...] = (),
    workspace: Path | str | None = None,
) -> str:
    """Write the final answer from the blackboard, and from its small results.

    Args:
        failures: Node ids that failed or were skipped. Named explicitly so the
            write-up cannot present a partial run as a complete one — the
            previous benchmark's prose routinely did.
        workspace: Where the run left its files. Given, the small result files
            are quoted into the prompt so the answer can state the numbers it
            was asked for instead of pointing at the files holding them.
    """
    counter = usage if usage is not None else Usage()
    parts = [f"Task: {task}", "", blackboard.digest()]
    if workspace is not None:
        quoted = quote_results(blackboard, workspace)
        if quoted:
            parts.extend(["", quoted])
    if failures:
        parts.extend(["", "These steps did not complete: " + ", ".join(failures) + ". Say so."])

    reply = chat(
        [Message("system", SYNTHESIZER_SYSTEM), Message("user", "\n".join(parts))],
        model=model_for("report"),
    )
    counter.add(reply)
    return reply.text.strip()


def describe_roles() -> str:
    """The role list, for a prompt or a UI dropdown."""
    return ", ".join(sorted(ALL_ROLES))


__all__ = [
    "CHAIN_COMPLAINT",
    "CHAIN_LENGTH",
    "MAX_PLAN_ATTEMPTS",
    "MAX_QUOTED_CHARS",
    "MAX_QUOTED_FILE_CHARS",
    "PLANNER_SYSTEM",
    "QUOTABLE_SUFFIXES",
    "SYNTHESIZER_SYSTEM",
    "describe_roles",
    "plan_run",
    "quote_results",
    "synthesize",
]
