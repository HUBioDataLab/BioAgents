"""The agent loop: a model writes Python, the sandbox runs it, repeat.

This is where the previous system's cost actually came from, and it was not
the number of agents. It was that capability was reached through *JSON tool
schemas*: one LLM turn per scientific operation. Scoring 190 protein variants
meant 190 turns, of which 3 completed in 262 seconds. Fetching a structure
failed three times in a row because the model kept omitting one argument, with
no way to see why.

Here the model writes code. 190 variants is a `for` loop in one cell, biokit's
functions have real signatures that fail loudly on the wrong argument, and a
traceback says exactly what went wrong at the line it went wrong on.

Three things keep it bounded:

- **Observations are clipped.** A cell printing a dataframe cannot grow the
  next prompt without limit; that is how one transcript reached 10.5M tokens.
- **The system prompt is prefix-stable.** Nothing per-run precedes the
  role instructions, so providers can cache the prefix across every agent in
  every run.
- **Steps and wall clock are both capped**, and the budget belongs to the
  scheduler, which already refused to start this node without it.
"""

from __future__ import annotations

import difflib
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from bioagents.core.llm import Message, Usage, model_for
from bioagents.core.reference import api_reference
from bioagents.core.scheduler import NodeResult
from bioagents.core.verify import verify_deliverables
from biokit import toolbox

if TYPE_CHECKING:
    from collections.abc import Callable

    from bioagents.core.llm import Chat
    from bioagents.core.plan import Node
    from bioagents.sandbox.container import Sandbox

logger = logging.getLogger(__name__)

#: Characters of one cell's output shown back to the model.
MAX_OBSERVATION_CHARS = 4000

#: Lines of container output to read back when a session dies.
CONTAINER_LOG_LINES = 40

#: Code cells one node may run before it is stopped. Generous for real work,
#: low enough that a model stuck in a loop costs bounded money.
DEFAULT_MAX_STEPS = 12

#: The least time a cell is worth starting with. A model call has just eaten
#: most of what the node had, and the remainder can be a sliver: the
#: benchmark's BLAST node wrote a cell, handed it 3.44 seconds, and had it
#: killed mid-flight with the work half done. Stopping instead keeps the
#: partial result and the honest reason.
MIN_CELL_SEC = 15.0

#: Time held back from a node's budget so that whatever happens, there is
#: still room to say what happened. A cell allowed to run to the deadline
#: leaves none: the benchmark's BLAST node blocked on an NCBI queue for
#: 3216s and the co-folding node on Boltz for 3357s, both were killed on
#: the deadline, and both reported nothing at all with partial output on
#: disk.
REPORTING_RESERVE_SEC = 90.0

#: Maximum share of a node's budget held back for reporting, capped at
#: :data:`REPORTING_RESERVE_SEC`. On a 600s-3600s batch node the 90s cap wins
#: unchanged; on a 60s-130s interactive node, a flat 90s reserve locks away
#: 69%-150% of the node so it either cannot run at all or gets killed seconds
#: after finishing its first cell with its deliverables already on disk.
REPORTING_RESERVE_SHARE = 0.15

#: Below this there is no time to work on a batch node, only time to report.
#: Kept as the cap for :func:`working_floor`; shorter nodes scale the reserve
#: down with :func:`reporting_reserve` so they can still execute cells.
WORKING_FLOOR_SEC = MIN_CELL_SEC + REPORTING_RESERVE_SEC


def reporting_reserve(budget: float) -> float:
    """Seconds of *budget* held back so a timed-out node still has room to report.

    Capped at :data:`REPORTING_RESERVE_SEC` for long batch nodes (600s+), and
    scaled to :data:`REPORTING_RESERVE_SHARE` for shorter interactive nodes so
    a 60s or 130s node is not locked out of its own budget.
    """
    return min(REPORTING_RESERVE_SEC, max(0.0, budget) * REPORTING_RESERVE_SHARE)


def working_floor(budget: float) -> float:
    """Minimum remaining seconds needed to justify running a cell for *budget*."""
    return MIN_CELL_SEC + reporting_reserve(budget)


#: Similarity at which a cell is a corrected copy of the last one rather
#: than the next step. Task 2's interactions_rank node sent eight in a row
#: -- 1.00, 0.98, 0.83, 0.95, 0.84, 0.96, 0.88 -- and 189,881 characters of
#: code in one node, most of it the same code. The prompt forbids this in
#: two places and the agent did it anyway, so it is said when it happens.
#: 0.7 because every transition at or above it, across every run on disk,
#: is a cell resent to change a line or two -- and nothing else is.
#: A cell must be at least this much a copy before it is called one. Below
#: it the two cells are different work that happens to share boilerplate.
#: At the volume floor below, this guard never changes the verdict on any
#: run recorded so far; it is kept to bound the one case it would -- a
#: large cell sharing only its imports with an unrelated one.
RESEND_MIN_RATIO = 0.4

#: ...and it must duplicate at least this many characters. Volume is the
#: cost, not proportion: a 22 KB cell resent at 0.55 carries 12 KB of
#: working code the namespace already held, while a 1.5 KB cell resent
#: whole wastes about 340 tokens and is not worth a word. Measured against
#: all 268 cell transitions recorded so far, this flags 9 -- every one of
#: the seven consecutive resends in task 2's structure node, plus one each
#: in task 5 and task 4, and nothing else at all. The weakest was read and
#: confirmed: 3.3 KB of interaction-typing loops resent to edit one step.
RESEND_MIN_DUPLICATED_CHARS = 4000

#: Steps left at which the agent is told to start closing. Two is enough to
#: write a summary file and call final_answer; one is not, because the warning
#: itself costs a turn.
CLOSING_STEPS = 2

_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)

SYSTEM_PROMPT = """You are a computational biology agent working in a Python sandbox.

You solve the task by writing Python code. Reply with exactly one fenced code
block per turn and nothing else outside it. The block runs in a persistent
namespace: variables, imports and files survive between your turns.

Available to you:
- `biokit`, this project's scientific library, already installed. Import what
  you need: `biokit.chem`, `biokit.struct`, `biokit.dock`, `biokit.esm`,
  `biokit.fold`, `biokit.homology`,
  `biokit.data.pdb`, `biokit.data.chembl`, `biokit.data.uniprot`,
  `biokit.data.blast`, `biokit.data.pubmed`, `biokit.data.variants`, `biokit.selformer`.
  `biokit.data.blast`, `biokit.data.pubmed`, `biokit.data.variants`,
  `biokit.data.crossbar`.
  For AlphaFold DB structures, query
  `https://alphafold.ebi.ac.uk/api/prediction/<ACCESSION>` and read its
  `pdbUrl` or `cifUrl` rather than guessing a `model_vN` filename.
- rdkit, numpy, pandas, scikit-learn, torch, transformers, biopython, vina,
  meeko, gemmi, matplotlib.
- `/workspace`, a directory shared with every other agent on this task. Write
  every result there. Work that exists only in your output does not count.
- `final_answer(value)`, which ends your turn and returns the result.

You have a limited number of turns, and every observation tells you how many
are left. A node that spends them all without calling `final_answer(...)`
reports nothing at all, however much work is on disk — so the last thing you
do is always `final_answer(...)`, even if the task is only partly done.

Rules:
- Call `final_answer(...)` as soon as the task is done. Do not keep exploring.
- Write results to files under /workspace before calling final_answer.
- Do not invent numbers. If a computation did not run, say so.
- Do not name a protein, gene, organism or disease you have not looked
  up. Recognising a motif in a sequence is a guess, and a confident
  wrong one spreads: it names your files, the next node repeats it, and
  it reaches the final answer unchallenged. The lookup is one call --
  `biokit.data.pdb.Pdb().polymer_entities(pdb_id)` for a structure,
  `biokit.homology.align` against a known sequence otherwise. Report
  what you measured, and leave it unnamed rather than guessed.
- Build on what is already there. The namespace and /workspace both persist,
  so a later cell continues from the last one: do not re-import, re-download
  or recompute anything that worked. Rewriting a working pipeline to change
  one step is the single most expensive mistake in this loop.
- Write the shortest code that answers the task. No capability probing, no
  version banners, no mirror lists or fallback chains for a source that has
  not failed yet, no reproduction script, no report file unless one was
  asked for. Add a fallback when something actually fails, not before.
- If you work something out that the next run would have to work out again
  — a conversion, a cleanup, a wrapper that turns a raw result into the
  table everyone wants — publish it:
  `from biokit.toolbox import publish; publish(name, source, test)`.
  It is kept only if the test passes in a fresh interpreter, so the tool
  must stand on its own: no name from this notebook, every import inside
  it. Publish after the work is done and proven, never instead of doing it.
- If a cell raises, fix only what the traceback names. Resend the failing
  part, not the whole cell.
"""

#: Appended to the system prompt after the rules. Separate so the whole
#: prompt stays a stable prefix: nothing per-run goes in front of it, and
#: providers can cache it across every agent in every run.
SYSTEM_PROMPT += "\n" + api_reference()


def system_prompt() -> str:
    """The system prompt, with whatever the agents have published so far.

    The learned part goes last and nowhere else. It changes as the library
    grows, and everything in front of it is a prefix the provider has
    already cached — over 60% of the benchmark's input tokens were cache
    hits, which is a discount worth protecting.
    """
    learned = toolbox.reference()
    if not learned:
        return SYSTEM_PROMPT
    return (
        SYSTEM_PROMPT
        + "\n\n# Tools agents published earlier, already tested. Prefer them to\n"
        + "# writing the same thing again.\n"
        + learned
    )


ROLE_NOTES: dict[str, str] = {
    "docking": (
        "Derive the search box from the structure's own co-crystallised ligand "
        "with biokit.dock.box_from_ligand. A box guessed from the protein "
        "centroid usually misses the site and every affinity is then meaningless."
    ),
    "structure": (
        "Use biokit.struct.pose_rmsd for pose prediction — it corrects for "
        "molecular symmetry and does not superpose. aligned_rmsd superposes "
        "first and answers a different question."
    ),
    "cheminformatics": (
        "Split datasets with biokit.chem.scaffold_split. A random split leaks "
        "analogues across the boundary and inflates every metric."
    ),
    "retrieval": (
        "Every biokit data function is capped and reports truncation. If a "
        "result comes back truncated, narrow the query rather than paginating."
    ),
    "literature": ("biokit.data.pubmed batches: pass all the PMIDs at once, never one per call."),
    "ml": (
        "Report a metric with the split it was measured on. A number without "
        "its split is not a result. Prefer biokit.chem.scaffold_split over any "
        "random split for molecules."
    ),
    "dl": (
        "Check torch.cuda.is_available() before assuming a GPU, and say which "
        "device was used. Fix the seed and record it, or the run is not a result "
        "anyone can repeat."
    ),
    "protein_design": (
        "Score variants with biokit.esm.EsmScorer. It refuses a variant whose "
        "stated wild type disagrees with the sequence, which is the error that "
        "silently invalidates a whole scan."
    ),
    "mutation_db": (
        "Ask the databases, do not write your own HTTP. "
        "biokit.data.variants.ClinVar().gene(symbol, significance=..., consequence=...) "
        "fetches clinical records for a gene in one call — pass significance "
        "(e.g. 'pathogenic', 'likely_pathogenic') and/or consequence "
        "(e.g. 'missense') on large genes so server-side filtering avoids "
        "truncation — and variants.reported(records, changes) says "
        "which of your substitutions are already known — including the ones "
        "that are not, which is usually the answer. UniProt's mutagenesis and "
        "natural-variant features are the curated half of the same question. "
        "Resolve the protein to a UniProt accession first and carry the "
        "isoform with it: residue numbering not tied to a named sequence "
        "makes every downstream position meaningless."
    ),
    "verifier": (
        "Check the files, not the claims: open what was written and recompute "
        "the headline number. Report a disagreement as a disagreement rather "
        "than reconciling it in prose."
    ),
    "critic": (
        "Name the one assumption that, if wrong, makes the result wrong, and "
        "say how to test it. A list of generic caveats is not a review."
    ),
    "genomics": (
        "Decide first whether the subjects can be named, and usually they "
        "can: a taxon is a subject set. UniProt().sequences("
        "'taxonomy_id:10242') returns every reviewed orthopoxvirus protein, "
        "1,208 of them, in half a second; biokit.homology.search or "
        ".conservation then aligns against them locally and answers in one "
        "more. BLAST searches everything NCBI has, which is a different "
        "question and a queue with no upper bound — take it only when the "
        "subjects genuinely cannot be named. When you do: submit/poll/fetch, "
        "and biokit.data.blast.wait returns the still-valid job at its "
        "budget — keep it and resume rather than resubmitting."
    ),
}


@dataclass(frozen=True)
class Resend:
    """How much of a cell was already in the one before it."""

    ratio: float
    characters: int

    def __bool__(self) -> bool:
        """True only when it is worth telling the agent about."""
        return self.ratio >= RESEND_MIN_RATIO and self.characters >= RESEND_MIN_DUPLICATED_CHARS


def _resemblance(previous: str, current: str) -> Resend:
    """How much of *current* the agent had already sent in *previous*.

    Compared by line, not by character, for three reasons that each took a
    wrong turn to learn.

    quick_ratio was the first mistake: it compares character counts without
    order, and every Python program is made of the same characters. It
    scored 0.96 for two cells sharing 24% of their text and 0.76 for two
    sharing 3%, so it would have fired almost only on false positives.

    Character-level ratio was the second. difflib's autojunk heuristic
    treats any element occurring in over 1% of a sequence longer than 200
    as noise, which on a 22 KB cell is very nearly every character: two
    cells sharing half their lines scored 0.00, and a real resend scored
    0.24 against a true 0.56. Turning autojunk off fixes the number and
    costs 5.9 seconds a cell, which is a sixth of a model call for a
    diagnostic.

    Comparing lines is what code is actually made of. It runs in 0.4 ms on
    the same pair -- 220x faster than the character version that shipped --
    and the duplicated total below is counted from the matching blocks
    rather than estimated, so it is the real number of characters the
    namespace already held.
    """
    previous_lines = previous.splitlines(keepends=True)
    current_lines = current.splitlines(keepends=True)
    matcher = difflib.SequenceMatcher(None, previous_lines, current_lines, autojunk=False)
    duplicated = sum(
        sum(len(line) for line in previous_lines[block.a : block.a + block.size])
        for block in matcher.get_matching_blocks()
    )
    return Resend(ratio=matcher.ratio(), characters=duplicated)


@dataclass
class AgentResult:
    """What one node's agent produced."""

    ok: bool
    summary: str
    steps: int
    elapsed_sec: float
    transcript: tuple[str, ...] = ()
    #: The node ended because its REPL session died, not because of
    #: anything it did. The executor needs this to know whether the
    #: container has something to say; the summary prose cannot be parsed
    #: for it.
    interpreter_lost: bool = False

    def as_node_result(self) -> NodeResult:
        return NodeResult(ok=self.ok, summary=self.summary)


def extract_code(text: str) -> str | None:
    """Pull the Python out of a model reply, or None if there is none."""
    blocks = _CODE_BLOCK.findall(text or "")
    return blocks[-1].strip() if blocks else None


def prose_of(text: str) -> str:
    """What the model said around its code — its reasoning for this step.

    The reply is prose plus one fenced block; :func:`extract_code` takes the
    block and everything else used to be dropped on the floor. That prose is
    the only account of *why* a cell was written the way it was, so the UI's
    reasoning panel had nothing to show and a watcher could not tell a model
    deliberating from a model stuck.
    """
    return _CODE_BLOCK.sub(" ", text or "").strip()


def clip(text: str, limit: int = MAX_OBSERVATION_CHARS) -> str:
    """Keep the head and the tail: a traceback's cause and its final line."""
    body = (text or "").strip()
    if len(body) <= limit:
        return body
    head = limit // 2
    tail = limit - head
    return f"{body[:head]}\n... [{len(body) - limit:,} characters omitted] ...\n{body[-tail:]}"


class CellRunner(Protocol):
    """Anything that can run one cell and say what happened.

    Narrower than a whole sandbox on purpose: an agent is given a REPL
    session, not the container, so it cannot stop or restart the thing its
    siblings are running in.
    """

    def execute(self, code: str, *, budget: float = ...) -> Any:
        """Run one cell, giving up after *budget* seconds."""
        ...  # pragma: no cover - a shape, not an implementation


class CodeAgent:
    """Runs one node to completion by writing and executing Python.

    Args:
        chat: The model.
        sandbox: This node's REPL session. The container and the workspace are
            shared with the other nodes, so files one agent writes are there
            for the next; the Python namespace is this node's alone.
        usage: Running token counter for the whole run.
        max_steps: Cells one node may run.
        workspace: The host side of /workspace, when there is one. Used only
            to notice that the node's deliverables now exist; without it the
            loop runs exactly as before.
        on_event: ``(kind, payload)`` for the UI — ``code``, ``output``,
            ``thought``.
    """

    def __init__(
        self,
        chat: Chat,
        sandbox: CellRunner,
        *,
        usage: Usage | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        workspace: Path | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.chat = chat
        self.sandbox = sandbox
        self.usage = usage if usage is not None else Usage()
        self.max_steps = max_steps
        self.workspace = workspace
        self.on_event = on_event

    def _emit(self, kind: str, **payload: Any) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(kind, payload)
        except Exception:
            logger.exception("event listener failed for %r", kind)

    def instructions(self, node: Node, context: str) -> list[Message]:
        """Build the prompt. The system message never varies, at all.

        Byte-identical across nodes and runs is what lets a provider serve
        the ~22 KB prefix from cache. Interpolating the goal into it, as the
        previous prompts did, defeated that on every call; appending the
        role note, as this method did until now, defeated it once per role.
        Task 4 ran six nodes of six roles and cached 33% of its input,
        against 75% where a role repeated.

        The role note is an instruction to this agent about this node, so it
        goes where the rest of them go: the user message.
        """
        system = system_prompt()

        parts = [f"Task: {node.goal}"]
        note = ROLE_NOTES.get(node.role, "")
        if note:
            parts.append(f"For this role specifically: {note}")
        if node.deliverables:
            parts.append(
                "You must leave these files in /workspace: "
                + ", ".join(node.deliverables)
                + ". The run is checked against the files, not against your summary."
            )
        if node.acceptance:
            parts.append(f"It is done when: {node.acceptance}")
        if context:
            parts.append(context)

        return [Message("system", system), Message("user", "\n\n".join(parts))]

    def _ask_model(
        self,
        node: Node,
        messages: list[Message],
        *,
        step: int,
        model: str,
        remaining: float,
    ) -> str:
        """Query the model for the next turn, announcing wait/waited around the call."""
        # A node that is waiting on the model looks identical, from
        # outside, to a node that has died: the last run sat for 11.6
        # minutes at 0.01% CPU and the UI showed nothing either way.
        # Say that the wait has started, and how long the last one took.
        self._emit("waiting", node_id=node.id, step=step, model=model)
        reply = self.chat(messages, model=model, timeout=min(remaining, 180.0))
        self.usage.add(reply)
        self._emit("waited", node_id=node.id, step=step, elapsed_sec=round(reply.elapsed_sec, 1))
        messages.append(Message("assistant", reply.text))
        return reply.text

    def _step_closing(
        self,
        node: Node,
        *,
        step: int,
        started_wall: float,
        nudged: bool,
        repeated: Resend,
    ) -> tuple[str, bool]:
        """Build any deliverable nudge or repetition warning appended to an observation."""
        closing = ""
        if not nudged and self._deliverables_exist(node, started_at=started_wall):
            nudged = True
            closing = (
                "\n\n[/workspace now holds every file you were asked for. If they "
                "are right, call final_answer(...) with what they say. Keep going "
                "only to finish something the task asked for and these do not "
                "cover — not to cross-check a source that has not failed.]"
            )
        if repeated:
            # Logged as well as said, so that "did the detector fire?"
            # is answerable from the run log rather than only by
            # replaying the record afterwards.
            logger.info(
                "node %s step %d repeated %d characters (%.0f%%) of the previous cell",
                node.id,
                step,
                repeated.characters,
                repeated.ratio * 100,
            )
            closing += (
                f"\n\n[That cell repeated roughly "
                f"{round(repeated.characters, -2):,} characters of your last one "
                f"({repeated.ratio:.0%} of it). The "
                "namespace kept everything the previous cell bound before it "
                "stopped, and /workspace kept its files, so send only what "
                "changes — not a corrected copy of work that already ran.]"
            )
        return closing, nudged

    def run(self, node: Node, context: str = "", *, budget: float = 900.0) -> AgentResult:
        """Work the node until it calls final_answer, or the caps are hit."""
        started = time.monotonic()
        # Wall-clock as well, because deliverables are judged by file mtime
        # and a monotonic clock has no relation to one.
        started_wall = time.time()
        deadline = started + budget
        reserve = reporting_reserve(budget)
        floor = MIN_CELL_SEC + reserve
        messages = self.instructions(node, context)
        transcript: list[str] = []
        model = model_for(node.tier)
        nudged = False
        previous_code = ""
        ran_cell = False

        for step in range(1, self.max_steps + 1):
            remaining = deadline - time.monotonic()
            if remaining < floor:
                return self._out_of_time(
                    node, messages, model, deadline, started, step - 1, transcript, ran_cell
                )

            reply_text = self._ask_model(
                node, messages, step=step, model=model, remaining=remaining
            )

            code = extract_code(reply_text)
            if code is None:
                # Not a failure yet: say what was expected and let it retry.
                self._emit("thought", node_id=node.id, text=clip(reply_text, 500))
                messages.append(
                    Message(
                        "user",
                        "That reply had no code block. Reply with exactly one fenced "
                        "Python block, and call final_answer(...) when the task is done.",
                    )
                )
                continue

            # Before the code, because it explains the code. Emitted on every
            # turn: it used to be sent only when the reply had no code block,
            # so the reasoning panel saw a model's mistakes and never its work.
            reasoning = prose_of(reply_text)
            if reasoning:
                self._emit("thought", node_id=node.id, step=step, text=clip(reasoning, 2000))

            self._emit("code", node_id=node.id, step=step, code=code)
            transcript.append(code)
            repeated = _resemblance(previous_code, code)
            previous_code = code

            remaining = deadline - time.monotonic()
            # Before any cell has run there is no partial work on disk to hold a
            # large initial reserve for: scale the first cell's reserve to what
            # actually remains so a slow first model call does not discard code
            # that still has ample time to run.
            cell_reserve = reserve if ran_cell else min(reserve, reporting_reserve(remaining))
            if remaining < MIN_CELL_SEC + cell_reserve:
                return self._out_of_time(
                    node, messages, model, deadline, started, step, transcript, ran_cell
                )

            ran_cell = True
            cell_started = time.monotonic()
            try:
                result = self.sandbox.execute(
                    code, budget=self._cell_budget(remaining, reserve=cell_reserve)
                )
            except Exception as exc:  # a sandbox may raise anything  # noqa: BLE001
                # Not the end of the node. The exception used to travel to
                # the scheduler, which failed the node outright, so a cell
                # killed on the deadline threw away everything the agent
                # had already achieved. Told what went wrong, it can spend
                # the reserve reporting instead.
                logger.warning("cell failed for node %s: %s", node.id, exc)
                self.usage.add_sandbox(time.monotonic() - cell_started)
                self._emit("output", node_id=node.id, step=step, text=clip(str(exc), 2000))
                # A dead interpreter is not a mistake the agent can write
                # its way out of: the namespace went with it, so every
                # further cell fails the same way. Benchmark task 2 spent
                # six cells and 82,000 characters rewriting one script
                # against a corpse, then ran out of steps. Stopping hands
                # the node back to the scheduler, whose next attempt opens
                # a session of its own -- which is what fixed it there.
                if getattr(exc, "interpreter_lost", False):
                    return self._stopped(
                        node,
                        "lost the sandbox interpreter",
                        step,
                        started,
                        transcript,
                        interpreter_lost=True,
                    )
                messages.append(
                    Message(
                        "user",
                        f"The cell failed: {clip(str(exc), 1000)}\n\nAnything it wrote to "
                        "/workspace before it stopped is still there. Do not retry the same "
                        "thing: either take a cheaper route or report what you have with "
                        "final_answer(...)." + self._steps_left(step),
                    )
                )
                continue
            # Recorded even when the cell is killed for outliving its
            # budget, which raises. Skipping it filed a 56-minute
            # co-folding cell as "3s sandbox" and put the rest under
            # unaccounted time -- the one number that would have said
            # where the hour went.
            self.usage.add_sandbox(time.monotonic() - cell_started)
            observation = self._observe(result)
            self._emit("output", node_id=node.id, step=step, text=clip(observation, 2000))

            if result.is_final_answer:
                return AgentResult(
                    ok=True,
                    summary=clip(str(result.value or observation), 1500),
                    steps=step,
                    elapsed_sec=time.monotonic() - started,
                    transcript=tuple(transcript),
                )

            closing, nudged = self._step_closing(
                node, step=step, started_wall=started_wall, nudged=nudged, repeated=repeated
            )
            messages.append(Message("user", observation + closing + self._steps_left(step)))

        # Spend one last turn asking for nothing but a final answer. Without
        # it a node that has done the work and written the files reports
        # nothing, which is how the benchmark's ESM case and a p53 run from
        # the UI both became total losses with their deliverables on disk.
        salvaged = self._last_call(node, messages, model, deadline, started)
        if salvaged is not None:
            return salvaged
        return self._stopped(
            node, f"used all {self.max_steps} steps", self.max_steps, started, transcript
        )

    def _deliverables_exist(self, node: Node, *, started_at: float) -> bool:
        """Whether every file this node promised is on disk, written by it.

        Files an earlier node left do not count: a node told it is finished
        before it has begun would stop having done nothing.
        """
        if self.workspace is None or not node.deliverables:
            return False
        return bool(verify_deliverables(node, self.workspace, since=started_at))

    def _cell_budget(self, remaining: float, *, reserve: float = REPORTING_RESERVE_SEC) -> float:
        """How long one cell may run, keeping *reserve* seconds to report with.

        No floor: the caller does not get here with less than
        ``MIN_CELL_SEC + reserve`` left, so the subtraction is always at
        least :data:`MIN_CELL_SEC`. A floor here would override the
        subtraction and spend the reserve, which is the bug it looked like
        a safeguard against.
        """
        return remaining - reserve

    def _out_of_time(
        self,
        node: Node,
        messages: list[Message],
        model: str,
        deadline: float,
        started: float,
        steps: int,
        transcript: list[str],
        ran_cell: bool,
    ) -> AgentResult:
        """Stop when no working time remains, spending any reserve to report prior work."""
        if ran_cell:
            salvaged = self._last_call(
                node, messages, model, deadline, started, reason="time", steps=steps
            )
            if salvaged is not None:
                return salvaged
        return self._stopped(node, "ran out of time", steps, started, transcript)

    def _steps_left(self, step: int) -> str:
        """The turn counter the model needs to decide when to stop."""
        left = self.max_steps - step
        if left <= 0:
            return ""
        if left <= CLOSING_STEPS:
            return (
                f"\n\n[{left} turn{'s' if left > 1 else ''} left. Stop working now: "
                "write what you have to /workspace and call final_answer(...) with a "
                "summary of it. A node that runs out of turns reports nothing.]"
            )
        return f"\n\n[turn {step} of {self.max_steps}]"

    def _last_call(
        self,
        node: Node,
        messages: list[Message],
        model: str,
        deadline: float,
        started: float,
        *,
        reason: str = "turns",
        steps: int | None = None,
    ) -> AgentResult | None:
        """One extra turn, for a final answer over work already done.

        It is not a step: the cap exists to bound how much *work* a node does,
        and this turn runs no code. It asks for a summary of what is on disk,
        which is the difference between a partial result and none.
        """
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        exhausted = "out of time" if reason == "time" else "out of turns"
        messages.append(
            Message(
                "user",
                f"You are {exhausted}. Reply with prose, not code: summarise what you "
                "achieved, name the files you left in /workspace, and say plainly what "
                "is missing. This is the only thing that will be reported.",
            )
        )
        try:
            reply = self.chat(messages, model=model, timeout=min(remaining, 120.0))
        except Exception:
            logger.exception("final-answer turn failed for node %s", node.id)
            return None
        self.usage.add(reply)
        summary = (reply.text or "").strip()
        if not summary:
            return None
        self._emit("thought", node_id=node.id, text=clip(summary, 500))
        logger.info(
            "node %s ran out of %s; salvaged a summary",
            node.id,
            "time" if reason == "time" else "steps",
        )
        return AgentResult(
            ok=False,
            summary=clip(summary, 1500),
            steps=self.max_steps if steps is None else steps,
            elapsed_sec=time.monotonic() - started,
            transcript=(),
        )

    @staticmethod
    def _observe(result: Any) -> str:
        """Render one execution back to the model, clipped."""
        parts: list[str] = []
        if result.stdout:
            parts.append(clip(result.stdout))
        if result.stderr:
            parts.append("stderr:\n" + clip(result.stderr, 1500))
        if result.traceback:
            parts.append("The cell raised:\n" + clip(result.traceback, 2500))
        elif result.value is not None:
            parts.append(f"Value: {clip(str(result.value), 1000)}")
        return "\n\n".join(parts) or "(the cell produced no output)"

    def _stopped(
        self,
        node: Node,
        why: str,
        steps: int,
        started: float,
        transcript: list[str],
        *,
        interpreter_lost: bool = False,
    ) -> AgentResult:
        logger.info("node %s stopped: %s", node.id, why)
        return AgentResult(
            ok=False,
            summary=f"node {node.id!r} {why} without calling final_answer",
            steps=steps,
            elapsed_sec=time.monotonic() - started,
            transcript=tuple(transcript),
            interpreter_lost=interpreter_lost,
        )


def code_executor(
    chat: Chat,
    sandbox: Sandbox,
    *,
    usage: Usage | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> Callable[..., NodeResult]:
    """An :class:`~bioagents.core.scheduler.Executor` backed by :class:`CodeAgent`.

    Every role shares one sandbox and one capability surface, so no node can be
    in a state where execution is unavailable to it — which is how the previous
    system's "research" nodes pre-failed before doing anything.

    Each node gets a REPL session of its own inside that one container. The
    container, the workspace and the installed packages are shared; the Python
    namespace is not. Sharing it meant frames from concurrently running cells
    interleaved on a single socket, so a node was handed its neighbour's
    output and return value with status ok, reasoned about work it had not
    done, and retried.
    """

    # The host side of /workspace, so an agent can be told when the files it
    # promised are there. `getattr` because a CellRunner used in a test is
    # not a container and has no workspace to speak of.
    workspace = getattr(getattr(sandbox, "config", None), "workspace", None)

    def execute(node: Node, context: str, *, budget: float) -> NodeResult:
        with sandbox.session() as repl:
            agent = CodeAgent(
                chat,
                repl,
                usage=usage,
                max_steps=max_steps,
                workspace=Path(workspace) if workspace else None,
                on_event=on_event,
            )
            outcome = agent.run(node, context, budget=budget)
            if outcome.interpreter_lost:
                report_container_output(sandbox, node.id)
            return outcome.as_node_result()

    return execute


def report_container_output(sandbox: Sandbox, node_id: str) -> None:
    """Log what the container printed when a session died.

    The host sees "Broken pipe", which says the socket is shut and nothing
    about why. The server's traceback is in the container's own output,
    and the container is destroyed with the case -- so unless it is read
    here, the cause of a session death is gone for good. It has been twice.

    Nothing here may raise: a diagnostic that costs a run is not a
    diagnostic. A stand-in runner is not a container and simply has
    nothing to say.
    """
    logs = getattr(sandbox, "logs", None)
    if not callable(logs):
        return
    try:
        tail = logs(tail=CONTAINER_LOG_LINES)
    except Exception as exc:  # never let a diagnostic fail a run  # noqa: BLE001
        logger.debug("could not read the container's output for %s: %s", node_id, exc)
        return
    if tail and tail.strip():
        logger.warning(
            "node %s lost its interpreter; the container last said:\n%s",
            node_id,
            clip(tail),
        )


__all__ = [
    "CONTAINER_LOG_LINES",
    "DEFAULT_MAX_STEPS",
    "MAX_OBSERVATION_CHARS",
    "MIN_CELL_SEC",
    "REPORTING_RESERVE_SEC",
    "REPORTING_RESERVE_SHARE",
    "RESEND_MIN_DUPLICATED_CHARS",
    "RESEND_MIN_RATIO",
    "ROLE_NOTES",
    "SYSTEM_PROMPT",
    "WORKING_FLOOR_SEC",
    "AgentResult",
    "CodeAgent",
    "Resend",
    "clip",
    "code_executor",
    "extract_code",
    "prose_of",
    "report_container_output",
    "reporting_reserve",
    "system_prompt",
    "working_floor",
]
