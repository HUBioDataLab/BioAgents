"""A deterministic model that plays every part a provider plays in a run.

The end-to-end tests need the whole pipeline -- planner, scheduler, a real
sandbox, verifier, synthesizer -- and nothing about it that varies between
runs or costs money. So the model is replaced, and nothing else is: this
answers the planner with a plan, each node's agent with Python that really
runs in the container, and the synthesizer with an answer built from what it
was actually shown.

It recognises who is asking the way a provider would, from the prompt:

- the planner's system prompt,
- the synthesizer's system prompt,
- otherwise a code agent, identified by the ``Task: <goal>`` line its prompt
  opens with, and the turn by how many replies it has already given.

Every call is recorded, so a test can assert what the model was *shown* --
that a downstream node saw its upstream's finding, that a retry saw why the
last attempt failed -- which is the part of a run no file on disk records.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from bioagents.core.llm import Message, Reply

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

PLANNER_MARK = "You plan computational biology work"
SYNTHESIZER_MARK = "You write the final answer"

#: How long a gated turn waits to be released before carrying on anyway. A
#: gate that is never opened must not hang the suite; the test that forgot to
#: open it fails on its own assertions instead.
GATE_TIMEOUT_SEC = 30.0

CallKind = Literal["plan", "code", "answer"]


class ScriptError(AssertionError):
    """The pipeline asked the script something it has no line for."""


@dataclass(frozen=True)
class Call:
    """One request the pipeline made of the model."""

    kind: CallKind
    messages: tuple[Message, ...]
    model: str
    #: The node a code call belongs to; empty for the planner and synthesizer.
    node_id: str = ""
    #: 1-based turn within that node's conversation.
    turn: int = 0

    @property
    def prompt(self) -> str:
        """Everything the model was shown apart from the fixed system prompt."""
        return "\n\n".join(m.content for m in self.messages if m.role != "system")

    @property
    def first_user_message(self) -> str:
        return next(m.content for m in self.messages if m.role == "user")


def code_reply(source: str) -> str:
    """A reply the agent loop accepts: one fenced Python block."""
    return f"```python\n{source.strip()}\n```"


def honest_answer(digest: str) -> str:
    """The synthesizer's part: report what the findings say, and what failed.

    Built from the prompt rather than fixed, so the answer a test reads is
    the one the pipeline's own evidence supports. A run whose synthesizer
    was never told about a failure gets an answer that does not mention one.
    """
    findings = [line[2:] for line in digest.splitlines() if line.startswith("- [")]
    failed = re.search(r"These steps did not complete: (.+?)\. Say so\.", digest)
    lines = []
    if failed:
        lines.append(f"Incomplete run: {failed.group(1)} did not complete.")
    lines.extend(findings or ["Nothing was established."])
    return "\n".join(lines)


@dataclass
class Scenario:
    """What the model says in one kind of run.

    Attributes:
        name: For the test id.
        plan: The planner's JSON, as a dict.
        scripts: Per node id, the code for each turn. A node asked for more
            turns than it has gets its last line again.
        answer: Builds the synthesizer's reply from the prompt it was given.
        plan_error: Raised from the planner call instead of answering, to
            stand in for a provider that is down.
        gates: Per node id, an event the node's first turn waits on. Lets a
            test hold a node mid-run -- to steer it, say -- without a sleep.
    """

    name: str
    plan: Mapping[str, Any]
    scripts: Mapping[str, Sequence[str]] = field(default_factory=dict)
    answer: Callable[[str], str] = honest_answer
    plan_error: Exception | None = None
    gates: Mapping[str, threading.Event] = field(default_factory=dict)

    def node_for_goal(self, goal: str) -> str:
        for node in self.plan["nodes"]:
            if node["goal"] == goal:
                return str(node["id"])
        raise ScriptError(f"no node in scenario {self.name!r} has the goal {goal!r}")


class ScriptedModel:
    """A :class:`~bioagents.core.llm.Chat` that follows a :class:`Scenario`.

    Thread-safe: the scheduler runs nodes in parallel, and each of them calls
    the model from its own thread.
    """

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario
        self._calls: list[Call] = []
        self._lock = threading.Lock()

    # -- the Chat protocol ---------------------------------------------

    def __call__(self, messages: Sequence[Message], *, model: str, timeout: float = 180.0) -> Reply:
        system = messages[0].content if messages and messages[0].role == "system" else ""
        if PLANNER_MARK in system:
            call = Call(kind="plan", messages=tuple(messages), model=model)
            self._record(call)
            if self.scenario.plan_error is not None:
                raise self.scenario.plan_error
            text = json.dumps(self.scenario.plan)
        elif SYNTHESIZER_MARK in system:
            call = Call(kind="answer", messages=tuple(messages), model=model)
            self._record(call)
            text = self.scenario.answer(call.first_user_message)
        else:
            text = self._code_turn(messages, model)
        # The model name is echoed, not invented: the run prices every call
        # by it, and a name no catalogue knows would send the pricer to the
        # network for an answer.
        return Reply(text=text, model=model, prompt_tokens=100, completion_tokens=20)

    def _code_turn(self, messages: Sequence[Message], model: str) -> str:
        opening = next((m.content for m in messages if m.role == "user"), "")
        match = re.match(r"Task: (.+?)(?:\n\n|$)", opening, re.DOTALL)
        if match is None:
            raise ScriptError(f"a code agent's prompt did not open with its task: {opening[:200]}")
        node_id = self.scenario.node_for_goal(match.group(1).strip())
        turn = 1 + sum(1 for m in messages if m.role == "assistant")
        self._record(
            Call(kind="code", messages=tuple(messages), model=model, node_id=node_id, turn=turn)
        )
        gate = self.scenario.gates.get(node_id)
        if gate is not None and turn == 1:
            gate.wait(GATE_TIMEOUT_SEC)
        script = self.scenario.scripts.get(node_id)
        if not script:
            raise ScriptError(f"scenario {self.scenario.name!r} has no code for node {node_id!r}")
        return code_reply(script[min(turn, len(script)) - 1])

    def _record(self, call: Call) -> None:
        with self._lock:
            self._calls.append(call)

    # -- reading back --------------------------------------------------

    @property
    def calls(self) -> tuple[Call, ...]:
        with self._lock:
            return tuple(self._calls)

    def calls_of(self, kind: CallKind) -> tuple[Call, ...]:
        return tuple(call for call in self.calls if call.kind == kind)

    def code_calls(self, node_id: str) -> tuple[Call, ...]:
        """Every turn a node's agent took, across all its attempts, in order."""
        return tuple(call for call in self.calls_of("code") if call.node_id == node_id)

    def attempts(self, node_id: str) -> tuple[tuple[Call, ...], ...]:
        """A node's turns grouped by attempt: a new attempt restarts at turn 1."""
        grouped: list[list[Call]] = []
        for call in self.code_calls(node_id):
            if call.turn == 1 or not grouped:
                grouped.append([])
            grouped[-1].append(call)
        return tuple(tuple(group) for group in grouped)


# -- the code the agents "write" ------------------------------------------

#: A real open reading frame, so what the sandbox computes is a fact about a
#: sequence rather than a number the script made up.
SEQUENCE = "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG"
PEPTIDE = "MAIVMGRWKGAR"
WINDOW = 10

GC_CODE = f"""
import json
from pathlib import Path
from Bio.Seq import Seq
from Bio.SeqUtils import gc_fraction

seq = Seq("{SEQUENCE}")
gc = round(gc_fraction(seq), 4)
protein = str(seq.translate(to_stop=True))
Path("/workspace/gc_content.json").write_text(
    json.dumps({{"length": len(seq), "gc_fraction": gc, "protein": protein}})
)
print(f"gc_fraction={{gc}} protein={{protein}}")
final_answer(f"GC fraction of the {{len(seq)}} bp ORF is {{gc}}; it encodes {{protein}}.")
"""

PEPTIDE_CODE = f"""
import json
from pathlib import Path
from Bio.SeqUtils.ProtParam import ProteinAnalysis

analysis = ProteinAnalysis("{PEPTIDE}")
weight = round(analysis.molecular_weight(), 2)
Path("/workspace/peptide.json").write_text(
    json.dumps({{"peptide": "{PEPTIDE}", "molecular_weight": weight}})
)
final_answer(f"Peptide {PEPTIDE} weighs {{weight}} Da.")
"""

WINDOWS_CODE = f"""
import json
import numpy as np
from pathlib import Path

record = json.loads(Path("/workspace/gc_content.json").read_text())
seq = np.frombuffer(b"{SEQUENCE}", dtype="S1")
is_gc = np.isin(seq, [b"G", b"C"]).astype(float)
windows = np.convolve(is_gc, np.ones({WINDOW}) / {WINDOW}, mode="valid")
rows = ["start,gc"] + [f"{{i}},{{v:.2f}}" for i, v in enumerate(windows)]
Path("/workspace/gc_windows.csv").write_text("\\n".join(rows) + "\\n")
final_answer(
    f"{{len(windows)}} windows of {WINDOW} bp; peak GC {{windows.max():.2f}} "
    f"against a whole-ORF {{record['gc_fraction']}}."
)
"""


def happy_path() -> Scenario:
    """Three nodes, two independent and one that reads the other's file."""
    return Scenario(
        name="happy",
        plan={
            "goal": "Characterise a short ORF and a peptide",
            "nodes": [
                {
                    "id": "gc_content",
                    "role": "coder",
                    "goal": "Compute the GC fraction and translation of the ORF.",
                    "inputs": [],
                    "deliverables": ["gc_content.json"],
                    "acceptance": "gc_content.json holds gc_fraction",
                    "budget_sec": 120,
                },
                {
                    "id": "peptide_weight",
                    "role": "cheminformatics",
                    "goal": "Compute the molecular weight of the peptide.",
                    "inputs": [],
                    "deliverables": ["peptide.json"],
                    "acceptance": "peptide.json holds molecular_weight",
                    "budget_sec": 120,
                },
                {
                    "id": "gc_windows",
                    "role": "coder",
                    "goal": "Compute a sliding-window GC profile from gc_content.json.",
                    "inputs": ["gc_content.json"],
                    "deliverables": ["gc_windows.csv"],
                    "acceptance": "one row per window",
                    "budget_sec": 120,
                },
            ],
        },
        scripts={
            "gc_content": [GC_CODE],
            "peptide_weight": [PEPTIDE_CODE],
            "gc_windows": [WINDOWS_CODE],
        },
    )


BROKEN_CELL = """
import json
from pathlib import Path
from Bio.SeqUtils import gc_fraction

counts = {"G": 0, "C": 0}
print(counts["T"])
"""

FIXED_CELL = f"""
counts = {{base: "{SEQUENCE}".count(base) for base in "ACGT"}}
Path("/workspace/base_counts.json").write_text(json.dumps(counts))
final_answer(f"Base counts: {{counts}}")
"""


def corrected_cell() -> Scenario:
    """One node whose first cell raises and whose second fixes only that."""
    return Scenario(
        name="corrected",
        plan={
            "goal": "Count the bases of the ORF",
            "nodes": [
                {
                    "id": "base_counts",
                    "role": "coder",
                    "goal": "Count each base in the ORF and save the counts.",
                    "deliverables": ["base_counts.json"],
                    "budget_sec": 120,
                }
            ],
        },
        scripts={"base_counts": [BROKEN_CELL, FIXED_CELL]},
    )


CLAIMS_WITHOUT_WORK = """
print("scored 12 variants")
final_answer("All 12 variants scored; see variant_scores.csv.")
"""

RANK_CODE = """
final_answer("ranked")
"""


def missing_deliverable() -> Scenario:
    """A node that claims success and never writes its file, every attempt.

    The run must not believe it: the verifier fails the node on the
    workspace, the node is retried once with the reason, fails again, and
    the node that needed its file is skipped rather than run on nothing.
    """
    return Scenario(
        name="missing",
        plan={
            "goal": "Score and rank variants",
            "nodes": [
                {
                    "id": "score_variants",
                    "role": "protein_design",
                    "goal": "Score the twelve variants and save variant_scores.csv.",
                    "deliverables": ["variant_scores.csv"],
                    "budget_sec": 120,
                    "max_attempts": 2,
                },
                {
                    "id": "rank_variants",
                    "role": "coder",
                    "goal": "Rank the variants in variant_scores.csv.",
                    "inputs": ["variant_scores.csv"],
                    "deliverables": ["ranking.csv"],
                    "budget_sec": 120,
                },
            ],
        },
        scripts={"score_variants": [CLAIMS_WITHOUT_WORK], "rank_variants": [RANK_CODE]},
    )


class ProviderDown(RuntimeError):
    """What a provider outage looks like from inside a run."""


def provider_down() -> Scenario:
    """The planner call itself fails, so the run cannot even begin."""
    return Scenario(
        name="provider_down",
        plan={"nodes": []},
        plan_error=ProviderDown("the model provider is unavailable (HTTP 503)"),
    )


def steerable() -> Scenario:
    """The happy plan, with its first node held until the test lets it go.

    While ``gc_content`` is held, nothing downstream of it has started, so a
    steer sent then must reach ``gc_windows``'s prompt.
    """
    scenario = happy_path()
    scenario.name = "steerable"
    scenario.gates = {"gc_content": threading.Event()}
    return scenario


SCENARIOS: dict[str, Callable[[], Scenario]] = {
    "happy": happy_path,
    "corrected": corrected_cell,
    "missing": missing_deliverable,
    "provider_down": provider_down,
    "steerable": steerable,
}


__all__ = [
    "PEPTIDE",
    "SCENARIOS",
    "SEQUENCE",
    "WINDOW",
    "Call",
    "ProviderDown",
    "Scenario",
    "ScriptError",
    "ScriptedModel",
    "code_reply",
    "corrected_cell",
    "happy_path",
    "honest_answer",
    "missing_deliverable",
    "provider_down",
    "steerable",
]
