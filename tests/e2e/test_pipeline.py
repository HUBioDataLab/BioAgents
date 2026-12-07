"""The whole pipeline, run for real, with only the model scripted.

``run_task`` plans, schedules, executes in a Docker sandbox, verifies against
the workspace and synthesizes. Each of those has unit tests with the others
stubbed; none of them catches a seam -- a context that never reaches the
next node's prompt, a verifier that looks in the wrong directory, a container
left running after a failure. These do, because nothing here is stubbed but
the provider, and the code the "model" writes really runs in the image.
"""

from __future__ import annotations

import csv
import json
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pytest
from Bio.Seq import Seq
from Bio.SeqUtils import gc_fraction
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from conftest import containers_mounting
from scripted_model import PEPTIDE, SCENARIOS, SEQUENCE, WINDOW, ScriptedModel

from bioagents.core.run import RunConfig, RunResult, run_task

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.e2e, pytest.mark.timeout(300)]

#: The run's wall-clock budget. Generous for three tiny nodes, and short
#: enough that a hang fails the test rather than the CI job.
RUN_BUDGET_SEC = 900.0


@dataclass
class Observed:
    """One finished run and everything that could be watched from outside it."""

    result: RunResult
    model: ScriptedModel
    events: list[tuple[str, dict[str, Any]]]
    workspace: Path
    #: Containers mounting the workspace at each node's start.
    containers_seen: list[int] = field(default_factory=list)

    def kinds(self) -> list[str]:
        return [kind for kind, _ in self.events]

    def index(self, kind: str, node_id: str | None = None) -> int:
        for position, (seen, payload) in enumerate(self.events):
            if seen == kind and (node_id is None or payload.get("node_id") == node_id):
                return position
        raise AssertionError(f"no {kind!r} event for {node_id!r} in {self.kinds()}")

    def outcome(self, node_id: str) -> dict[str, Any]:
        outcomes = self.result.report.to_dict()["outcomes"]
        return next(o for o in outcomes if o["node_id"] == node_id)


@pytest.fixture
def run_scenario(sandbox_image: str, tmp_path: Path) -> Any:
    """Run a named scenario end to end and hand back what happened.

    Every run is also checked for the one leak a user would only find with
    ``docker ps``: a container still holding the workspace after the run.
    """

    def run(name: str) -> Observed:
        model = ScriptedModel(SCENARIOS[name]())
        workspace = tmp_path / "workspace"
        events: list[tuple[str, dict[str, Any]]] = []
        seen: list[int] = []
        lock = threading.Lock()

        def on_event(kind: str, payload: dict[str, Any]) -> None:
            if kind == "node_started":
                seen.append(len(containers_mounting(workspace)))
            with lock:
                events.append((kind, payload))

        result = run_task(
            "Characterise this ORF",
            RunConfig(workspace=workspace, image=sandbox_image, budget_sec=RUN_BUDGET_SEC),
            chat=model,
            on_event=on_event,
        )
        assert containers_mounting(workspace) == [], "the run left its container behind"
        return Observed(result, model, events, workspace, seen)

    return run


def test_a_planned_run_leaves_correct_results_in_the_workspace(run_scenario: Any) -> None:
    """The files a user downloads hold what the science says, not what the model said."""
    # Act
    seen = run_scenario("happy")

    # Assert
    assert seen.result.ok, seen.result.report.summary()
    record = json.loads((seen.workspace / "gc_content.json").read_text())
    assert record["gc_fraction"] == round(gc_fraction(Seq(SEQUENCE)), 4)
    assert record["protein"] == str(Seq(SEQUENCE).translate(to_stop=True))
    peptide = json.loads((seen.workspace / "peptide.json").read_text())
    assert peptide["molecular_weight"] == round(ProteinAnalysis(PEPTIDE).molecular_weight(), 2)
    with (seen.workspace / "gc_windows.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(SEQUENCE) - WINDOW + 1
    assert all(0.0 <= float(row["gc"]) <= 1.0 for row in rows)


def test_the_answer_reports_what_the_nodes_established(run_scenario: Any) -> None:
    """The synthesizer is shown every node's finding, and the answer carries them."""
    # Act
    seen = run_scenario("happy")

    # Assert
    gc = round(gc_fraction(Seq(SEQUENCE)), 4)
    assert f"GC fraction of the {len(SEQUENCE)} bp ORF is {gc}" in seen.result.answer
    assert f"Peptide {PEPTIDE} weighs" in seen.result.answer
    assert "Incomplete run" not in seen.result.answer
    (synthesis,) = seen.model.calls_of("answer")
    assert "gc_windows.csv" in synthesis.prompt


def test_a_downstream_node_is_shown_what_its_upstream_established(run_scenario: Any) -> None:
    """gc_windows reads gc_content's file; its prompt must say what is in it.

    Without the context a downstream agent spends its first cell listing the
    workspace -- a model call and a sandbox round trip, on every node.
    """
    # Act
    seen = run_scenario("happy")

    # Assert
    (first_turn,) = seen.model.code_calls("gc_windows")
    gc = round(gc_fraction(Seq(SEQUENCE)), 4)
    assert f"GC fraction of the {len(SEQUENCE)} bp ORF is {gc}" in first_turn.prompt
    assert "gc_content.json" in first_turn.prompt
    # Context is scoped: an independent node is not shown its neighbour's work.
    (peptide_turn,) = seen.model.code_calls("peptide_weight")
    assert "GC fraction" not in peptide_turn.prompt


def test_events_arrive_in_the_order_a_user_watches_them(run_scenario: Any) -> None:
    """The UI is driven by these events; out of order, it shows a lie."""
    # Act
    seen = run_scenario("happy")

    # Assert
    kinds = seen.kinds()
    assert kinds[0] == "plan_ready"
    assert kinds[1] == "run_started"
    assert kinds[-2:] == ["run_finished", "answer"]
    for node_id in ("gc_content", "peptide_weight", "gc_windows"):
        assert seen.index("node_started", node_id) < seen.index("code", node_id)
        assert seen.index("code", node_id) < seen.index("output", node_id)
        assert seen.index("output", node_id) < seen.index("node_finished", node_id)
    # The dependency is honoured: the reader starts only after its writer finished.
    assert seen.index("node_finished", "gc_content") < seen.index("node_started", "gc_windows")
    # ...and the independent nodes did not wait for each other.
    assert seen.index("node_started", "peptide_weight") < seen.index("node_finished", "gc_content")
    assert "node_failed" not in kinds
    assert "node_retry" not in kinds


def test_every_node_runs_in_the_one_shared_container(run_scenario: Any) -> None:
    """One sandbox per run: a container per node would pay startup per node."""
    # Act
    seen = run_scenario("happy")

    # Assert
    assert seen.containers_seen == [1, 1, 1]


def test_a_cell_that_raises_is_corrected_in_the_same_attempt(run_scenario: Any) -> None:
    """A traceback goes back to the model, and the fix runs in the same namespace."""
    # Act
    seen = run_scenario("corrected")

    # Assert
    assert seen.result.ok, seen.result.report.summary()
    assert seen.outcome("base_counts")["attempts"] == 1
    first, second = seen.model.code_calls("base_counts")
    assert "KeyError" not in first.prompt
    assert "KeyError: 'T'" in second.prompt
    failing_output = next(
        payload["text"]
        for kind, payload in seen.events
        if kind == "output" and payload["step"] == 1
    )
    assert "KeyError" in failing_output
    counts = json.loads((seen.workspace / "base_counts.json").read_text())
    assert counts == {base: SEQUENCE.count(base) for base in "ACGT"}


def test_a_node_that_never_writes_its_deliverable_fails_honestly(run_scenario: Any) -> None:
    """Claiming success in prose is not success: the workspace is the judge.

    The node says it scored every variant and writes nothing. It must be
    retried once with the reason, fail, take its dependant down with it
    unrun, and the answer must say so -- not report the claim as a result.
    """
    # Act
    seen = run_scenario("missing")

    # Assert -- the report
    assert not seen.result.ok
    failed = seen.outcome("score_variants")
    assert failed["status"] == "failed"
    assert failed["attempts"] == 2
    assert "variant_scores.csv" in failed["detail"]
    assert seen.outcome("rank_variants")["status"] == "skipped"
    assert not (seen.workspace / "variant_scores.csv").exists()

    # Assert -- the retry was told why
    first_attempt, second_attempt = seen.model.attempts("score_variants")
    assert "variant_scores.csv" in second_attempt[0].prompt
    assert "FAILED" in second_attempt[0].prompt
    assert "FAILED" not in first_attempt[0].prompt
    # One retry happened, so one is announced -- not one per failed attempt.
    assert [kind for kind in seen.kinds() if kind == "node_retry"] == ["node_retry"]
    assert seen.model.code_calls("rank_variants") == ()

    # Assert -- the answer does not dress the failure up
    assert "Incomplete run" in seen.result.answer
    assert "score_variants" in seen.result.answer
    assert "rank_variants" in seen.result.answer
