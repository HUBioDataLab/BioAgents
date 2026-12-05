"""Tests for the deterministic scheduler.

The parallelism test is the headline: independent nodes must run at the same
time. The supervisor this replaces was an LLM that returned one next step, so
four independent lookups cost four sequential strong-model round trips.

The rest guard the failure paths the benchmark actually hit — a node started
with no budget left, a failure that silently took its dependents down with it,
and a retry that could not see why the last attempt failed.
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any

import pytest

from bioagents.core.blackboard import Blackboard
from bioagents.core.plan import Node, TaskGraph
from bioagents.core.scheduler import NodeResult, ProducedFile, Scheduler
from bioagents.core.verify import deliverables_verifier

if TYPE_CHECKING:
    from pathlib import Path

_DIAMOND = TaskGraph.from_dict(
    {
        "goal": "dock the actives",
        "nodes": [
            {"id": "structure", "role": "retrieval", "goal": "fetch", "budget_sec": 60},
            {"id": "actives", "role": "retrieval", "goal": "fetch", "budget_sec": 60},
            {
                "id": "dock",
                "role": "docking",
                "goal": "dock",
                "depends_on": ["structure", "actives"],
                "budget_sec": 60,
            },
            {
                "id": "report",
                "role": "reporter",
                "goal": "write",
                "depends_on": ["dock"],
                "budget_sec": 60,
            },
        ],
    }
)


class _Recorder:
    """An executor that records call order and can be told to fail."""

    def __init__(self, fail: set[str] | None = None, delay: float = 0.0) -> None:
        self.fail = fail or set()
        self.delay = delay
        self.calls: list[str] = []
        self.contexts: dict[str, list[str]] = {}
        self.overlap = 0
        self._active = 0
        self._lock = threading.Lock()

    def __call__(self, node: Node, context: str, *, budget: float) -> NodeResult:
        with self._lock:
            self.calls.append(node.id)
            self.contexts.setdefault(node.id, []).append(context)
            self._active += 1
            self.overlap = max(self.overlap, self._active)
        try:
            if self.delay:
                time.sleep(self.delay)
            if node.id in self.fail:
                return NodeResult(ok=False, summary=f"{node.id} blew up")
            return NodeResult(ok=True, summary=f"{node.id} produced a result")
        finally:
            with self._lock:
                self._active -= 1


# -- the happy path -----------------------------------------------------


def test_every_node_runs_and_the_run_is_reported_ok() -> None:
    # Act
    report = Scheduler(_DIAMOND, _Recorder()).run()

    # Assert
    assert report.ok
    assert set(report.completed) == {"structure", "actives", "dock", "report"}


def test_dependencies_run_before_dependents() -> None:
    recorder = _Recorder()
    Scheduler(_DIAMOND, recorder).run()
    assert recorder.calls.index("dock") > recorder.calls.index("structure")
    assert recorder.calls.index("report") > recorder.calls.index("dock")


def test_independent_nodes_run_at_the_same_time() -> None:
    # The whole point. One-next-step supervision cannot do this.
    recorder = _Recorder(delay=0.2)
    Scheduler(_DIAMOND, recorder, max_workers=4).run()
    assert recorder.overlap >= 2


def test_a_wide_plan_finishes_in_about_one_node_time() -> None:
    # Arrange: eight independent nodes, each sleeping 0.2s.
    graph = TaskGraph(
        nodes=tuple(Node(id=f"n{i}", role="retrieval", goal="x", budget_sec=30) for i in range(8))
    )

    # Act
    started = time.monotonic()
    Scheduler(graph, _Recorder(delay=0.2), max_workers=8).run()
    elapsed = time.monotonic() - started

    # Assert — serially this is 1.6s.
    assert elapsed < 1.0


def test_a_single_node_plan_dispatches_immediately() -> None:
    graph = TaskGraph(nodes=(Node(id="main", role="coder", goal="do it"),))
    recorder = _Recorder()
    assert Scheduler(graph, recorder).run().ok
    assert recorder.calls == ["main"]


def test_the_summary_counts_what_happened() -> None:
    assert "4/4 nodes completed" in Scheduler(_DIAMOND, _Recorder()).run().summary()


# -- failures -----------------------------------------------------------


def test_a_failing_node_is_reported_failed() -> None:
    report = Scheduler(_DIAMOND, _Recorder(fail={"structure"})).run()
    assert report.failed == ("structure",)
    assert not report.ok


def test_a_failure_skips_what_it_made_impossible() -> None:
    # Running them anyway is pure cost, and their output would be nonsense.
    report = Scheduler(_DIAMOND, _Recorder(fail={"structure"})).run()
    assert set(report.skipped) == {"dock", "report"}


def test_a_failure_does_not_stop_its_independent_siblings() -> None:
    report = Scheduler(_DIAMOND, _Recorder(fail={"structure"})).run()
    assert "actives" in report.completed


def test_a_skipped_node_says_what_blocked_it() -> None:
    report = Scheduler(_DIAMOND, _Recorder(fail={"dock"})).run()
    blocked = next(o for o in report.outcomes if o.node_id == "report")
    assert "blocked by dock" in blocked.detail


def test_an_executor_that_raises_is_a_failure_not_a_crash() -> None:
    # Arrange
    def explode(node: Node, context: str, *, budget: float) -> NodeResult:
        raise RuntimeError("the container died")

    # Act
    report = Scheduler(_DIAMOND, explode).run()

    # Assert
    assert "the container died" in report.outcomes[0].detail


# -- retries ------------------------------------------------------------


def test_a_node_is_retried_up_to_its_own_budget() -> None:
    # Arrange: counted attempts replace the pattern-matching loop guard that
    # used to fire on legitimate polling.
    graph = TaskGraph(
        nodes=(Node(id="flaky", role="coder", goal="x", max_attempts=3, budget_sec=30),)
    )
    recorder = _Recorder(fail={"flaky"})

    # Act
    report = Scheduler(graph, recorder).run()

    # Assert
    assert recorder.calls == ["flaky"] * 3
    assert report.outcomes[0].attempts == 3


def test_a_retry_can_see_why_the_last_attempt_failed() -> None:
    # Arrange
    graph = TaskGraph(
        nodes=(
            Node(id="first", role="retrieval", goal="x", budget_sec=30),
            Node(
                id="second",
                role="coder",
                goal="y",
                depends_on=("first",),
                max_attempts=2,
                budget_sec=30,
            ),
        )
    )
    recorder = _Recorder(fail={"second"})

    # Act
    Scheduler(graph, recorder).run()

    # Assert — the second attempt's context carries the first's failure.
    assert "second blew up" in recorder.contexts["second"][1]


def test_a_node_that_succeeds_is_not_retried() -> None:
    recorder = _Recorder()
    Scheduler(_DIAMOND, recorder).run()
    assert recorder.calls.count("dock") == 1


# -- budgets ------------------------------------------------------------


def test_a_node_that_cannot_be_funded_is_never_started() -> None:
    # Starting a container with no budget left is pure cost; the old tree did.
    recorder = _Recorder()
    report = Scheduler(_DIAMOND, recorder, budget_sec=30.0).run()

    assert recorder.calls == []
    assert report.budget_exhausted is True


def test_the_unfunded_node_says_what_it_needed() -> None:
    report = Scheduler(_DIAMOND, _Recorder(), budget_sec=30.0).run()
    assert "needs 60s" in report.outcomes[0].detail


def test_budget_is_consumed_as_the_run_proceeds() -> None:
    # Arrange: a clock the test advances, so this is deterministic.
    ticks = iter([0.0] + [float(i) * 50 for i in range(1, 60)])
    recorder = _Recorder()

    # Act
    report = Scheduler(
        _DIAMOND, recorder, budget_sec=120.0, max_workers=1, clock=lambda: next(ticks)
    ).run()

    # Assert — the later nodes run out of room.
    assert report.budget_exhausted is True
    assert len(recorder.calls) < 4


def test_a_nonsense_budget_is_refused() -> None:
    with pytest.raises(ValueError, match="budget_sec must be positive"):
        Scheduler(_DIAMOND, _Recorder(), budget_sec=0.0)


def test_a_nonsense_worker_count_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        Scheduler(_DIAMOND, _Recorder(), max_workers=0)


# -- verification -------------------------------------------------------


def test_a_node_that_promised_a_file_and_wrote_none_fails(tmp_path: Path) -> None:
    # The benchmark's most expensive failure: success declared in prose.
    graph = TaskGraph(
        nodes=(
            Node(
                id="dock",
                role="docking",
                goal="dock",
                deliverables=("*.pdbqt",),
                max_attempts=1,
                budget_sec=30,
            ),
        )
    )

    report = Scheduler(graph, _Recorder(), verifier=deliverables_verifier(tmp_path)).run()

    assert report.failed == ("dock",)
    assert "produced nothing matching" in report.outcomes[0].detail


def test_a_node_that_wrote_its_file_passes(tmp_path: Path) -> None:
    # Arrange
    graph = TaskGraph(
        nodes=(
            Node(
                id="dock",
                role="docking",
                goal="dock",
                deliverables=("*.pdbqt",),
                budget_sec=30,
            ),
        )
    )

    def writer(node: Node, context: str, *, budget: float) -> NodeResult:
        (tmp_path / "poses.pdbqt").write_text("ATOM\n", encoding="utf-8")
        return NodeResult(ok=True, summary="docked")

    # Act / Assert
    assert Scheduler(graph, writer, verifier=deliverables_verifier(tmp_path)).run().ok


def test_a_failed_verification_is_retried_with_the_reason(tmp_path: Path) -> None:
    # Arrange
    graph = TaskGraph(
        nodes=(
            Node(
                id="dock",
                role="docking",
                goal="dock",
                deliverables=("ranking.csv",),
                max_attempts=2,
                budget_sec=30,
            ),
        )
    )
    recorder = _Recorder()

    # Act
    Scheduler(graph, recorder, verifier=deliverables_verifier(tmp_path)).run()

    # Assert
    assert recorder.calls == ["dock", "dock"]
    assert "ranking.csv" in recorder.contexts["dock"][1]


# -- events -------------------------------------------------------------


def test_events_cover_the_whole_run() -> None:
    # The UI sees progress without the scheduler knowing about the UI.
    events: list[tuple[str, dict[str, Any]]] = []
    Scheduler(_DIAMOND, _Recorder(), on_event=lambda k, p: events.append((k, p))).run()

    kinds = [kind for kind, _ in events]
    assert kinds[0] == "run_started"
    assert kinds[-1] == "run_finished"
    assert kinds.count("node_started") == 4
    assert kinds.count("node_finished") == 4


def test_a_skip_is_announced() -> None:
    events: list[str] = []
    Scheduler(_DIAMOND, _Recorder(fail={"structure"}), on_event=lambda k, p: events.append(k)).run()
    assert "node_failed" in events
    assert events.count("node_skipped") == 2


def test_a_broken_listener_does_not_take_the_run_down() -> None:
    def listener(kind: str, payload: dict[str, Any]) -> None:
        raise ValueError("the websocket went away")

    assert Scheduler(_DIAMOND, _Recorder(), on_event=listener).run().ok


# -- bookkeeping --------------------------------------------------------


def test_results_land_on_the_blackboard() -> None:
    board = Blackboard()
    Scheduler(_DIAMOND, _Recorder(), blackboard=board).run()
    assert "structure produced a result" in board.digest()


def test_failures_land_on_the_blackboard_too() -> None:
    board = Blackboard()
    Scheduler(_DIAMOND, _Recorder(fail={"dock"}), blackboard=board).run()
    assert "dock" in board.failed()


def test_the_report_serialises_for_a_run_record() -> None:
    data = Scheduler(_DIAMOND, _Recorder()).run().to_dict()
    assert len(data["outcomes"]) == 4
    assert data["outcomes"][0]["status"] == "ok"


def test_outcomes_follow_the_plan_order() -> None:
    report = Scheduler(_DIAMOND, _Recorder()).run()
    assert [o.node_id for o in report.outcomes] == [n.id for n in _DIAMOND.nodes]


# -- the run budget is a cap on the run ---------------------------------


class _BudgetSpy:
    """Records the budget each attempt was funded with, and always fails."""

    def __init__(self, clock: Any) -> None:
        self.clock = clock
        self.budgets: list[float] = []

    def __call__(self, node: Node, context: str, *, budget: float) -> NodeResult:
        self.budgets.append(budget)
        self.clock.now += budget  # the attempt uses everything it was given
        return NodeResult(ok=False, summary="nothing produced")


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _one_node(budget: float, attempts: int = 2) -> TaskGraph:
    return TaskGraph(
        nodes=(Node(id="work", role="coder", goal="g", budget_sec=budget, max_attempts=attempts),)
    )


def test_a_sole_node_gets_the_whole_run_rather_than_the_planners_guess() -> None:
    # The first real benchmark run stopped at the planner's 1200s estimate
    # inside an 1800s run, then redid the work on a retry. The estimate is a
    # guess made before anything ran; the cap is the run budget.
    clock = _Clock()
    spy = _BudgetSpy(clock)

    # Act
    Scheduler(_one_node(1200.0), spy, budget_sec=1800.0, clock=clock).run()

    # Assert
    assert spy.budgets == [1800.0]
    assert clock.now <= 1800.0


def test_a_node_that_fails_fast_still_has_room_to_retry() -> None:
    # Arrange
    clock = _Clock()

    class _FailFast:
        def __init__(self) -> None:
            self.budgets: list[float] = []

        def __call__(self, node: Node, context: str, *, budget: float) -> NodeResult:
            self.budgets.append(budget)
            clock.now += 10.0  # dies almost immediately
            return NodeResult(ok=False, summary="import error")

    spy = _FailFast()

    # Act
    Scheduler(_one_node(600.0), spy, budget_sec=900.0, clock=clock).run()

    # Assert — the retry gets what the first attempt did not use.
    assert spy.budgets == [900.0, 890.0]


def test_a_node_reserves_what_its_dependents_will_need() -> None:
    # Arrange: work -> report, so `work` must not eat the whole run.
    clock = _Clock()
    spy = _BudgetSpy(clock)
    graph = TaskGraph(
        nodes=(
            Node(id="work", role="coder", goal="g", budget_sec=300.0, max_attempts=1),
            Node(
                id="report",
                role="reporter",
                goal="g",
                depends_on=("work",),
                budget_sec=400.0,
                max_attempts=1,
            ),
        )
    )

    # Act
    Scheduler(graph, spy, budget_sec=1000.0, clock=clock).run()

    # Assert — 1000 less the 400 `report` will need.
    assert spy.budgets[0] == 600.0


def test_a_node_does_not_retry_once_the_run_budget_is_gone() -> None:
    # Arrange
    clock = _Clock()
    spy = _BudgetSpy(clock)

    # Act
    report = Scheduler(_one_node(600.0), spy, budget_sec=600.0, clock=clock).run()

    # Assert — one attempt, which used the run, then nothing left to retry on.
    assert spy.budgets == [600.0]
    assert report.failed == ("work",)


def test_the_run_reports_the_attempts_it_actually_made() -> None:
    # A node recorded as having used both attempts, when the budget allowed
    # one, misreads as a flaky node rather than a short run.
    clock = _Clock()
    report = Scheduler(_one_node(600.0), _BudgetSpy(clock), budget_sec=600.0, clock=clock).run()

    # Assert
    assert report.outcomes[0].attempts == 1


def test_a_run_never_overruns_its_cap_however_the_budgets_fall() -> None:
    # The one invariant that must hold whatever the planner guessed.
    clock = _Clock()
    spy = _BudgetSpy(clock)

    # Act
    Scheduler(_one_node(300.0, attempts=3), spy, budget_sec=1000.0, clock=clock).run()

    # Assert
    assert clock.now <= 1000.0


class TestWhatANodeLeavesBehindIsVisibleDownstream:
    """The blackboard has carried artifact references since it was written,
    and nothing ever put one there.

    So every node past the first opened by listing /workspace and printing a
    dataframe's head, because reading the files was the only way to learn
    what the step before it had produced. That is one model call per node,
    and a model call is wall clock.
    """

    def _graph(self) -> TaskGraph:
        return TaskGraph(
            nodes=(
                Node(id="scan", role="ml", goal="score", deliverables=("scores.csv",)),
                Node(id="report", role="reporter", goal="write it up", inputs=("scores.csv",)),
            )
        )

    def test_a_verified_file_reaches_the_next_nodes_context(self) -> None:
        board = Blackboard()
        seen: dict[str, str] = {}

        def executor(node: Node, context: str, *, budget: float) -> NodeResult:
            seen[node.id] = context
            return NodeResult(ok=True, summary="done")

        def verifier(node: Node, *, started_at: float) -> NodeResult:
            files = (
                (ProducedFile(path="/ws/scores.csv", summary="456 rows x 3 cols: pos, wt, mut"),)
                if node.id == "scan"
                else ()
            )
            return NodeResult(ok=True, summary="verified", files=files)

        Scheduler(self._graph(), executor, verifier=verifier, blackboard=board).run()

        assert "scores.csv" in seen["report"]
        assert "456 rows" in seen["report"]

    def test_a_node_that_produced_nothing_adds_nothing(self) -> None:
        board = Blackboard()
        Scheduler(
            self._graph(),
            lambda node, context, *, budget: NodeResult(ok=True, summary="done"),
            verifier=lambda node, *, started_at: NodeResult(ok=True, summary="ok"),
            blackboard=board,
        ).run()

        assert board.artifacts == ()
