"""Tests for the deterministic scheduler.

The parallelism test is the headline: independent nodes must run at the same
time. The supervisor this replaces was an LLM that returned one next step, so
four independent lookups cost four sequential strong-model round trips.

The rest guard the failure paths the benchmark actually hit — a node started
with no budget left, a failure that silently took its dependents down with it,
and a retry that could not see why the last attempt failed.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Any

import pytest

from bioagents.core.blackboard import Blackboard
from bioagents.core.plan import Node, TaskGraph
from bioagents.core.scheduler import (
    DISPATCH_GRACE_SEC,
    NodeResult,
    ProducedFile,
    Scheduler,
)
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
    clock = _Clock()
    ok_report = Scheduler(_DIAMOND, _Recorder(), clock=clock).run()
    assert ok_report.budget_exhausted is False
    assert ok_report.summary() == "4/4 nodes completed in 0s"

    failed_report = Scheduler(_DIAMOND, _Recorder(fail={"structure"}), clock=clock).run()
    assert failed_report.summary() == "1/4 nodes completed in 0s, 1 failed, 2 skipped"

    unfunded_report = Scheduler(_DIAMOND, _Recorder(), budget_sec=30.0, clock=clock).run()
    assert (
        unfunded_report.summary() == "0/4 nodes completed in 0s, 4 skipped — run budget exhausted"
    )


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


def test_an_executor_that_raises_is_a_failure_not_a_crash(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Arrange
    def explode(node: Node, context: str, *, budget: float) -> NodeResult:
        raise RuntimeError("the container died")

    # Act
    with caplog.at_level(logging.ERROR, logger="bioagents.core.scheduler"):
        report = Scheduler(_DIAMOND, explode).run()

    # Assert
    first = report.outcomes[0]
    assert first.status == "failed"
    assert first.role == "retrieval"
    assert first.detail == "RuntimeError: the container died"
    assert 0.0 <= first.elapsed_sec < 60.0
    assert any("node structure raised" in msg for msg in caplog.messages)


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
    with pytest.raises(ValueError, match=r"^budget_sec must be positive$"):
        Scheduler(_DIAMOND, _Recorder(), budget_sec=0.0)
    # Any positive budget (even sub-second) is accepted.
    assert Scheduler(_one_node(0.5), _Recorder(), budget_sec=0.5, clock=_Clock()).run().ok


def test_a_nonsense_worker_count_is_refused() -> None:
    with pytest.raises(ValueError, match=r"^max_workers must be at least 1$"):
        Scheduler(_DIAMOND, _Recorder(), max_workers=0)
    # max_workers=1 enforces strictly serial execution across independent nodes.
    recorder = _Recorder(delay=0.05)
    Scheduler(_DIAMOND, recorder, max_workers=1).run()
    assert recorder.overlap == 1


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
    report = Scheduler(_DIAMOND, _Recorder(), on_event=lambda k, p: events.append((k, p))).run()

    kinds = [kind for kind, _ in events]
    assert kinds[0] == "run_started"
    assert events[0][1] == {"goal": _DIAMOND.goal, "plan": _DIAMOND.summary()}
    assert kinds[-1] == "run_finished"
    assert events[-1][1] == {"summary": report.summary(), "ok": True}
    assert kinds.count("node_started") == 4
    assert kinds.count("node_finished") == 4

    started_dock = next(p for k, p in events if k == "node_started" and p.get("node_id") == "dock")
    assert started_dock == {"node_id": "dock", "role": "docking", "goal": "dock"}
    finished_dock = next(
        p for k, p in events if k == "node_finished" and p.get("node_id") == "dock"
    )
    assert finished_dock == {"node_id": "dock", "detail": "dock produced a result"}


def test_a_skip_is_announced() -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    report = Scheduler(
        _DIAMOND, _Recorder(fail={"structure"}), on_event=lambda k, p: events.append((k, p))
    ).run()

    failed = [p for k, p in events if k == "node_failed"]
    assert failed == [{"node_id": "structure", "detail": "structure blew up"}]
    retries = [p for k, p in events if k == "node_retry"]
    # Two attempts total -> exactly one retry, announced when attempt 2 starts.
    assert retries == [{"node_id": "structure", "attempt": 2, "reason": "structure blew up"}]
    skipped = [p for k, p in events if k == "node_skipped"]
    assert skipped == [
        {"node_id": "dock", "reason": "blocked by structure"},
        {"node_id": "report", "reason": "blocked by structure"},
    ]
    dock_outcome = next(o for o in report.outcomes if o.node_id == "dock")
    assert dock_outcome.role == "docking"
    assert dock_outcome.status == "skipped"
    assert dock_outcome.attempts == 0
    assert dock_outcome.elapsed_sec == 0.0
    assert dock_outcome.detail == "blocked by structure, which failed"


def test_a_broken_listener_does_not_take_the_run_down(caplog: pytest.LogCaptureFixture) -> None:
    def listener(kind: str, payload: dict[str, Any]) -> None:
        raise ValueError("the websocket went away")

    with caplog.at_level(logging.ERROR, logger="bioagents.core.scheduler"):
        assert Scheduler(_DIAMOND, _Recorder(), on_event=listener).run().ok
    assert any("event listener failed for 'run_started'" in msg for msg in caplog.messages)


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
    clock = _Clock()
    clock.now = 100.0

    def step_exec(node: Node, context: str, *, budget: float) -> NodeResult:
        clock.now += 2.5
        return NodeResult(ok=True, summary=f"{node.id} ok")

    report = Scheduler(_DIAMOND, step_exec, max_workers=1, clock=clock).run()
    data = report.to_dict()
    assert set(data) == {"elapsed_sec", "budget_exhausted", "outcomes"}
    assert data["elapsed_sec"] == pytest.approx(10.0)
    assert data["budget_exhausted"] is False
    assert len(data["outcomes"]) == 4
    assert data["outcomes"][0] == {
        "node_id": "structure",
        "role": "retrieval",
        "status": "ok",
        "attempts": 1,
        "elapsed_sec": pytest.approx(2.5),
        "detail": "structure ok",
    }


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

    def test_workspace_relativises_recorded_artifact_paths_and_verifier_gets_wall_clock(
        self, tmp_path: Path
    ) -> None:
        board = Blackboard()
        seen_started_at: list[float] = []
        file_path = tmp_path / "scores.csv"
        file_path.write_text("a,b\n1,2\n", encoding="utf-8")

        def verifier(node: Node, *, started_at: float) -> NodeResult:
            seen_started_at.append(started_at)
            files = (
                (ProducedFile(path=str(file_path), summary="1 row"),) if node.id == "scan" else ()
            )
            return NodeResult(ok=True, summary="ok", files=files)

        Scheduler(
            self._graph(),
            lambda node, context, *, budget: NodeResult(ok=True, summary="done"),
            verifier=verifier,
            blackboard=board,
            workspace=tmp_path,
        ).run()

        assert board.artifacts[0].path == "scores.csv"
        assert all(isinstance(t, float) and t > 1_000_000_000.0 for t in seen_started_at)


def test_straggler_does_not_block_a_ready_downstream_branch() -> None:
    # FIRST_COMPLETED: `after_fast` must start before the unrelated `slow` branch finishes.
    graph = TaskGraph.from_dict(
        {
            "nodes": [
                {"id": "fast", "role": "retrieval", "goal": "g", "budget_sec": 30},
                {"id": "slow", "role": "retrieval", "goal": "g", "budget_sec": 30},
                {
                    "id": "after_fast",
                    "role": "coder",
                    "goal": "g",
                    "depends_on": ["fast"],
                    "budget_sec": 30,
                },
            ]
        }
    )
    timeline: list[str] = []
    lock = threading.Lock()

    def executor(node: Node, context: str, *, budget: float) -> NodeResult:
        with lock:
            timeline.append(f"start:{node.id}")
        if node.id == "slow":
            time.sleep(0.25)
        elif node.id == "fast":
            time.sleep(0.01)
        with lock:
            timeline.append(f"end:{node.id}")
        return NodeResult(ok=True, summary="ok")

    report = Scheduler(graph, executor, max_workers=3).run()

    assert report.ok
    assert timeline.index("start:after_fast") < timeline.index("end:slow")


def test_unfunded_node_details_events_sibling_funding_and_blocked_dependents() -> None:
    # Arrange — `expensive` cannot be funded (needs 100s, only 50s), so its
    # dependent `downstream` is settled as blocked, while its sibling `cheap`
    # (needs 30s) still runs in the same dispatch pass.
    graph = TaskGraph.from_dict(
        {
            "nodes": [
                {"id": "expensive", "role": "dl", "goal": "g", "budget_sec": 100},
                {"id": "cheap", "role": "retrieval", "goal": "g", "budget_sec": 30},
                {
                    "id": "downstream",
                    "role": "reporter",
                    "goal": "g",
                    "depends_on": ["expensive"],
                    "budget_sec": 10,
                },
            ]
        }
    )
    events: list[tuple[str, dict[str, Any]]] = []
    report = Scheduler(
        graph,
        _Recorder(),
        budget_sec=50.0,
        on_event=lambda k, p: events.append((k, p)),
    ).run()

    by_id = {o.node_id: o for o in report.outcomes}
    assert by_id["cheap"].status == "ok"
    assert by_id["expensive"].status == "unfunded"
    assert by_id["expensive"].role == "dl"
    assert by_id["expensive"].attempts == 0
    assert by_id["expensive"].elapsed_sec == 0.0
    assert by_id["expensive"].detail == "needs 100s but only 50s of the run budget remains"
    assert {"node_id": "expensive", "reason": "unfunded"} in [
        p for k, p in events if k == "node_skipped"
    ]

    assert by_id["downstream"].status == "skipped"
    assert by_id["downstream"].role == "reporter"
    assert by_id["downstream"].attempts == 0
    assert by_id["downstream"].elapsed_sec == 0.0
    assert by_id["downstream"].detail == "blocked"


def test_negative_remaining_budget_clamps_to_zero_in_unfunded_detail() -> None:
    # Clock already past deadline before dispatch checks remaining budget.
    ticks = iter([0.0, 25.0, 25.0, 25.0, 25.0])
    report = Scheduler(
        _one_node(10.0), _Recorder(), budget_sec=10.0, clock=lambda: next(ticks)
    ).run()

    outcome = report.outcomes[0]
    assert outcome.status == "unfunded"
    assert outcome.detail == "needs 10s but only 0s of the run budget remains"


def test_attempt_with_zero_funded_time_reports_budget_exhaustion() -> None:
    # Clock advances past the node's deadline between dispatch and attempt start.
    ticks = iter([0.0, 0.0, 0.0, 0.0, 100.0, 100.0, 100.0])
    report = Scheduler(
        _one_node(10.0), _Recorder(), budget_sec=10.0, clock=lambda: next(ticks)
    ).run()

    outcome = report.outcomes[0]
    assert outcome.status == "failed"
    assert outcome.attempts == 0
    assert outcome.detail == "the run budget ran out before this node finished"


def test_second_failure_still_skips_its_own_unsettled_descendants() -> None:
    # Two failing parents share an already-skipped descendant `a_shared`, while
    # the second parent also has an unsettled descendant `z_only_right` sorting after it.
    graph = TaskGraph.from_dict(
        {
            "nodes": [
                {
                    "id": "left",
                    "role": "retrieval",
                    "goal": "g",
                    "budget_sec": 30,
                    "max_attempts": 1,
                },
                {
                    "id": "right",
                    "role": "retrieval",
                    "goal": "g",
                    "budget_sec": 30,
                    "max_attempts": 1,
                },
                {
                    "id": "a_shared",
                    "role": "coder",
                    "goal": "g",
                    "depends_on": ["left", "right"],
                    "budget_sec": 30,
                },
                {
                    "id": "z_only_right",
                    "role": "coder",
                    "goal": "g",
                    "depends_on": ["right"],
                    "budget_sec": 30,
                },
            ]
        }
    )

    def fail_ordered(node: Node, context: str, *, budget: float) -> NodeResult:
        if node.id == "right":
            time.sleep(0.05)
        return NodeResult(ok=False, summary=f"{node.id} failed")

    report = Scheduler(graph, fail_ordered, max_workers=2).run()
    by_id = {o.node_id: o for o in report.outcomes}
    assert by_id["a_shared"].detail == "blocked by left, which failed"
    assert by_id["z_only_right"].detail == "blocked by right, which failed"


class TestExactBudgetDispatchGrace:
    """A plan whose node budget matches the run budget must not die on dispatch jitter.

    ``plan_run`` accepts ``critical_path_sec == budget_sec`` and its fallback
    ``single_node_plan`` sets ``node.budget_sec = budget_sec``. On a real
    clock, emitting ``run_started`` and entering the thread pool spends
    milliseconds, so ``remaining`` is ``budget_sec - 0.001`` and a strict
    ``node.budget_sec > remaining`` check skipped the sole node as unfunded
    with zero seconds spent.
    """

    def test_a_full_budget_node_runs_on_a_real_clock(self) -> None:
        seen_budgets: list[float] = []

        def record_budget(node: Node, context: str, *, budget: float) -> NodeResult:
            seen_budgets.append(budget)
            return NodeResult(ok=True, summary="done")

        # Real monotonic clock: elapsed between start and dispatch is > 0.
        report = Scheduler(_one_node(300.0), record_budget, budget_sec=300.0).run()

        assert report.ok
        assert len(seen_budgets) == 1
        # Funded time is still clamped to the run's remaining wall clock.
        assert 299.0 <= seen_budgets[0] <= 300.0

    def test_dispatch_grace_boundary_accepts_within_grace_and_refuses_beyond(self) -> None:
        # Exact grace boundary: remaining = 299.0 for a 300.0s node still dispatches
        # and funds at remaining (299.0), never exceeding the run deadline.
        seen_budgets: list[float] = []

        def record_budget(node: Node, context: str, *, budget: float) -> NodeResult:
            seen_budgets.append(budget)
            return NodeResult(ok=True, summary="done")

        within = iter([0.0, DISPATCH_GRACE_SEC])
        ok_report = Scheduler(
            _one_node(300.0),
            record_budget,
            budget_sec=300.0,
            clock=lambda: next(within, DISPATCH_GRACE_SEC),
        ).run()
        assert ok_report.ok
        assert seen_budgets == [pytest.approx(300.0 - DISPATCH_GRACE_SEC)]

        # Strictly beyond the grace window: still refused as unfunded.
        beyond = iter([0.0, DISPATCH_GRACE_SEC + 0.1])
        refused = Scheduler(
            _one_node(300.0),
            _Recorder(),
            budget_sec=300.0,
            clock=lambda: next(beyond, DISPATCH_GRACE_SEC + 0.1),
        ).run()
        assert refused.outcomes[0].status == "unfunded"
        assert refused.budget_exhausted is True
