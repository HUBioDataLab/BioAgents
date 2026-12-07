"""Tests for running a benchmark use case on the v2 runtime.

The point of this module is comparability: the same RunResult the v1 runner
produced, so the numbers in runs/ can be set against each other. Most of these
tests are therefore about faithful reporting — above all, that a run which did
not produce what was asked for cannot report itself as complete.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from bioagents.benchmarks.use_case_models import ExperimentConfig, FailureMode, UseCase
from bioagents.benchmarks.v2_runner import run_use_case_v2
from bioagents.core.plan import single_node_plan
from bioagents.core.run import RunResult

if TYPE_CHECKING:
    from pathlib import Path

from bioagents.core.blackboard import Blackboard
from bioagents.core.llm import Usage
from bioagents.core.scheduler import Outcome, RunReport


def _use_case(**kwargs: Any) -> UseCase:
    base = {
        "id": "uc1",
        "name": "Dock a ligand",
        "prompt": "Dock aspirin into 1HSG and report the best score.",
    }
    base.update(kwargs)
    return UseCase(**base)  # type: ignore[arg-type]  # test double


def _report(ok: bool = True) -> RunReport:
    outcome = Outcome(
        node_id="dock",
        role="docking",
        status="ok" if ok else "failed",
        attempts=1,
        elapsed_sec=1.0,
        detail="done",
    )
    return RunReport(outcomes=(outcome,), elapsed_sec=1.0, blackboard=Blackboard())


class FakeRun:
    """Stands in for run_task, replaying events and a result."""

    def __init__(
        self,
        *,
        ok: bool = True,
        answer: str = "Best score -9.4 kcal/mol.",
        events: list[tuple[str, dict[str, Any]]] | None = None,
        writes: dict[str, str] | None = None,
        raises: Exception | None = None,
    ) -> None:
        self.ok = ok
        self.answer = answer
        self.events = events if events is not None else _default_events()
        self.writes = writes or {}
        self.raises = raises
        self.config: Any = None

    def __call__(self, task: str, config: Any, *, chat: Any = None, on_event: Any = None) -> Any:
        self.config = config
        if on_event is not None:
            for kind, payload in self.events:
                on_event(kind, payload)
        if self.raises is not None:
            raise self.raises
        config.workspace.mkdir(parents=True, exist_ok=True)
        for name, text in self.writes.items():
            (config.workspace / name).write_text(text, encoding="utf-8")
        usage = Usage()
        usage.prompt_tokens, usage.completion_tokens, usage.calls = 1000, 200, 3
        return RunResult(
            task=task,
            answer=self.answer,
            graph=single_node_plan(task),
            report=_report(self.ok),
            usage=usage,
            workspace=config.workspace,
            elapsed_sec=12.5,
        )


def _default_events() -> list[tuple[str, dict[str, Any]]]:
    return [
        ("node_started", {"node_id": "dock", "role": "docking", "goal": "dock it"}),
        ("code", {"node_id": "dock", "step": 1, "code": "import biokit.dock"}),
        ("code", {"node_id": "dock", "step": 2, "code": "dock(...)"}),
        ("node_finished", {"node_id": "dock", "detail": "done"}),
    ]


@pytest.fixture
def fake_run(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Install a FakeRun and hand it back for configuration."""

    def install(runner: FakeRun) -> FakeRun:
        monkeypatch.setattr("bioagents.benchmarks.v2_runner.run_task", runner)
        return runner

    return install


# -- the happy path -----------------------------------------------------


def test_a_clean_run_is_reported_as_completed(fake_run: Any, tmp_path: Path) -> None:
    # Arrange
    fake_run(FakeRun())

    # Act
    result = run_use_case_v2(_use_case(), workspace_root=tmp_path)

    # Assert
    assert result.workflow_completed
    assert result.failure_mode is FailureMode.COMPLETED
    assert result.raw_output == "Best score -9.4 kcal/mol."
    assert result.execution_time == 12.5


def test_tokens_are_carried_through_for_the_cost_comparison(fake_run: Any, tmp_path: Path) -> None:
    # Cost is one of the three claims being tested against OpenCode.
    fake_run(FakeRun())

    # Act
    result = run_use_case_v2(_use_case(), workspace_root=tmp_path)

    # Assert
    assert result.token_usage is not None
    assert result.token_usage.total_tokens == 1200


def test_each_executed_cell_is_recorded_with_its_role(fake_run: Any, tmp_path: Path) -> None:
    # Arrange
    fake_run(FakeRun())

    # Act
    result = run_use_case_v2(_use_case(), workspace_root=tmp_path)

    # Assert
    assert [c.tool_name for c in result.tool_calls] == ["docking:python", "docking:python"]
    assert result.tool_calls[0].result_preview == "import biokit.dock"


def test_the_agent_flow_records_the_roles_that_ran(fake_run: Any, tmp_path: Path) -> None:
    # Arrange: two nodes, two roles.
    events = [
        *_default_events(),
        ("node_started", {"node_id": "lit", "role": "literature", "goal": "read"}),
        ("node_finished", {"node_id": "lit", "detail": "done"}),
    ]
    fake_run(FakeRun(events=events))

    # Act
    result = run_use_case_v2(_use_case(), workspace_root=tmp_path)

    # Assert
    assert result.agent_flow == ["docking", "literature"]
    assert result.total_steps == 2


def test_a_failed_node_still_produces_a_step(fake_run: Any, tmp_path: Path) -> None:
    # Arrange
    events = [
        ("node_started", {"node_id": "dock", "role": "docking", "goal": "dock"}),
        ("node_failed", {"node_id": "dock", "detail": "no output"}),
    ]
    fake_run(FakeRun(ok=False, events=events))

    # Act
    result = run_use_case_v2(_use_case(), workspace_root=tmp_path)

    # Assert
    assert result.total_steps == 1
    assert result.agent_steps[0].routing_decision == "node_failed"


# -- honest failure reporting -------------------------------------------


def test_a_missing_deliverable_sinks_an_otherwise_clean_run(fake_run: Any, tmp_path: Path) -> None:
    # Arrange: the agent says it finished, the workspace holds no csv.
    fake_run(FakeRun())

    # Act
    result = run_use_case_v2(_use_case(expected_output_files=["*.csv"]), workspace_root=tmp_path)

    # Assert
    assert not result.workflow_completed
    assert result.missing_deliverables == ["*.csv"]
    assert result.failure_mode is FailureMode.INCOMPLETE


def test_a_produced_deliverable_satisfies_its_pattern(fake_run: Any, tmp_path: Path) -> None:
    # Arrange
    fake_run(FakeRun(writes={"scores.csv": "a,1\n"}))

    # Act
    result = run_use_case_v2(_use_case(expected_output_files=["*.csv"]), workspace_root=tmp_path)

    # Assert
    assert result.missing_deliverables == []
    assert result.workflow_completed


def test_a_failed_run_is_not_dressed_up_as_complete(fake_run: Any, tmp_path: Path) -> None:
    # Arrange
    fake_run(FakeRun(ok=False))

    # Act
    result = run_use_case_v2(_use_case(), workspace_root=tmp_path)

    # Assert
    assert not result.workflow_completed
    assert result.failure_mode is FailureMode.INCOMPLETE


def test_a_crash_becomes_a_result_rather_than_ending_the_sweep(
    fake_run: Any, tmp_path: Path
) -> None:
    # Arrange: seven cases run in one command; one docker failure must not
    # cost the other six.
    fake_run(FakeRun(raises=RuntimeError("docker is not running")))

    # Act
    result = run_use_case_v2(_use_case(), workspace_root=tmp_path)

    # Assert
    assert result.failure_mode is FailureMode.EXCEPTION
    assert result.error_message == "RuntimeError: docker is not running"
    assert not result.workflow_completed


def test_events_before_a_crash_are_kept(fake_run: Any, tmp_path: Path) -> None:
    # What the run managed before dying is the evidence for why it died.
    fake_run(FakeRun(raises=RuntimeError("boom")))

    # Act
    result = run_use_case_v2(_use_case(), workspace_root=tmp_path)

    # Assert
    assert len(result.tool_calls) == 2


# -- configuration ------------------------------------------------------


def test_the_use_case_prompt_is_what_gets_run(fake_run: Any, tmp_path: Path) -> None:
    # Arrange
    runner = fake_run(FakeRun())
    case = _use_case(prompt="Count the atoms in 1HSG.")

    # Act
    result = run_use_case_v2(case, workspace_root=tmp_path)

    # Assert
    assert result.prompt == "Count the atoms in 1HSG."
    assert runner.config is not None


def test_the_experiment_timeout_becomes_the_run_budget(fake_run: Any, tmp_path: Path) -> None:
    # Arrange
    runner = fake_run(FakeRun())
    config = ExperimentConfig(name="v2", timeout=900)

    # Act
    run_use_case_v2(_use_case(), config, workspace_root=tmp_path)

    # Assert
    assert runner.config.budget_sec == 900.0


def test_an_image_override_reaches_the_sandbox_config(fake_run: Any, tmp_path: Path) -> None:
    # Arrange
    runner = fake_run(FakeRun())

    # Act
    run_use_case_v2(_use_case(), workspace_root=tmp_path, image="bioagents-sandbox:test")

    # Assert
    assert runner.config.image == "bioagents-sandbox:test"


def test_each_case_gets_its_own_workspace(fake_run: Any, tmp_path: Path) -> None:
    # Leftovers from an earlier case must not satisfy this one's deliverables.
    runner = fake_run(FakeRun())

    # Act
    run_use_case_v2(_use_case(id="uc9"), workspace_root=tmp_path)

    # Assert
    assert "uc9" in runner.config.workspace.name
    assert runner.config.workspace.parent == tmp_path


def test_a_stale_file_does_not_satisfy_a_deliverable(fake_run: Any, tmp_path: Path) -> None:
    # Arrange: a csv older than the run, in the place the run would write to.
    runner = FakeRun()
    fake_run(runner)
    case = _use_case(id="uc5", expected_output_files=["*.csv"])

    # Act — the workspace is per-run and timestamped, so an old file elsewhere
    # under the root is invisible to this case.
    stale = tmp_path / "uc5-19990101-000000"
    stale.mkdir()
    (stale / "old.csv").write_text("stale\n", encoding="utf-8")
    result = run_use_case_v2(case, workspace_root=tmp_path)

    # Assert
    assert result.missing_deliverables == ["*.csv"]


def test_a_failed_run_records_why_it_failed(fake_run: Any, tmp_path: Path) -> None:
    # A benchmark record that says a run failed and gives no reason is the one
    # thing a failed run must not produce.
    events = [
        ("node_started", {"node_id": "dock", "role": "docking", "goal": "dock"}),
        ("node_failed", {"node_id": "dock", "detail": "no final_answer in 12 steps"}),
    ]
    fake_run(FakeRun(ok=False, events=events))

    # Act
    result = run_use_case_v2(_use_case(), workspace_root=tmp_path)

    # Assert
    assert result.error_message == "dock: no final_answer in 12 steps"
    assert result.failure_mode is FailureMode.INCOMPLETE


def test_a_skipped_node_is_named_in_the_reason(fake_run: Any, tmp_path: Path) -> None:
    # Arrange
    events = [
        ("node_started", {"node_id": "dock", "role": "docking", "goal": "dock"}),
        ("node_failed", {"node_id": "dock", "detail": "crashed"}),
        ("node_skipped", {"node_id": "rank", "reason": "blocked by dock"}),
    ]
    fake_run(FakeRun(ok=False, events=events))

    # Act
    result = run_use_case_v2(_use_case(), workspace_root=tmp_path)

    # Assert — what a failure made impossible is part of why the run failed.
    assert result.error_message is not None
    assert "rank: skipped (blocked by dock)" in result.error_message


def test_a_crash_is_distinguished_from_a_bad_finish(fake_run: Any, tmp_path: Path) -> None:
    # Arrange
    fake_run(FakeRun(raises=RuntimeError("boom")))

    # Act
    crashed = run_use_case_v2(_use_case(), workspace_root=tmp_path)

    # Assert
    assert crashed.failure_mode is FailureMode.EXCEPTION


def test_a_clean_run_records_no_reason(fake_run: Any, tmp_path: Path) -> None:
    # Arrange
    fake_run(FakeRun())

    # Act
    result = run_use_case_v2(_use_case(), workspace_root=tmp_path)

    # Assert
    assert result.error_message is None
