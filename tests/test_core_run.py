"""Tests for the run entrypoint.

These are about wiring, not about biology: that the sandbox is always closed,
that a partial run reports itself as partial, that the answer is written from
the blackboard, and that the whole thing is one readable path from a question
to a workspace.
"""

from __future__ import annotations

import contextlib
import json
import logging
from typing import TYPE_CHECKING, Any

import pytest

from bioagents.core.blackboard import Blackboard
from bioagents.core.llm import Message, Reply, Usage
from bioagents.core.plan import TaskGraph
from bioagents.core.run import RunConfig, requirements_block, run_task
from bioagents.sandbox.repl.client import ExecResult
from bioagents.sandbox.repl.protocol import Status

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path


class FakeSandbox:
    """Records its lifecycle so the tests can insist on close()."""

    def __init__(self, config: Any) -> None:
        self.config = config
        self.started = 0
        self.closed = 0
        self.cells: list[str] = []
        self.sessions = 0
        self.fail_on_start = False

    def start(self) -> None:
        self.started += 1
        if self.fail_on_start:
            raise RuntimeError("docker is not running")

    def close(self) -> None:
        self.closed += 1

    def execute(self, code: str, *, budget: float = 0.0) -> ExecResult:
        self.cells.append(code)
        (self.config.workspace / "scores.csv").write_text("name,score\na,-9.4\n", encoding="utf-8")
        return ExecResult(
            status=Status.FINAL_ANSWER, stdout="wrote scores.csv", value="-9.4 kcal/mol"
        )

    @contextlib.contextmanager
    def session(self) -> Iterator[FakeSandbox]:
        """One connection per node, over the one container.

        Cells still land in ``self.cells``, so a test can assert that the
        whole run shared a single sandbox while each node got its own
        session.
        """
        self.sessions += 1
        yield self


class ScriptedChat:
    """Replies by tier: a plan for plan, code for execute, prose for report."""

    def __init__(self, *, plan: str, code: str = "```python\nfinal_answer(1)\n```") -> None:
        self.plan = plan
        self.code = code
        self.calls: list[tuple[str, list[Message]]] = []

    def __call__(self, messages: Sequence[Message], *, model: str, timeout: float = 180.0) -> Reply:
        self.calls.append((model, list(messages)))
        system = messages[0].content
        if "You plan computational biology work" in system:
            text = self.plan
        elif "You write the final answer" in system:
            text = "Best score -9.4 kcal/mol, from scores.csv."
        else:
            text = self.code
        return Reply(text=text, model=model, prompt_tokens=10, completion_tokens=4)


def _plan_json(*, node_id: str = "dock", deliverables: list[str] | None = None) -> str:
    return json.dumps(
        {
            "goal": "Dock things",
            "nodes": [
                {
                    "id": node_id,
                    "role": "coder",
                    "goal": "Dock the ligands and write scores",
                    "depends_on": [],
                    "deliverables": deliverables if deliverables is not None else ["*.csv"],
                    "acceptance": "a csv of scores exists",
                    "budget_sec": 60,
                }
            ],
        }
    )


@pytest.fixture
def sandboxes(monkeypatch: pytest.MonkeyPatch) -> list[FakeSandbox]:
    """Capture every sandbox the run creates."""
    made: list[FakeSandbox] = []

    def factory(config: Any) -> FakeSandbox:
        box = FakeSandbox(config)
        made.append(box)
        return box

    monkeypatch.setattr("bioagents.core.run.Sandbox", factory)
    return made


# -- the happy path -----------------------------------------------------


def test_a_run_plans_executes_and_answers(tmp_path: Path, sandboxes: list[FakeSandbox]) -> None:
    # Arrange
    chat = ScriptedChat(plan=_plan_json())

    # Act
    result = run_task("dock some ligands", RunConfig(workspace=tmp_path), chat=chat)

    # Assert
    assert result.ok
    assert result.answer == "Best score -9.4 kcal/mol, from scores.csv."
    assert [n.id for n in result.graph.nodes] == ["dock"]
    assert (tmp_path / "scores.csv").exists()


def test_the_run_costs_exactly_plan_plus_work_plus_report(
    tmp_path: Path, sandboxes: list[FakeSandbox]
) -> None:
    # One node of work must not cost more than three model calls. v1's
    # equivalent spent four to nine before any code ran.
    chat = ScriptedChat(plan=_plan_json())

    # Act
    result = run_task("task", RunConfig(workspace=tmp_path), chat=chat)

    # Assert
    assert result.usage.calls == 3
    assert [model for model, _ in chat.calls] == ["gpt-5.1", "gpt-5.1", "gpt-5.1-mini"]


def test_a_supplied_plan_skips_the_planner(tmp_path: Path, sandboxes: list[FakeSandbox]) -> None:
    # Arrange: the benchmark pins plans so a run measures execution, not luck.
    graph = TaskGraph.from_json(_plan_json())
    chat = ScriptedChat(plan="should never be asked for")

    # Act
    result = run_task("task", RunConfig(workspace=tmp_path, plan=graph), chat=chat)

    # Assert
    assert result.usage.calls == 2
    assert result.graph is graph


def test_the_workspace_is_created_and_absolute(
    tmp_path: Path, sandboxes: list[FakeSandbox]
) -> None:
    # Arrange
    target = tmp_path / "runs" / "today"
    chat = ScriptedChat(plan=_plan_json())

    # Act
    result = run_task("task", RunConfig(workspace=target), chat=chat)

    # Assert
    assert result.workspace.is_absolute()
    assert result.workspace.is_dir()


def test_the_sandbox_is_bound_to_the_run_workspace(
    tmp_path: Path, sandboxes: list[FakeSandbox]
) -> None:
    # Act
    run_task(
        "task", RunConfig(workspace=tmp_path, image="x:1"), chat=ScriptedChat(plan=_plan_json())
    )

    # Assert
    assert sandboxes[0].config.workspace == tmp_path.resolve()
    assert sandboxes[0].config.image == "x:1"


def test_one_sandbox_is_shared_by_the_whole_run(
    tmp_path: Path, sandboxes: list[FakeSandbox]
) -> None:
    # Arrange: two independent nodes. Shared state is the point of a shared
    # workspace; a container each would also be far slower to start.
    plan = json.loads(_plan_json())
    plan["nodes"].append({**plan["nodes"][0], "id": "score"})
    chat = ScriptedChat(plan=json.dumps(plan))

    # Act
    result = run_task("task", RunConfig(workspace=tmp_path), chat=chat)

    # Assert
    assert len(sandboxes) == 1
    assert len(result.report.completed) == 2


# -- cleanup ------------------------------------------------------------


def test_the_sandbox_is_closed_after_a_successful_run(
    tmp_path: Path, sandboxes: list[FakeSandbox]
) -> None:
    # Act
    run_task("task", RunConfig(workspace=tmp_path), chat=ScriptedChat(plan=_plan_json()))

    # Assert
    assert sandboxes[0].closed == 1


def test_the_sandbox_is_closed_when_the_run_blows_up(
    tmp_path: Path, sandboxes: list[FakeSandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: a leaked container holds a port and a few hundred MB.
    def explode(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("scheduler exploded")

    monkeypatch.setattr("bioagents.core.run.Scheduler", explode)

    # Act / Assert
    with pytest.raises(RuntimeError, match="scheduler exploded"):
        run_task("task", RunConfig(workspace=tmp_path), chat=ScriptedChat(plan=_plan_json()))
    assert sandboxes[0].closed == 1


def test_a_sandbox_that_will_not_start_is_still_closed(
    tmp_path: Path, sandboxes: list[FakeSandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    def factory(config: Any) -> FakeSandbox:
        box = FakeSandbox(config)
        box.fail_on_start = True
        sandboxes.append(box)
        return box

    monkeypatch.setattr("bioagents.core.run.Sandbox", factory)

    # Act / Assert
    with pytest.raises(RuntimeError, match="docker is not running"):
        run_task("task", RunConfig(workspace=tmp_path), chat=ScriptedChat(plan=_plan_json()))
    assert sandboxes[0].closed == 1


# -- honesty about partial runs -----------------------------------------


def test_a_node_whose_deliverable_never_appears_fails_the_run(
    tmp_path: Path, sandboxes: list[FakeSandbox]
) -> None:
    # Arrange: the agent claims success; the workspace holds no .pdb.
    chat = ScriptedChat(plan=_plan_json(deliverables=["*.pdb"]))

    # Act
    result = run_task("task", RunConfig(workspace=tmp_path), chat=chat)

    # Assert — the verifier reads the disk, not the transcript.
    assert not result.ok
    assert result.report.failed == ("dock",)


def test_the_synthesizer_is_told_which_nodes_did_not_finish(
    tmp_path: Path, sandboxes: list[FakeSandbox]
) -> None:
    # Arrange
    chat = ScriptedChat(plan=_plan_json(deliverables=["*.pdb"]))

    # Act
    run_task("task", RunConfig(workspace=tmp_path), chat=chat)

    # Assert
    report_prompt = next(msgs for model, msgs in chat.calls if model == "gpt-5.1-mini")[-1].content
    assert "did not complete" in report_prompt
    assert "dock" in report_prompt


# -- events and reporting ----------------------------------------------


def test_events_let_a_ui_follow_the_run(tmp_path: Path, sandboxes: list[FakeSandbox]) -> None:
    # Arrange
    seen: list[tuple[str, dict[str, Any]]] = []

    # Act
    result = run_task(
        "task",
        RunConfig(workspace=tmp_path),
        chat=ScriptedChat(plan=_plan_json()),
        on_event=lambda kind, payload: seen.append((kind, payload)),
    )

    # Assert — the run brackets itself, and scheduler + agent fill the middle.
    kinds = [kind for kind, _ in seen]
    assert kinds[0] == "plan_ready"
    assert seen[0][1] == {"plan": result.graph.to_dict(), "summary": result.graph.summary()}
    assert kinds[-1] == "answer"
    assert seen[-1][1] == {"text": result.answer}
    assert "node_started" in kinds
    assert "code" in kinds
    assert "output" in kinds


def test_the_result_serialises_for_a_run_log(tmp_path: Path, sandboxes: list[FakeSandbox]) -> None:
    # Act
    result = run_task(
        "my task", RunConfig(workspace=tmp_path), chat=ScriptedChat(plan=_plan_json())
    )
    payload = result.to_dict()

    # Assert
    round_tripped = json.loads(json.dumps(payload))
    assert set(round_tripped) == {
        "task",
        "answer",
        "ok",
        "elapsed_sec",
        "workspace",
        "plan",
        "report",
        "usage",
        "time",
        "blackboard",
    }
    assert round_tripped["task"] == "my task"
    assert round_tripped["answer"] == result.answer
    assert round_tripped["ok"] is True
    assert round_tripped["elapsed_sec"] == pytest.approx(result.elapsed_sec)
    assert round_tripped["workspace"] == str(tmp_path.resolve())
    assert round_tripped["plan"]["nodes"][0]["id"] == "dock"
    assert round_tripped["report"] == result.report.to_dict()
    assert round_tripped["usage"] == {
        "calls": 3,
        "prompt_tokens": 30,
        "completion_tokens": 12,
        "cached_tokens": 0,
        "by_model": {"gpt-5.1": 28, "gpt-5.1-mini": 14},
    }
    assert round_tripped["blackboard"]["facts"]
    assert round_tripped["blackboard"]["artifacts"][0]["path"] == "scores.csv"


def test_the_summary_names_the_workspace(tmp_path: Path, sandboxes: list[FakeSandbox]) -> None:
    # A run nobody can find the output of is a run that did not happen.
    result = run_task("task", RunConfig(workspace=tmp_path), chat=ScriptedChat(plan=_plan_json()))

    # Assert
    assert str(tmp_path.resolve()) in result.summary()
    assert "tokens" in result.summary()


def test_elapsed_time_is_recorded(tmp_path: Path, sandboxes: list[FakeSandbox]) -> None:
    # Act
    result = run_task("task", RunConfig(workspace=tmp_path), chat=ScriptedChat(plan=_plan_json()))

    # Assert — bounded above so adding instead of subtracting monotonic timestamps fails.
    assert 0.0 <= result.elapsed_sec < 60.0
    assert result.task == "task"


def test_a_shared_usage_counter_sees_every_tier(
    tmp_path: Path, sandboxes: list[FakeSandbox]
) -> None:
    # Act
    result = run_task("task", RunConfig(workspace=tmp_path), chat=ScriptedChat(plan=_plan_json()))

    # Assert
    assert isinstance(result.usage, Usage)
    assert set(result.usage.by_model) == {"gpt-5.1", "gpt-5.1-mini"}


def test_environment_variables_reach_the_container(
    tmp_path: Path, sandboxes: list[FakeSandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CROSSBAR_API_KEY", raising=False)
    # Arrange: an NCBI key belongs in the sandbox, never in the code.
    config = RunConfig(workspace=tmp_path, environment={"NCBI_API_KEY": "k"})

    # Act
    run_task("task", config, chat=ScriptedChat(plan=_plan_json()))

    # Assert
    assert sandboxes[0].config.environment == {"NCBI_API_KEY": "k"}
    assert sandboxes[0].config.crossbar_socket_dir is None


def test_a_supplied_blackboard_is_the_one_the_run_uses(
    tmp_path: Path, sandboxes: list[FakeSandbox]
) -> None:
    # Holding the blackboard is how a caller steers a run already in flight.
    board = Blackboard()

    # Act
    result = run_task(
        "task",
        RunConfig(workspace=tmp_path),
        chat=ScriptedChat(plan=_plan_json()),
        blackboard=board,
    )

    # Assert
    assert result.report.blackboard is board
    assert board.facts


def test_a_steer_given_before_the_run_reaches_the_agent(
    tmp_path: Path, sandboxes: list[FakeSandbox]
) -> None:
    # Arrange
    board = Blackboard()
    board.steer("Use the 2024 release.")
    chat = ScriptedChat(plan=_plan_json())

    # Act
    run_task("task", RunConfig(workspace=tmp_path), chat=chat, blackboard=board)

    # Assert — it lands in the agent's prompt, not just in the record.
    agent_prompt = next(msgs for model, msgs in chat.calls if "final_answer" in msgs[0].content)
    assert "Use the 2024 release." in "\n".join(m.content for m in agent_prompt)


class TestARunSomeoneIsWatching:
    """Budgets tuned on a batch benchmark were handed to a browser.

    The seven-task benchmark gives a run an hour and a node 900s, because
    one of its cases legitimately co-folds a protein for twenty minutes.
    The web server built its RunConfig with workspace and image only, so
    every one of those numbers came along: "analyse human p53" took 15.2
    minutes, of which the sandbox was idle for 11, and the attempt before
    it spent 27 minutes failing the same node twice at full length.

    The numbers are not wrong, they are for a different thing. A person
    watching a browser will not wait a quarter of an hour to find out
    that a request was too big, and would rather be told in two minutes.

    Lowering the run budget is enough on its own: the planner already
    refuses a plan whose critical path outlasts the run, so a smaller
    budget propagates into smaller nodes without anything else changing.
    """

    def test_an_interactive_run_is_far_shorter_than_a_batch_one(self) -> None:
        from bioagents.core.run import RunConfig

        interactive = RunConfig.interactive()

        assert interactive.budget_sec < RunConfig().budget_sec / 4

    def test_it_allows_fewer_cells_per_node(self) -> None:
        from bioagents.core.run import RunConfig

        assert RunConfig.interactive().max_steps < RunConfig().max_steps

    def test_the_batch_default_is_untouched(self) -> None:
        # The benchmark must keep the budget it was measured with.
        from bioagents.core.run import DEFAULT_RUN_BUDGET_SEC, RunConfig

        assert RunConfig().budget_sec == DEFAULT_RUN_BUDGET_SEC

    def test_the_wait_is_configurable_because_it_is_a_matter_of_taste(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from bioagents.core import run as run_module

        monkeypatch.setenv("BIOAGENTS_INTERACTIVE_BUDGET_SEC", "120")

        assert run_module.RunConfig.interactive().budget_sec == 120.0

    def test_a_nonsense_budget_is_refused_rather_than_silently_ignored(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from bioagents.core import run as run_module

        monkeypatch.setenv("BIOAGENTS_INTERACTIVE_BUDGET_SEC", "not-a-number")

        with pytest.raises(ValueError, match="BIOAGENTS_INTERACTIVE_BUDGET_SEC"):
            run_module.RunConfig.interactive()

    def test_workspace_and_image_still_come_from_the_caller(self, tmp_path: Path) -> None:
        from bioagents.core.run import RunConfig

        config = RunConfig.interactive(workspace=tmp_path, image="some-image")

        assert config.workspace == tmp_path
        assert config.image == "some-image"


def test_requirements_block_formats_deduplicated_patterns() -> None:
    assert requirements_block(["*.csv", "plot.png", "*.csv"]) == (
        "\n\nThis run is judged on the files it leaves in /workspace. It must "
        "produce at least one file matching each of these patterns: "
        "*.csv, plot.png. Declare them as deliverables on whichever node produces them."
    )


def test_run_task_wires_default_chat_gpus_budgets_and_logs_summary(
    tmp_path: Path,
    sandboxes: list[FakeSandbox],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Arrange — chat=None constructs LitellmChat; deliverables reach the planner;
    # gpus, budget_sec, max_workers, and max_steps are forwarded; plan/time/usage are logged.
    scripted = ScriptedChat(plan=_plan_json())
    monkeypatch.setattr("bioagents.core.run.LitellmChat", lambda: scripted)

    captured_scheduler_kwargs: dict[str, Any] = {}
    captured_executor_kwargs: dict[str, Any] = {}
    real_scheduler = __import__("bioagents.core.run", fromlist=["Scheduler"]).Scheduler
    real_code_executor = __import__("bioagents.core.run", fromlist=["code_executor"]).code_executor

    def spy_scheduler(*args: Any, **kwargs: Any) -> Any:
        captured_scheduler_kwargs.update(kwargs)
        return real_scheduler(*args, **kwargs)

    def spy_code_executor(*args: Any, **kwargs: Any) -> Any:
        captured_executor_kwargs.update(kwargs)
        return real_code_executor(*args, **kwargs)

    monkeypatch.setattr("bioagents.core.run.Scheduler", spy_scheduler)
    monkeypatch.setattr("bioagents.core.run.code_executor", spy_code_executor)

    cfg = RunConfig(
        workspace=tmp_path,
        gpus="on",
        budget_sec=120.0,
        max_workers=2,
        max_steps=5,
        deliverables=("scores.csv",),
    )

    # Act
    with caplog.at_level(logging.INFO, logger="bioagents.core.run"):
        result = run_task("dock ligands", cfg)

    # Assert — planner saw requirements, budget, and non-default step cap;
    # synthesizer saw the raw task.
    planner_prompt = scripted.calls[0][1][-1].content
    assert "dock ligands" in planner_prompt
    assert "scores.csv" in planner_prompt
    assert "120s" in planner_prompt
    assert "5 code cells" in planner_prompt
    synth_prompt = scripted.calls[-1][1][-1].content
    assert "Task: dock ligands" in synth_prompt

    # Config wiring.
    assert sandboxes[0].config.gpus == "on"
    assert captured_scheduler_kwargs["budget_sec"] == 120.0
    assert captured_scheduler_kwargs["max_workers"] == 2
    assert captured_scheduler_kwargs["workspace"] == tmp_path.resolve()
    assert captured_executor_kwargs["max_steps"] == 5

    # Structured run summary logs.
    assert f"plan: {result.graph.summary()}" in caplog.messages
    assert any(
        msg.startswith("time: ")
        and " wall = " in msg
        and " model (" in msg
        and " sandbox (" in msg
        and " other" in msg
        for msg in caplog.messages
    )
    assert f"usage: {result.usage.summary()}" in caplog.messages

    # Non-zero model and sandbox shares are formatted as percentages (share * 100).
    class _TimedChat(ScriptedChat):
        def __call__(
            self, messages: Sequence[Message], *, model: str, timeout: float = 180.0
        ) -> Reply:
            r = super().__call__(messages, model=model, timeout=timeout)
            return Reply(
                text=r.text,
                model=r.model,
                prompt_tokens=r.prompt_tokens,
                completion_tokens=r.completion_tokens,
                elapsed_sec=0.5,
            )

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="bioagents.core.run"):
        timed_result = run_task(
            "timed",
            RunConfig(workspace=tmp_path),
            chat=_TimedChat(plan=_plan_json()),
        )
    split = timed_result.usage.breakdown(timed_result.elapsed_sec)
    assert (
        f"time: {split['wall_sec']:.0f}s wall = {split['model_sec']:.0f}s model "
        f"({split['model_share'] * 100:.0f}%) + {split['sandbox_sec']:.0f}s sandbox "
        f"({split['sandbox_share'] * 100:.0f}%) + {split['other_sec']:.0f}s other"
    ) in caplog.messages


def test_run_task_forwards_budget_to_planner(tmp_path: Path, sandboxes: list[FakeSandbox]) -> None:
    # A plan whose critical path exceeds RunConfig.budget_sec is rejected by
    # plan_run before execution starts.
    too_long = json.dumps(
        {
            "goal": "g",
            "nodes": [
                {
                    "id": "a",
                    "role": "coder",
                    "goal": "g",
                    "budget_sec": 500,
                    "deliverables": ["*.csv"],
                }
            ],
        }
    )
    fits = _plan_json()  # budget_sec = 60

    class TwoStepPlanChat(ScriptedChat):
        def __init__(self) -> None:
            super().__init__(plan=fits)
            self._plans = [too_long, fits]

        def __call__(
            self, messages: Sequence[Message], *, model: str, timeout: float = 180.0
        ) -> Reply:
            if "You plan computational biology work" in messages[0].content:
                self.plan = self._plans.pop(0)
            return super().__call__(messages, model=model, timeout=timeout)

    chat = TwoStepPlanChat()
    result = run_task("task", RunConfig(workspace=tmp_path, budget_sec=200.0), chat=chat)

    assert result.ok
    assert result.graph.critical_path_sec == 60.0
    assert result.usage.calls == 4  # 2 plan attempts + 1 execute + 1 report


def test_crossbar_proxy_starts_mounts_and_closes_without_leaking_secrets(
    tmp_path: Path, sandboxes: list[FakeSandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    """CROSSBAR_API_KEY and LLM/admin secrets must never enter SandboxConfig.environment."""
    monkeypatch.setenv("CROSSBAR_API_KEY", "cb_host_secret")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-secret")
    monkeypatch.setenv("BIOAGENTS_ADMIN_PASSWORD", "admin-pw")

    started_proxies: list[Any] = []

    class FakeProxy:
        def __init__(self, *, api_key: str, base_url: str | None = None) -> None:
            self.api_key = api_key
            self.base_url = base_url
            self.socket_dir = tmp_path / "proxy_sock"
            self.started = 0
            self.closed = 0
            started_proxies.append(self)

        def start(self) -> Path:
            self.started += 1
            return self.socket_dir / "crossbar.sock"

        def close(self) -> None:
            self.closed += 1

    monkeypatch.setattr("bioagents.core.run.CrossbarProxy", FakeProxy)

    result = run_task("task", RunConfig(workspace=tmp_path), chat=ScriptedChat(plan=_plan_json()))

    assert result.ok
    assert len(started_proxies) == 1
    assert started_proxies[0].api_key == "cb_host_secret"
    assert started_proxies[0].started == 1
    assert started_proxies[0].closed == 1
    assert sandboxes[0].config.crossbar_socket_dir == tmp_path / "proxy_sock"
    for forbidden in (
        "CROSSBAR_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "BIOAGENTS_ADMIN_PASSWORD",
    ):
        assert forbidden not in sandboxes[0].config.environment


def test_crossbar_proxy_closes_when_sandbox_start_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CROSSBAR_API_KEY", "cb_host_secret")
    closed = []

    class FakeProxy:
        def __init__(self, *, api_key: str, base_url: str | None = None) -> None:
            del api_key, base_url
            self.socket_dir = tmp_path / "proxy_sock"

        def start(self) -> Path:
            return self.socket_dir / "crossbar.sock"

        def close(self) -> None:
            closed.append(1)

    def failing_sandbox(config: Any) -> FakeSandbox:
        box = FakeSandbox(config)
        box.fail_on_start = True
        return box

    monkeypatch.setattr("bioagents.core.run.CrossbarProxy", FakeProxy)
    monkeypatch.setattr("bioagents.core.run.Sandbox", failing_sandbox)

    with pytest.raises(RuntimeError, match="docker is not running"):
        run_task("task", RunConfig(workspace=tmp_path), chat=ScriptedChat(plan=_plan_json()))

    assert closed == [1]
