"""Running a benchmark use case on the v2 runtime.

This produces the same :class:`RunResult` the v1 runner produced, so the v1
and OpenCode numbers in ``runs/`` stay directly comparable: same use cases,
same judge, same deliverable check, different engine underneath.

The mapping needs one honest note. v1 counted *tool calls* — a model turn that
filled in a JSON schema. v2 agents write Python, so one "call" here is one
executed cell, which may do the work of two hundred v1 tool calls (the
190-variant scan that v1 issued as 190 turns is one `for` loop here). The
counts are therefore not comparable as effort; wall-clock and tokens are, and
those are the ones the benchmark was actually arguing about.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bioagents.benchmarks.use_case_models import (
    AgentStep,
    FailureMode,
    RunResult,
    TokenUsage,
    ToolCallRecord,
)
from bioagents.core.run import RunConfig, run_task
from bioagents.core.verify import find_deliverables

if TYPE_CHECKING:
    from bioagents.benchmarks.use_case_models import ExperimentConfig, UseCase
    from bioagents.core.llm import Chat

logger = logging.getLogger(__name__)

#: Where a run's workspace is created when the caller does not say.
DEFAULT_WORKSPACE_ROOT = Path("experiment_runs") / "workspaces"

#: Preview length for a recorded cell, matching the v1 runner's previews.
PREVIEW_CHARS = 400


class _Recorder:
    """Turns the run's event stream into benchmark records."""

    def __init__(self) -> None:
        self.cells: list[ToolCallRecord] = []
        self.steps: list[AgentStep] = []
        self.flow: list[str] = []
        self.failures: list[str] = []
        self._started: dict[str, float] = {}
        self._roles: dict[str, str] = {}
        self._pending: dict[str, list[dict[str, Any]]] = {}

    def __call__(self, kind: str, payload: dict[str, Any]) -> None:
        node_id = str(payload.get("node_id") or "")
        if kind == "node_started":
            role = str(payload.get("role") or "agent")
            self._started[node_id] = time.monotonic()
            self._roles[node_id] = role
            self._pending[node_id] = []
            self.flow.append(role)
        elif kind == "code":
            self.cells.append(
                ToolCallRecord(
                    tool_name=f"{self._roles.get(node_id, 'agent')}:python",
                    args={"node": node_id, "step": payload.get("step")},
                    result_preview=str(payload.get("code") or "")[:PREVIEW_CHARS],
                    tool_call_id=f"{node_id}-{payload.get('step')}",
                )
            )
            self._pending.setdefault(node_id, []).append(
                {"step": payload.get("step"), "code": str(payload.get("code") or "")}
            )
        elif kind == "node_skipped":
            self.failures.append(f"{node_id}: skipped ({payload.get('reason')})")
        elif kind in {"node_finished", "node_failed"}:
            if kind == "node_failed":
                self.failures.append(f"{node_id}: {payload.get('detail')}")
            self.steps.append(
                AgentStep(
                    step=len(self.steps) + 1,
                    agent=self._roles.get(node_id, "agent"),
                    elapsed_ms=(time.monotonic() - self._started.get(node_id, time.monotonic()))
                    * 1000.0,
                    routing_decision=kind,
                    internal_steps=self._pending.pop(node_id, []),
                )
            )


def _failure_mode(ok: bool, missing: list[str], *, crashed: bool) -> FailureMode:
    """A run that died is not the same as a run that finished badly."""
    if crashed:
        return FailureMode.EXCEPTION
    if not ok or missing:
        return FailureMode.INCOMPLETE
    return FailureMode.COMPLETED


def run_use_case_v2(
    use_case: UseCase,
    config: ExperimentConfig | None = None,
    *,
    chat: Chat | None = None,
    workspace_root: Path | str | None = None,
    image: str | None = None,
) -> RunResult:
    """Run one use case on the v2 runtime and score it the v1 way.

    A crash is reported as a failed run rather than raised, so one bad case
    cannot end a seven-case sweep — the v1 runner's behaviour, kept.
    """
    root = Path(workspace_root or DEFAULT_WORKSPACE_ROOT)
    workspace = root / f"{use_case.id}-{time.strftime('%Y%m%d-%H%M%S')}"
    recorder = _Recorder()
    started_wall = time.time()
    started = time.monotonic()

    # The use case's expected files are what the run is scored on, so the
    # run is told. Grading on an unstated requirement measures whether the
    # model guessed the grader, not whether it did the work.
    run_config = RunConfig(
        workspace=workspace, deliverables=tuple(use_case.expected_output_files or ())
    )
    if config is not None and config.timeout:
        run_config.budget_sec = float(config.timeout)
    if image:
        run_config.image = image

    crashed = False
    error: str | None = None
    answer = ""
    ok = False
    usage = TokenUsage()
    breakdown: dict[str, float] = {}
    try:
        result = run_task(use_case.prompt, run_config, chat=chat, on_event=recorder)
    except Exception as exc:  # one bad case must not end a seven-case sweep
        logger.exception("use case %s raised", use_case.id)
        error = f"{type(exc).__name__}: {exc}"
        crashed = True
        elapsed = time.monotonic() - started
    else:
        answer = result.answer
        ok = result.ok
        elapsed = result.elapsed_sec
        usage = TokenUsage(
            input_tokens=result.usage.prompt_tokens,
            output_tokens=result.usage.completion_tokens,
            total_tokens=result.usage.total_tokens,
            cached_tokens=result.usage.cached_tokens,
            calls=result.usage.calls,
            # A run with an unpriced call has a floor, not a cost. Recording
            # the floor as the cost would put a number in a comparison table
            # that nobody could stand behind.
            cost_usd=(None if result.usage.unpriced_calls else result.usage.cost_usd),
        )
        breakdown = result.usage.breakdown(elapsed)

    if not crashed and not ok and recorder.failures:
        # Without this the benchmark record said a run failed and gave no
        # reason at all, which is the one thing a failed run must not do.
        error = "; ".join(recorder.failures)

    found = find_deliverables(workspace, use_case.expected_output_files, since=started_wall)
    missing = [pattern for pattern, paths in found.items() if not paths]
    if missing and not crashed:
        logger.info("use case %s is missing %s", use_case.id, ", ".join(missing))

    return RunResult(
        use_case_id=use_case.id,
        use_case_name=use_case.name,
        prompt=use_case.prompt,
        execution_time=elapsed,
        total_steps=len(recorder.steps),
        workflow_completed=ok and not missing and not crashed,
        agent_flow=list(recorder.flow),
        tool_calls=list(recorder.cells),
        final_messages=[answer] if answer else [],
        raw_output=answer or None,
        error_message=error,
        failure_mode=_failure_mode(ok, missing, crashed=crashed),
        token_usage=usage,
        agent_steps=list(recorder.steps),
        missing_deliverables=missing,
        time_breakdown=breakdown,
    )


__all__ = ["DEFAULT_WORKSPACE_ROOT", "run_use_case_v2"]
