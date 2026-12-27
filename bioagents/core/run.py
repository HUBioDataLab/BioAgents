"""One function that runs a task end to end.

plan once, schedule deterministically, execute in one shared sandbox, verify
against the workspace, synthesize from the blackboard. Two LLM calls bracket a
middle that has no model in it.

The whole pipeline is here, in one readable function, because the previous
equivalent was spread across a LangGraph state machine, a supervisor node, a
router, twenty near-identical agent modules and a streaming wrapper, and no
one file said what a run actually did.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bioagents.core.agent import DEFAULT_MAX_STEPS, code_executor
from bioagents.core.blackboard import Blackboard
from bioagents.core.llm import LitellmChat, Usage
from bioagents.core.planner import plan_run, synthesize
from bioagents.core.scheduler import DEFAULT_MAX_WORKERS, DEFAULT_RUN_BUDGET_SEC, Scheduler
from bioagents.core.verify import deliverables_verifier
from bioagents.sandbox.container import DEFAULT_IMAGE, Sandbox, SandboxConfig
from bioagents.sandbox.crossbar_proxy import CrossbarProxy

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from bioagents.core.llm import Chat
    from bioagents.core.plan import TaskGraph
    from bioagents.core.scheduler import RunReport

logger = logging.getLogger(__name__)


@dataclass
class RunResult:
    """Everything one run produced."""

    task: str
    answer: str
    graph: TaskGraph
    report: RunReport
    usage: Usage
    workspace: Path
    elapsed_sec: float

    @property
    def ok(self) -> bool:
        return self.report.ok

    def summary(self) -> str:
        return f"{self.report.summary()} | {self.usage.summary()} | workspace {self.workspace}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "answer": self.answer,
            "ok": self.ok,
            "elapsed_sec": self.elapsed_sec,
            "workspace": str(self.workspace),
            "plan": self.graph.to_dict(),
            "report": self.report.to_dict(),
            "usage": {
                "calls": self.usage.calls,
                "prompt_tokens": self.usage.prompt_tokens,
                "completion_tokens": self.usage.completion_tokens,
                "cached_tokens": self.usage.cached_tokens,
                "by_model": dict(self.usage.by_model),
            },
            "time": self.usage.breakdown(self.elapsed_sec),
            "blackboard": self.report.blackboard.to_dict(),
        }


#: Seconds a run gets when someone is watching it happen. The batch
#: default is an hour because one benchmark case legitimately folds a
#: protein; a person who has typed a question into a browser will not
#: wait that long to be told the request was too big. Overridable with
#: ``BIOAGENTS_INTERACTIVE_BUDGET_SEC``, because how long a person will
#: wait is a matter of taste and not something this file can know.
INTERACTIVE_RUN_BUDGET_SEC = 300.0

#: Cells one node may run in an interactive run. The batch figure buys a
#: node room to recover from its own mistakes; here it mostly buys the
#: person a longer wait for the same answer.
INTERACTIVE_MAX_STEPS = 6


def _interactive_budget() -> float:
    """``BIOAGENTS_INTERACTIVE_BUDGET_SEC``, or the default.

    Raises:
        ValueError: when the variable is set to something that is not a
            positive number. Falling back silently would leave someone
            wondering why their setting did nothing.
    """
    raw = (os.getenv("BIOAGENTS_INTERACTIVE_BUDGET_SEC") or "").strip()
    if not raw:
        return INTERACTIVE_RUN_BUDGET_SEC
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(
            f"BIOAGENTS_INTERACTIVE_BUDGET_SEC={raw!r} is not a number of seconds"
        ) from None
    if value <= 0:
        raise ValueError(f"BIOAGENTS_INTERACTIVE_BUDGET_SEC={raw!r} must be positive")
    return value


@dataclass
class RunConfig:
    """How a run is set up."""

    workspace: Path = field(default_factory=lambda: Path("runs") / time.strftime("%Y%m%d-%H%M%S"))
    image: str = DEFAULT_IMAGE
    budget_sec: float = DEFAULT_RUN_BUDGET_SEC
    max_workers: int = DEFAULT_MAX_WORKERS
    max_steps: int = DEFAULT_MAX_STEPS
    #: "auto" (the default, via BIOAGENTS_GPUS), "on" or "off". A run that
    #: trains a model or folds a protein on the CPU of a machine with an idle
    #: GPU is the most expensive thing this system can do.
    gpus: bool | str | None = None
    environment: dict[str, str] = field(default_factory=dict)
    plan: TaskGraph | None = None

    @classmethod
    def interactive(cls, **overrides: Any) -> RunConfig:
        """A run for someone who is waiting for it.

        Only the budget and the step cap change. That is enough: the
        planner already refuses a plan whose critical path outlasts the
        run, so a shorter run propagates into smaller nodes on its own,
        and a request too big to answer quickly is said to be too big
        instead of being discovered to be at minute fifteen.
        """
        budget = _interactive_budget()
        return cls(
            budget_sec=overrides.pop("budget_sec", budget),
            max_steps=overrides.pop("max_steps", INTERACTIVE_MAX_STEPS),
            **overrides,
        )

    #: Glob patterns the run will be judged on. Stated to the planner rather
    #: than kept by the caller: the benchmark used to grade on a file list the
    #: agent was never shown, so a run could do all the work asked of it and
    #: still be marked incomplete for a figure nobody mentioned.
    deliverables: tuple[str, ...] = ()


def requirements_block(deliverables: Sequence[str]) -> str:
    """The sentence that tells an agent what counts as finished."""
    wanted = list(dict.fromkeys(pattern.strip() for pattern in deliverables if pattern.strip()))
    if not wanted:
        return ""
    return (
        "\n\nThis run is judged on the files it leaves in /workspace. It must "
        "produce at least one file matching each of these patterns: "
        + ", ".join(wanted)
        + ". Declare them as deliverables on whichever node produces them."
    )


def task_with_requirements(task: str, deliverables: Sequence[str]) -> str:
    """*task* with its required files appended, or unchanged when there are none."""
    return task + requirements_block(deliverables)


def _start_crossbar_proxy() -> CrossbarProxy | None:
    """Start the host-side read-only CROssBAR proxy when ``CROSSBAR_API_KEY`` is set."""
    api_key = (os.getenv("CROSSBAR_API_KEY") or "").strip()
    if not api_key:
        return None
    base_url = (os.getenv("CROSSBAR_BASE_URL") or "").strip() or None
    proxy = CrossbarProxy(api_key=api_key, base_url=base_url)
    proxy.start()
    return proxy


def run_task(
    task: str,
    config: RunConfig | None = None,
    *,
    chat: Chat | None = None,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
    blackboard: Blackboard | None = None,
) -> RunResult:
    """Plan, execute and report on *task*.

    Args:
        task: The user's question, as they asked it.
        config: Workspace, image, budgets. Defaults to a timestamped workspace.
        chat: Model access. Defaults to litellm.
        on_event: Receives every scheduler and agent event, so a UI can follow
            along without this function knowing a UI exists.
        blackboard: Supply one to hold a reference while the run is going —
            that is how a caller steers a run in flight, since
            :meth:`Blackboard.steer` reaches every node started after it.

    Returns:
        A :class:`RunResult`. Note ``ok`` is false when any node failed: a
        partial run is reported as partial, not dressed up as a success.
    """
    settings = config or RunConfig()
    model = chat if chat is not None else LitellmChat()
    usage = Usage()
    workspace = Path(settings.workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    stated = task_with_requirements(task, settings.deliverables)
    graph = settings.plan or plan_run(
        model, stated, usage=usage, budget_sec=settings.budget_sec, max_steps=settings.max_steps
    )
    logger.info("plan: %s", graph.summary())
    if on_event is not None:
        on_event("plan_ready", {"plan": graph.to_dict(), "summary": graph.summary()})

    board = blackboard if blackboard is not None else Blackboard()
    crossbar_proxy = _start_crossbar_proxy()
    try:
        sandbox = Sandbox(
            SandboxConfig(
                image=settings.image,
                workspace=workspace,
                environment=dict(settings.environment),
                gpus=settings.gpus,
                crossbar_socket_dir=(
                    crossbar_proxy.socket_dir if crossbar_proxy is not None else None
                ),
            )
        )
        try:
            sandbox.start()
            report = Scheduler(
                graph,
                code_executor(
                    model, sandbox, usage=usage, max_steps=settings.max_steps, on_event=on_event
                ),
                verifier=deliverables_verifier(workspace),
                blackboard=board,
                budget_sec=settings.budget_sec,
                max_workers=settings.max_workers,
                workspace=workspace,
                on_event=on_event,
            ).run()
        finally:
            # The container goes away; the workspace is what the run leaves behind.
            sandbox.close()
    finally:
        if crossbar_proxy is not None:
            crossbar_proxy.close()

    answer = synthesize(
        model,
        task,
        board,
        usage=usage,
        failures=tuple(report.failed) + tuple(report.skipped),
        workspace=workspace,
    )
    if on_event is not None:
        on_event("answer", {"text": answer})

    elapsed = time.monotonic() - started
    # Logged every run, not only when someone goes looking: "slower than the
    # single-agent baseline" is only actionable once you know which of the
    # three it was.
    split = usage.breakdown(elapsed)
    logger.info(
        "time: %.0fs wall = %.0fs model (%.0f%%) + %.0fs sandbox (%.0f%%) + %.0fs other",
        split["wall_sec"],
        split["model_sec"],
        split["model_share"] * 100,
        split["sandbox_sec"],
        split["sandbox_share"] * 100,
        split["other_sec"],
    )
    # Alongside it, what was spent. The cached share is the one number that
    # says whether the prompt prefix is doing its job: a run whose biokit
    # reference and role notes are re-read uncached on every call pays for
    # them in both money and latency.
    logger.info("usage: %s", usage.summary())

    return RunResult(
        task=task,
        answer=answer,
        graph=graph,
        report=report,
        usage=usage,
        workspace=workspace,
        elapsed_sec=elapsed,
    )


__all__ = [
    "RunConfig",
    "RunResult",
    "requirements_block",
    "run_task",
    "task_with_requirements",
]
