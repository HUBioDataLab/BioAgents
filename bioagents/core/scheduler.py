"""Deterministic execution of a task graph. No LLM anywhere in this file.

The previous system's supervisor was an LLM that, after every single step,
decided which agent should run next. That cost a strong-model turn per step
and — far worse — made parallelism impossible, because one decision yields one
next step. A plan with four independent lookups paid four sequential round
trips to discover what the graph already said.

Here the graph says it. The scheduler dispatches *every* ready node at once,
retries a failed node with the reason attached, skips what a failure has made
impossible instead of running it anyway, and refuses to start a node it cannot
fund. All of that is arithmetic, so it is fast, free and reproducible.

Budgets are owned here, in one place. The previous tree had deadline logic in
the agent loop, the tool wrapper and the executor, and they disagreed: a tool
could be killed by one while another still believed it had minutes left.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

from bioagents.core.blackboard import Blackboard

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from bioagents.core.plan import Node, TaskGraph

logger = logging.getLogger(__name__)

#: Nodes dispatched at once. The cap is about the host's containers and API
#: rate limits, not about the plan — a wider layer simply queues.
DEFAULT_MAX_WORKERS = 6

#: Whole-run wall-clock budget.
DEFAULT_RUN_BUDGET_SEC = 3600.0

#: Clock jitter and event-listener overhead tolerated between starting a run
#: and dispatching a ready node. A plan whose node budget equals the run
#: budget (including :func:`~bioagents.core.plan.single_node_plan`) otherwise
#: misses ``node.budget_sec <= remaining`` by milliseconds and is skipped
#: unfunded with zero seconds spent.
DISPATCH_GRACE_SEC = 1.0

Status = Literal["ok", "failed", "skipped", "unfunded"]


@dataclass(frozen=True)
class ProducedFile:
    """A file a node left behind, with a line on what is in it."""

    path: str
    summary: str = ""


@dataclass(frozen=True)
class NodeResult:
    """What an executor reports for one attempt."""

    ok: bool
    summary: str
    detail: str = ""
    #: What the node actually wrote, when a verifier looked. Empty otherwise:
    #: an executor reports prose, and prose is what the benchmark's worst
    #: failures were made of.
    files: tuple[ProducedFile, ...] = ()


class Executor(Protocol):
    """Runs one node. Implemented by the agent layer; stubbed in tests."""

    def __call__(self, node: Node, context: str, *, budget: float) -> NodeResult: ...


class Verifier(Protocol):
    """Judges whether a node really produced what it promised."""

    def __call__(self, node: Node, *, started_at: float) -> NodeResult: ...


@dataclass(frozen=True)
class Outcome:
    """The scheduler's final word on one node."""

    node_id: str
    role: str
    status: Status
    attempts: int
    elapsed_sec: float
    detail: str

    @property
    def ok(self) -> bool:
        return self.status == "ok"


@dataclass
class RunReport:
    """What happened, in a form a UI or a benchmark grader can read."""

    outcomes: tuple[Outcome, ...]
    elapsed_sec: float
    blackboard: Blackboard
    budget_exhausted: bool = False

    @property
    def completed(self) -> tuple[str, ...]:
        return tuple(o.node_id for o in self.outcomes if o.status == "ok")

    @property
    def failed(self) -> tuple[str, ...]:
        return tuple(o.node_id for o in self.outcomes if o.status == "failed")

    @property
    def skipped(self) -> tuple[str, ...]:
        return tuple(o.node_id for o in self.outcomes if o.status in ("skipped", "unfunded"))

    @property
    def ok(self) -> bool:
        """True when every node finished. A partial run is not a success."""
        return bool(self.outcomes) and all(o.ok for o in self.outcomes)

    def summary(self) -> str:
        return (
            f"{len(self.completed)}/{len(self.outcomes)} nodes completed in "
            f"{self.elapsed_sec:.0f}s"
            + (f", {len(self.failed)} failed" if self.failed else "")
            + (f", {len(self.skipped)} skipped" if self.skipped else "")
            + (" — run budget exhausted" if self.budget_exhausted else "")
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "elapsed_sec": self.elapsed_sec,
            "budget_exhausted": self.budget_exhausted,
            "outcomes": [
                {
                    "node_id": o.node_id,
                    "role": o.role,
                    "status": o.status,
                    "attempts": o.attempts,
                    "elapsed_sec": o.elapsed_sec,
                    "detail": o.detail,
                }
                for o in self.outcomes
            ],
        }


@dataclass
class _State:
    """Mutable bookkeeping for one run."""

    done: set[str] = field(default_factory=set)
    running: set[str] = field(default_factory=set)
    settled: dict[str, Outcome] = field(default_factory=dict)
    attempts: dict[str, int] = field(default_factory=dict)


class Scheduler:
    """Executes a :class:`~bioagents.core.plan.TaskGraph`.

    Args:
        graph: The plan.
        executor: Runs one node. The agent layer supplies this.
        verifier: Checks a node's deliverables after it reports success. A
            node that fails verification is re-queued with the reason, which
            is the replacement for the old pattern-matching loop guard.
        blackboard: Shared state. Created if not given.
        budget_sec: Whole-run wall clock.
        max_workers: Nodes in flight at once.
        on_event: Called with ``(kind, payload)`` for every state change, so
            the UI sees progress without the scheduler knowing about the UI.
    """

    def __init__(
        self,
        graph: TaskGraph,
        executor: Executor,
        *,
        verifier: Verifier | None = None,
        blackboard: Blackboard | None = None,
        budget_sec: float = DEFAULT_RUN_BUDGET_SEC,
        max_workers: int = DEFAULT_MAX_WORKERS,
        workspace: Path | str | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if budget_sec <= 0:
            raise ValueError("budget_sec must be positive")
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        self.graph = graph
        self.executor = executor
        self.verifier = verifier
        self.blackboard = blackboard if blackboard is not None else Blackboard()
        self.budget_sec = budget_sec
        self.max_workers = max_workers
        #: Only to show a produced file by its name in the workspace rather
        #: than by an absolute path nobody downstream can use.
        self.workspace = workspace
        self.on_event = on_event
        self.clock = clock

    # -- events ---------------------------------------------------------

    def _emit(self, kind: str, **payload: Any) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(kind, payload)
        except Exception:
            # A broken UI listener must not take the run down with it.
            logger.exception("event listener failed for %r", kind)

    # -- the loop -------------------------------------------------------

    def run(self) -> RunReport:
        """Execute the whole graph and return what happened."""
        started = self.clock()
        deadline = started + self.budget_sec
        state = _State()
        exhausted = False

        self._emit("run_started", goal=self.graph.goal, plan=self.graph.summary())

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            inflight: dict[Future[Outcome], Node] = {}
            while len(state.settled) < len(self.graph.nodes):
                ready = [
                    node
                    for node in self.graph.ready(state.done)
                    if node.id not in state.settled and node.id not in state.running
                ]
                dispatched, unfunded = self._dispatch(pool, ready, deadline, state)
                exhausted = exhausted or unfunded
                inflight.update(dispatched)

                if not inflight:
                    # Nothing running and nothing dispatchable: whatever is
                    # left is blocked behind a failure or unfundable.
                    self._settle_blocked(state)
                    break

                # Re-plan as soon as *any* node finishes, not when the whole
                # layer does. A straggler must not hold back a node whose own
                # dependency is already satisfied.
                finished, _ = wait(set(inflight), return_when=FIRST_COMPLETED)
                for future in finished:
                    node = inflight.pop(future)
                    state.running.discard(node.id)
                    self._collect(node, future, state)

        elapsed = self.clock() - started
        report = RunReport(
            outcomes=tuple(
                state.settled[node.id] for node in self.graph.nodes if node.id in state.settled
            ),
            elapsed_sec=elapsed,
            blackboard=self.blackboard,
            budget_exhausted=exhausted,
        )
        self._emit("run_finished", summary=report.summary(), ok=report.ok)
        return report

    def _dispatch(
        self,
        pool: ThreadPoolExecutor,
        ready: Sequence[Node],
        deadline: float,
        state: _State,
    ) -> tuple[dict[Future[Outcome], Node], bool]:
        """Submit every ready node that can be funded. Returns what went out."""
        dispatched: dict[Future[Outcome], Node] = {}
        unfunded = False

        for node in ready:
            remaining = deadline - self.clock()
            if remaining <= 0 or node.budget_sec > remaining + DISPATCH_GRACE_SEC:
                # Refused rather than started and killed: a container begun
                # with no budget is pure cost. The old tree started them.
                state.settled[node.id] = Outcome(
                    node_id=node.id,
                    role=node.role,
                    status="unfunded",
                    attempts=0,
                    elapsed_sec=0.0,
                    detail=(
                        f"needs {node.budget_sec:.0f}s but only {max(remaining, 0):.0f}s "
                        "of the run budget remains"
                    ),
                )
                unfunded = True
                self._emit("node_skipped", node_id=node.id, reason="unfunded")
                continue

            context = self.blackboard.context_for(node, self.graph)
            funded = self._funding(node, remaining)
            self._emit("node_started", node_id=node.id, role=node.role, goal=node.goal)
            state.running.add(node.id)
            dispatched[pool.submit(self._attempt, node, context, self.clock() + funded)] = node

        return dispatched, unfunded

    def _funding(self, node: Node, remaining: float) -> float:
        """How much wall clock this node may actually use.

        The planner's ``budget_sec`` is a guess made before anything ran, and
        a node that stops at that guess inside a run with time to spare is
        pure waste: the first real benchmark run timed out at the planner's
        1200s inside an 1800s run, then redid the work on a retry.

        So a node gets what the plan can spare — everything left over, minus
        what the nodes that must run *after* it will need. Nodes that can run
        beside it reserve nothing, because they share the same wall clock.
        """
        reserved = sum(
            self.graph.by_id[node_id].budget_sec for node_id in self.graph.descendants(node.id)
        )
        return min(remaining, max(node.budget_sec, remaining - reserved))

    def _attempt(self, node: Node, context: str, deadline: float) -> Outcome:
        """Run one node, retrying up to its own attempt budget.

        ``deadline`` is this node's allowance, already reduced by what its
        descendants will need. Each attempt gets whatever is left of it, so a
        node that fails fast still has room to retry while one that fails slow
        does not — which is the right answer in both cases.

        The planner's ``budget_sec`` is deliberately *not* a cap here. It is a
        guess made before anything ran, and the first real benchmark run
        stopped at that guess inside a run with 600s to spare, then redid the
        work. The cap on a runaway node is the run budget and the agent's step
        limit, both of which still apply.
        """
        started = self.clock()
        # The verifier compares against file mtimes, which are wall-clock. The
        # scheduler's own clock is monotonic and injectable for tests, so the
        # two must not be confused: a monotonic value is near zero next to an
        # mtime, and every "was this written during the attempt?" check would
        # silently pass.
        wall_started = time.time()
        detail = ""
        made = 0

        for attempt in range(1, node.max_attempts + 1):
            funded = deadline - self.clock()
            if funded <= 0:
                detail = detail or "the run budget ran out before this node finished"
                break
            made = attempt
            if attempt > 1:
                # Announced when the retry starts, not when an attempt fails:
                # emitted on failure, the last attempt announced a retry that
                # never came, and the UI said "retrying" over a node that
                # had already given up.
                self._emit("node_retry", node_id=node.id, attempt=attempt, reason=detail)
            try:
                result = self.executor(node, context, budget=funded)
            except Exception as exc:  # an executor may raise anything
                logger.exception("node %s raised", node.id)
                result = NodeResult(ok=False, summary=f"{type(exc).__name__}: {exc}")

            produced: tuple[ProducedFile, ...] = ()
            if result.ok and self.verifier is not None:
                verdict = self.verifier(node, started_at=wall_started)
                produced = verdict.files
                if not verdict.ok:
                    # Re-queued with the concrete reason attached. This is what
                    # replaces the loop guard that used to fire on legitimate
                    # polling and sever a live BLAST job.
                    result = NodeResult(ok=False, summary=verdict.summary)

            detail = result.summary
            if result.ok:
                self.blackboard.record(node, result.summary)
                # Named for whoever reads them next. Without this the
                # blackboard's artifact list stayed empty all run, and a
                # downstream node's only way to learn what it had been given
                # was a cell that listed the workspace and read the files.
                for produced_file in produced:
                    self.blackboard.record_artifact(
                        node,
                        produced_file.path,
                        summary=produced_file.summary,
                        workspace=self.workspace,
                    )
                return Outcome(
                    node_id=node.id,
                    role=node.role,
                    status="ok",
                    attempts=attempt,
                    elapsed_sec=self.clock() - started,
                    detail=detail,
                )

            self.blackboard.record_failure(node, result.summary)
            # include_own_history: the next attempt must see why this one
            # failed, or it repeats it verbatim.
            context = self.blackboard.context_for(node, self.graph, include_own_history=True)

        return Outcome(
            node_id=node.id,
            role=node.role,
            status="failed",
            attempts=made,
            elapsed_sec=self.clock() - started,
            detail=detail,
        )

    def _collect(self, node: Node, future: Future[Outcome], state: _State) -> None:
        outcome = future.result()
        state.settled[node.id] = outcome
        state.attempts[node.id] = outcome.attempts
        if outcome.ok:
            state.done.add(node.id)
            self._emit("node_finished", node_id=node.id, detail=outcome.detail)
        else:
            self._emit("node_failed", node_id=node.id, detail=outcome.detail)
            self._skip_descendants(node, state)

    def _skip_descendants(self, node: Node, state: _State) -> None:
        """Mark what this failure made impossible, instead of running it."""
        for blocked in sorted(self.graph.descendants(node.id)):
            if blocked in state.settled:
                continue
            state.settled[blocked] = Outcome(
                node_id=blocked,
                role=self.graph.by_id[blocked].role,
                status="skipped",
                attempts=0,
                elapsed_sec=0.0,
                detail=f"blocked by {node.id}, which failed",
            )
            self._emit("node_skipped", node_id=blocked, reason=f"blocked by {node.id}")

    def _settle_blocked(self, state: _State, *, reason: str = "blocked") -> None:
        for node in self.graph.nodes:
            if node.id not in state.settled:
                state.settled[node.id] = Outcome(
                    node_id=node.id,
                    role=node.role,
                    status="skipped",
                    attempts=0,
                    elapsed_sec=0.0,
                    detail=reason,
                )


__all__ = [
    "DEFAULT_MAX_WORKERS",
    "DEFAULT_RUN_BUDGET_SEC",
    "DISPATCH_GRACE_SEC",
    "Executor",
    "NodeResult",
    "Outcome",
    "RunReport",
    "Scheduler",
    "Verifier",
]
