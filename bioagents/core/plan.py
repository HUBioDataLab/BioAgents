"""The typed plan a run executes.

The previous system had no plan object. A supervisor LLM decided, after every
single step, which agent should go next — so the whole run was a chain of
sequential decisions, each costing a strong-model turn, and nothing could be
dispatched in parallel because nothing knew what was independent.

A :class:`TaskGraph` is produced once, by one planner call, and then executed
by a scheduler with no LLM in it at all. Everything that was a per-step
decision becomes a property of the graph: what depends on what, what each node
must produce, and how much time it may take.

Validation is strict and the messages are written to be read by the planner
model, because a rejected plan is handed straight back to it. "node 'dock'
depends on 'fetch_structre', which does not exist (did you mean
'fetch_structure'?)" is repairable; "invalid graph" is not.
"""

from __future__ import annotations

import difflib
import fnmatch
import json
import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

#: Roles a node may take, by tier. The planner is given this list; a role
#: outside it is rejected rather than silently routed to a default agent,
#: which is how the previous system ran "research" nodes that had no executor.
ROLES: dict[str, tuple[str, ...]] = {
    "plan": ("planner", "replanner"),
    "execute": (
        "coder",
        "ml",
        "dl",
        "docking",
        "structure",
        "cheminformatics",
        "protein_design",
    ),
    "retrieve": ("retrieval", "literature", "genomics", "mutation_db"),
    "assure": ("verifier", "critic"),
    "report": ("synthesizer", "reporter"),
}

ALL_ROLES: frozenset[str] = frozenset(role for roles in ROLES.values() for role in roles)

#: Tier of each role, used to pick a model. Cheap roles doing the high-volume
#: narrow work is where multi-agent actually beats one strong-model loop.
TIER_OF_ROLE: dict[str, str] = {role: tier for tier, roles in ROLES.items() for role in roles}

_ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")

#: Default per-node wall-clock budget. The scheduler refuses to dispatch a node
#: it cannot fund, so this is a real constraint rather than a hint.
DEFAULT_NODE_BUDGET_SEC = 600.0

#: Attempts a node gets before the run gives up on it. Two, not unlimited: the
#: previous anti-loop guard fired on legitimate polling and severed a BLAST job
#: mid-flight, so retries are counted here instead of pattern-matched.
DEFAULT_MAX_ATTEMPTS = 2


class PlanError(ValueError):
    """A plan is not executable. The message is written for the planner model."""


def _suggest(name: str, candidates: Iterable[str]) -> str:
    close = difflib.get_close_matches(name, list(candidates), n=1, cutoff=0.6)
    return f" (did you mean {close[0]!r}?)" if close else ""


@dataclass(frozen=True)
class Node:
    """One unit of work, assigned to one role.

    Attributes:
        id: Stable identifier other nodes depend on.
        role: One of :data:`ALL_ROLES`.
        goal: What to achieve, in prose. Becomes the agent's instruction.
        depends_on: Node ids that must finish first. Derived from *inputs* by
            :func:`wire`; declaring it by hand is a claim nothing can check.
        inputs: Glob patterns, relative to the workspace, that this node reads.
            A pattern another node delivers becomes an edge; one nobody
            delivers (a URL, a file baked into the image) does not.
        deliverables: Glob patterns, relative to the workspace, that this node
            must produce. The verifier checks these *files*, so a node cannot
            pass by describing work it did not do — which is how the previous
            benchmark scored prose as success.
        acceptance: Prose criterion the verifier judges the deliverables by.
        budget_sec: Wall-clock cap.
        max_attempts: Attempts before the node is abandoned.
    """

    id: str
    role: str
    goal: str
    depends_on: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    deliverables: tuple[str, ...] = ()
    acceptance: str = ""
    budget_sec: float = DEFAULT_NODE_BUDGET_SEC
    max_attempts: int = DEFAULT_MAX_ATTEMPTS

    def __post_init__(self) -> None:
        if not _ID_RE.match(self.id):
            raise PlanError(
                f"node id {self.id!r} is not valid. Use lower-case letters, digits "
                "and underscores, starting with a letter, e.g. 'fetch_structure'."
            )
        if self.role not in ALL_ROLES:
            raise PlanError(
                f"node {self.id!r} has unknown role {self.role!r}"
                f"{_suggest(self.role, ALL_ROLES)}. Valid roles: " + ", ".join(sorted(ALL_ROLES))
            )
        if not self.goal.strip():
            raise PlanError(f"node {self.id!r} has an empty goal")
        if self.id in self.depends_on:
            raise PlanError(f"node {self.id!r} depends on itself")
        if len(set(self.depends_on)) != len(self.depends_on):
            raise PlanError(f"node {self.id!r} lists a dependency twice")
        if self.budget_sec <= 0:
            raise PlanError(f"node {self.id!r} has a non-positive budget")
        if self.max_attempts < 1:
            raise PlanError(f"node {self.id!r} must allow at least one attempt")

    @property
    def tier(self) -> str:
        """Model tier this node's role belongs to."""
        return TIER_OF_ROLE[self.role]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role,
            "goal": self.goal,
            "depends_on": list(self.depends_on),
            "inputs": list(self.inputs),
            "deliverables": list(self.deliverables),
            "acceptance": self.acceptance,
            "budget_sec": self.budget_sec,
            "max_attempts": self.max_attempts,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Node:
        """Build a node from planner JSON, naming any missing field."""
        for required in ("id", "role", "goal"):
            if not data.get(required):
                raise PlanError(
                    f"a node is missing {required!r}. Every node needs an id, a role "
                    f"and a goal. Got: {json.dumps(dict(data))[:200]}"
                )
        return cls(
            id=str(data["id"]).strip(),
            role=str(data["role"]).strip(),
            goal=str(data["goal"]).strip(),
            depends_on=tuple(str(d).strip() for d in data.get("depends_on") or ()),
            inputs=tuple(str(d).strip() for d in data.get("inputs") or ()),
            deliverables=tuple(str(d).strip() for d in data.get("deliverables") or ()),
            acceptance=str(data.get("acceptance") or "").strip(),
            budget_sec=float(data.get("budget_sec") or DEFAULT_NODE_BUDGET_SEC),
            max_attempts=int(data.get("max_attempts") or DEFAULT_MAX_ATTEMPTS),
        )


def _same_file(produced: str, consumed: str) -> bool:
    """Whether a deliverable pattern and an input pattern can name one file.

    Either side may be a glob, so matching is tried both ways: a node that
    delivers ``*.pdb`` feeds one that reads ``4gv1.pdb``, and the reverse.
    """
    if produced == consumed:
        return True
    return fnmatch.fnmatch(consumed, produced) or fnmatch.fnmatch(produced, consumed)


def wire(nodes: Sequence[Node]) -> tuple[Node, ...]:
    """Return *nodes* with their dependencies derived from their data flow.

    A node waits for another only when it reads a file that one delivers.
    Declared order is not a reason to wait, and neither is the planner's
    opinion: every plan the benchmark produced was a straight chain, width
    1, because nothing stopped it from serialising work with no reason to
    be serial -- an ESM scan and a literature search over the same protein
    ran one after the other, 194s then 382s, sharing no file at all.

    Edges only ever point backwards through *nodes*, so the result cannot
    contain a cycle however the inputs and deliverables overlap.

    A node that declares no inputs keeps whatever ``depends_on`` it came
    with, so a plan written without data flow still schedules as it did.
    """
    wired: list[Node] = []
    for position, node in enumerate(nodes):
        if not node.inputs:
            wired.append(node)
            continue
        upstream = tuple(
            earlier.id
            for earlier in nodes[:position]
            if any(
                _same_file(produced, consumed)
                for produced in earlier.deliverables
                for consumed in node.inputs
            )
        )
        wired.append(replace(node, depends_on=upstream))
    return tuple(wired)


@dataclass(frozen=True)
class TaskGraph:
    """A validated, acyclic plan."""

    nodes: tuple[Node, ...]
    goal: str = ""
    by_id: dict[str, Node] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.nodes:
            raise PlanError("a plan needs at least one node")

        # Here, not in from_dict: a plan is a plan however it arrived, and
        # derived edges that hold only for the planner's output are a rule
        # with a hole in it.
        object.__setattr__(self, "nodes", wire(self.nodes))

        seen: dict[str, Node] = {}
        for node in self.nodes:
            if node.id in seen:
                raise PlanError(f"two nodes share the id {node.id!r}")
            seen[node.id] = node
        object.__setattr__(self, "by_id", seen)

        for node in self.nodes:
            for dependency in node.depends_on:
                if dependency not in seen:
                    raise PlanError(
                        f"node {node.id!r} depends on {dependency!r}, which does not "
                        f"exist{_suggest(dependency, seen)}"
                    )
        self._reject_cycles()

    def _reject_cycles(self) -> None:
        """Find a cycle and name the nodes in it, not just its existence."""
        state: dict[str, int] = dict.fromkeys(self.by_id, 0)
        stack: list[str] = []

        def visit(node_id: str) -> None:
            if state[node_id] == 1:
                cycle = [*stack[stack.index(node_id) :], node_id]
                raise PlanError("the plan has a dependency cycle: " + " -> ".join(cycle))
            if state[node_id] == 2:
                return
            state[node_id] = 1
            stack.append(node_id)
            for dependency in self.by_id[node_id].depends_on:
                visit(dependency)
            stack.pop()
            state[node_id] = 2

        for node_id in self.by_id:
            visit(node_id)

    # -- scheduling views -----------------------------------------------

    def ready(self, done: Iterable[str]) -> tuple[Node, ...]:
        """Nodes whose dependencies are all finished and which are not.

        Returns every ready node, not one: dispatching them together is the
        whole point. The previous supervisor returned a single next step, so a
        plan with four independent lookups paid four sequential round trips.
        """
        finished = set(done)
        return tuple(
            node
            for node in self.nodes
            if node.id not in finished and finished.issuperset(node.depends_on)
        )

    def layers(self) -> tuple[tuple[Node, ...], ...]:
        """The graph in dependency order, each layer independently runnable."""
        done: set[str] = set()
        out: list[tuple[Node, ...]] = []
        while len(done) < len(self.nodes):
            layer = self.ready(done)
            if not layer:  # pragma: no cover - cycles are rejected at build time
                raise PlanError("the plan cannot make progress")
            out.append(layer)
            done.update(node.id for node in layer)
        return tuple(out)

    @property
    def width(self) -> int:
        """The most nodes runnable at once — how parallel this plan actually is."""
        return max(len(layer) for layer in self.layers())

    @property
    def total_budget_sec(self) -> float:
        """Budget if every node ran one after another: the worst case."""
        return sum(node.budget_sec for node in self.nodes)

    @property
    def critical_path_sec(self) -> float:
        """Budget along the longest dependency chain: the best case."""
        longest: dict[str, float] = {}
        for layer in self.layers():
            for node in layer:
                upstream = max((longest[d] for d in node.depends_on), default=0.0)
                longest[node.id] = upstream + node.budget_sec
        return max(longest.values())

    def descendants(self, node_id: str) -> frozenset[str]:
        """Every node that cannot run if *node_id* fails."""
        if node_id not in self.by_id:
            raise PlanError(f"no node {node_id!r} in this plan")
        blocked: set[str] = set()
        frontier = {node_id}
        while frontier:
            current = frontier.pop()
            for node in self.nodes:
                if current in node.depends_on and node.id not in blocked:
                    blocked.add(node.id)
                    frontier.add(node.id)
        return frozenset(blocked)

    # -- serialisation ---------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {"goal": self.goal, "nodes": [node.to_dict() for node in self.nodes]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TaskGraph:
        raw = data.get("nodes")
        if not isinstance(raw, list) or not raw:
            raise PlanError(
                "a plan must be an object with a non-empty 'nodes' list, e.g. "
                '{"goal": "...", "nodes": [{"id": "fetch", "role": "retrieval", '
                '"goal": "..."}]}'
            )
        # The constructor wires it, so no plan reaches the scheduler with
        # edges the data flow does not justify -- whatever the planner
        # declared, and whichever way the graph was built.
        return cls(
            nodes=tuple(Node.from_dict(item) for item in raw),
            goal=str(data.get("goal") or "").strip(),
        )

    @classmethod
    def from_json(cls, text: str) -> TaskGraph:
        """Parse planner output, tolerating a fenced code block around it."""
        stripped = text.strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```[a-zA-Z]*\n?|```$", "", stripped).strip()
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise PlanError(
                f"the plan is not valid JSON ({exc.msg} at line {exc.lineno}). "
                "Reply with a JSON object only, no prose around it."
            ) from exc
        if not isinstance(data, dict):
            raise PlanError("the plan must be a JSON object, not a bare list or string")
        return cls.from_dict(data)

    def summary(self) -> str:
        """A compact description for a log line or a UI header."""
        layers = self.layers()
        return (
            f"{len(self.nodes)} nodes in {len(layers)} layers, width {self.width}, "
            f"critical path {self.critical_path_sec:.0f}s of "
            f"{self.total_budget_sec:.0f}s serial"
        )


def single_node_plan(goal: str, *, role: str = "coder", budget_sec: float = 1800.0) -> TaskGraph:
    """The trivial plan: one agent, dispatched immediately.

    Worth having as a first-class shape. A plan that does not need
    decomposition should not pay for one, and the previous system took four to
    nine LLM hops before any code ran even for a one-step task.
    """
    return TaskGraph(
        nodes=(Node(id="main", role=role, goal=goal, budget_sec=budget_sec),),
        goal=goal,
    )


__all__ = [
    "ALL_ROLES",
    "DEFAULT_MAX_ATTEMPTS",
    "DEFAULT_NODE_BUDGET_SEC",
    "ROLES",
    "TIER_OF_ROLE",
    "Node",
    "PlanError",
    "TaskGraph",
    "single_node_plan",
]
