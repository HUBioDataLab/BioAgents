"""Shared state between agents: bounded facts and artifact references.

The previous system passed the whole conversation to every agent. One run's
transcript reached 10.5M tokens against a 1M-token model because a paginated
ChEMBL read had been appended to it verbatim, response after response. The
content was never the problem — nobody needed those 1,925 payloads. The
problem was that there was nowhere else to put them.

Two rules make the cost bounded rather than merely smaller:

1. **A fact is a short statement, never a payload.** Long text is truncated at
   record time, with the truncation marked, so an agent that dumps a dataframe
   cannot grow anyone else's prompt.
2. **An artifact is a path, a size and a summary** — never bytes. Files are the
   real shared state; the workspace holds them and the blackboard points at
   them.

And one rule makes it *targeted*: :meth:`Blackboard.context_for` gives a node
only what its own dependencies produced. A docking node does not read the
literature node's notes, so it does not pay for them.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from bioagents.core.plan import Node, TaskGraph

#: Characters kept of any single fact. Generous for a statement, far too small
#: for a dumped table — which is the intent.
MAX_FACT_CHARS = 2000

#: Characters of context handed to one node, across all its upstream facts.
MAX_CONTEXT_CHARS = 12_000

FactKind = Literal["result", "failure", "note"]


def _clip(text: str, limit: int) -> str:
    """Trim *text*, saying how much was dropped rather than trailing off."""
    clean = text.strip()
    if len(clean) <= limit:
        return clean
    dropped = len(clean) - limit
    return f"{clean[:limit]}\n... [{dropped:,} more characters not kept on the blackboard]"


@dataclass(frozen=True)
class Fact:
    """Something one node established, in a form other nodes can read."""

    node_id: str
    role: str
    kind: FactKind
    text: str
    created_at: float = field(default_factory=time.time)

    def render(self) -> str:
        marker = {"result": "", "failure": "FAILED: ", "note": "note: "}[self.kind]
        return f"[{self.node_id} ({self.role})] {marker}{self.text}"


@dataclass(frozen=True)
class ArtifactRef:
    """A file in the workspace. The reference travels; the bytes do not."""

    path: str
    node_id: str
    size_bytes: int
    summary: str = ""

    def render(self) -> str:
        size = f"{self.size_bytes:,} B"
        detail = f" — {self.summary}" if self.summary else ""
        return f"{self.path} ({size}, from {self.node_id}){detail}"


class Blackboard:
    """Thread-safe record of what a run has established so far.

    Safe to write from several specialists at once, because the scheduler
    dispatches a whole layer in parallel.
    """

    def __init__(self, *, max_fact_chars: int = MAX_FACT_CHARS) -> None:
        self.max_fact_chars = max_fact_chars
        self._facts: list[Fact] = []
        self._artifacts: list[ArtifactRef] = []
        self._steers: list[str] = []
        self._lock = threading.Lock()

    # -- writing --------------------------------------------------------

    def steer(self, text: str) -> str:
        """Record a mid-run instruction from the operator.

        Steering is the one thing that is deliberately *not* scoped: a note
        telling the run to use a different dataset is useless if only the node
        that happened to be running hears it. Every node started after this
        call sees it, upstream or not.
        """
        note = _clip(text.strip(), self.max_fact_chars)
        if note:
            with self._lock:
                self._steers.append(note)
        return note

    @property
    def steers(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._steers)

    def record(self, node: Node, text: str, *, kind: FactKind = "result") -> Fact:
        """Record what a node established. Long text is clipped here, once."""
        fact = Fact(
            node_id=node.id, role=node.role, kind=kind, text=_clip(text, self.max_fact_chars)
        )
        with self._lock:
            self._facts.append(fact)
        return fact

    def record_failure(self, node: Node, text: str) -> Fact:
        """Record a failure.

        Kept on the blackboard rather than discarded: a retry that cannot see
        why the last attempt failed repeats it, and the verifier re-queues
        nodes with exactly this attached.
        """
        return self.record(node, text, kind="failure")

    def record_artifact(
        self,
        node: Node,
        path: Path | str,
        *,
        summary: str = "",
        workspace: Path | str | None = None,
    ) -> ArtifactRef:
        """Record a produced file by reference.

        Args:
            path: Where the file is. Stored relative to *workspace* when given,
                so a blackboard is portable between hosts and containers.
            summary: One line on what it holds. This is what other agents read
                instead of the file.
        """
        target = Path(path)
        try:
            size = target.stat().st_size
        except OSError:
            size = 0
        shown = target
        if workspace is not None:
            try:
                shown = target.resolve().relative_to(Path(workspace).resolve())
            except ValueError:
                shown = target
        ref = ArtifactRef(
            path=str(shown), node_id=node.id, size_bytes=size, summary=_clip(summary, 300)
        )
        with self._lock:
            self._artifacts.append(ref)
        return ref

    # -- reading --------------------------------------------------------

    @property
    def facts(self) -> tuple[Fact, ...]:
        with self._lock:
            return tuple(self._facts)

    @property
    def artifacts(self) -> tuple[ArtifactRef, ...]:
        with self._lock:
            return tuple(self._artifacts)

    def facts_from(self, node_ids: Iterable[str]) -> tuple[Fact, ...]:
        """Facts recorded by any of *node_ids*, in the order they were made."""
        wanted = set(node_ids)
        return tuple(fact for fact in self.facts if fact.node_id in wanted)

    def failed(self) -> tuple[str, ...]:
        """Ids of nodes that recorded a failure."""
        return tuple(dict.fromkeys(f.node_id for f in self.facts if f.kind == "failure"))

    def upstream_of(self, node: Node, graph: TaskGraph) -> tuple[str, ...]:
        """Every node *node* transitively depends on, nearest first."""
        seen: list[str] = []
        frontier = list(node.depends_on)
        while frontier:
            current = frontier.pop(0)
            if current in seen or current not in graph.by_id:
                continue
            seen.append(current)
            frontier.extend(graph.by_id[current].depends_on)
        return tuple(seen)

    def context_for(
        self,
        node: Node,
        graph: TaskGraph,
        *,
        max_chars: int = MAX_CONTEXT_CHARS,
        include_own_history: bool = False,
    ) -> str:
        """The prompt context one node gets: only what it depends on.

        This is the main cost lever. A literature node's notes never reach a
        docking node, so nobody pays strong-model prices to read work that has
        no bearing on theirs.

        Args:
            include_own_history: Also include what *this* node recorded on an
                earlier attempt. Off by default, because a node normally has no
                history; on for a retry, since a retry that cannot see why the
                last attempt failed simply repeats it.

        Returns:
            Text, or ``""`` when there is nothing to say — a first-layer node
            on its first attempt starts from the goal alone.
        """
        upstream = self.upstream_of(node, graph)
        visible = {*upstream, node.id} if include_own_history else set(upstream)
        facts = self.facts_from(visible)
        artifacts = [ref for ref in self.artifacts if ref.node_id in visible]
        steers = self.steers
        if not facts and not artifacts and not steers:
            return ""

        lines: list[str] = []
        if steers:
            lines.append("Instructions from the operator, which override the goal:")
            lines.extend(f"- {note}" for note in steers)
            lines.append("")
        if facts:
            lines.append("Established by earlier steps:")
            lines.extend(f"- {fact.render()}" for fact in facts)
        if artifacts:
            if lines:
                lines.append("")
            lines.append("Files already in the workspace:")
            lines.extend(f"- {ref.render()}" for ref in artifacts)

        return _clip("\n".join(lines), max_chars)

    def digest(self, *, max_chars: int = MAX_CONTEXT_CHARS * 2) -> str:
        """Everything, for the synthesizer — which is read-only over this.

        The synthesizer has no executor by design: the previous one re-ran
        analyses while writing them up, which is how a summary step became one
        of the most expensive parts of a run.
        """
        lines = ["Findings:"]
        lines.extend(f"- {fact.render()}" for fact in self.facts if fact.kind != "note")
        if self.artifacts:
            lines.append("")
            lines.append("Artifacts produced:")
            lines.extend(f"- {ref.render()}" for ref in self.artifacts)
        return _clip("\n".join(lines), max_chars)

    def to_dict(self) -> dict[str, Any]:
        """Serialise for a run record or the UI."""
        return {
            "facts": [
                {
                    "node_id": f.node_id,
                    "role": f.role,
                    "kind": f.kind,
                    "text": f.text,
                    "created_at": f.created_at,
                }
                for f in self.facts
            ],
            "artifacts": [
                {
                    "path": a.path,
                    "node_id": a.node_id,
                    "size_bytes": a.size_bytes,
                    "summary": a.summary,
                }
                for a in self.artifacts
            ],
        }

    def __len__(self) -> int:
        return len(self.facts)


def scan_workspace(
    workspace: Path | str, *, patterns: Sequence[str] = ("*",), ignore: Sequence[str] = ()
) -> list[Path]:
    """Files under *workspace* matching any of *patterns*, sorted.

    Used by the verifier to check a node's declared deliverables actually
    exist. Checking files rather than the agent's own account of itself is
    what stops prose from scoring as a result.
    """
    root = Path(workspace)
    if not root.is_dir():
        return []
    skip = set(ignore)
    found: set[Path] = set()
    for pattern in patterns:
        for path in root.rglob(pattern):
            if path.is_file() and not any(part in skip for part in path.parts):
                found.add(path)
    return sorted(found)


__all__ = [
    "MAX_CONTEXT_CHARS",
    "MAX_FACT_CHARS",
    "ArtifactRef",
    "Blackboard",
    "Fact",
    "scan_workspace",
]
