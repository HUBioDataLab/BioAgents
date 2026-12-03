"""Checking that a node actually produced what it promised.

The benchmark's most expensive failure mode was not a crash. It was a node
reporting success in prose — "I have calculated the RMSD and the value is
approximately 2.3 Å" — with no file, no script and no number anywhere on disk.
Nothing downstream could tell that from real work, and the run was scored a
success.

So verification looks at the **workspace**, not at what the agent said. A node
declares deliverables as glob patterns; this checks those files exist and are
not empty. An LLM judge can be layered on top for the acceptance criterion,
but the file check comes first and costs nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import TYPE_CHECKING

from bioagents.core.scheduler import NodeResult

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from bioagents.core.plan import Node

#: Files smaller than this are treated as not produced. A zero-byte PNG and a
#: CSV holding only its header are both the shape of a tool that crashed after
#: opening its output.
MIN_DELIVERABLE_BYTES = 1

#: Directories never counted as deliverables.
IGNORED_PARTS = frozenset({"__pycache__", ".ipynb_checkpoints", ".git"})


@dataclass(frozen=True)
class Verdict:
    """The outcome of verifying one node."""

    ok: bool
    detail: str
    found: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.ok


def matches(relative: Path, pattern: str) -> bool:
    """Whether *relative* satisfies *pattern*.

    The pattern is tried against the file name and against the whole path
    below the workspace. Where a file sits is the agent's business: a run
    that wrote ``bbbp/results/metrics.json`` has plainly produced a result,
    and a name-only match called that a missing deliverable.
    """
    text = relative.as_posix()
    return fnmatch(relative.name, pattern) or fnmatch(text, pattern)


def find_deliverables(
    workspace: Path | str, patterns: Sequence[str], *, since: float | None = None
) -> dict[str, tuple[Path, ...]]:
    """Match each pattern against the workspace.

    Args:
        since: When given, only files modified at or after this timestamp
            count. This is what stops a node from passing on a file an
            *earlier* node wrote — the shape of a retry that did nothing.

    Returns:
        One entry per pattern, holding the files that matched it.
    """
    root = Path(workspace)
    out: dict[str, tuple[Path, ...]] = dict.fromkeys(patterns, ())
    if not root.is_dir():
        return out

    usable: list[tuple[Path, Path]] = []
    for path in root.rglob("*"):
        if not path.is_file() or IGNORED_PARTS & set(path.parts):
            continue
        stat = path.stat()
        if stat.st_size < MIN_DELIVERABLE_BYTES:
            continue
        if since is not None and stat.st_mtime < since - 1.0:
            continue
        usable.append((path, path.relative_to(root)))

    for pattern in patterns:
        out[pattern] = tuple(
            sorted(path for path, relative in usable if matches(relative, pattern))
        )
    return out


def verify_deliverables(
    node: Node, workspace: Path | str, *, since: float | None = None
) -> Verdict:
    """Check a node produced the files it declared.

    A node that declared none passes — not every step produces a file, and
    inventing a requirement would block legitimate work. The planner is what
    decides which nodes must leave something behind.
    """
    if not node.deliverables:
        return Verdict(ok=True, detail="no deliverables declared")

    root = Path(workspace)
    matched = find_deliverables(root, node.deliverables, since=since)
    missing = tuple(pattern for pattern, paths in matched.items() if not paths)
    found = tuple(str(path.relative_to(root)) for paths in matched.values() for path in paths)

    if missing:
        # List what *is* there, not just what is absent: the common case is a
        # node that did the work and wrote it under a different name, and that
        # is a one-line fix only if the agent can see it.
        present = (
            [
                str(path.relative_to(root))
                for path in sorted(root.rglob("*"))
                if path.is_file() and not (IGNORED_PARTS & set(path.parts))
            ]
            if root.is_dir()
            else []
        )
        return Verdict(
            ok=False,
            detail=(
                f"node {node.id!r} declared "
                + ", ".join(repr(p) for p in node.deliverables)
                + " but produced nothing matching "
                + ", ".join(repr(p) for p in missing)
                + (
                    f". The workspace holds: {', '.join(present[:15])}"
                    if present
                    else ". The workspace is empty — write the result to a file "
                    "rather than describing it."
                )
            ),
            found=found,
            missing=missing,
        )

    return Verdict(
        ok=True,
        detail=f"produced {len(found)} file(s): " + ", ".join(found[:10]),
        found=found,
    )


def deliverables_verifier(workspace: Path | str) -> Callable[..., NodeResult]:
    """A :class:`~bioagents.core.scheduler.Verifier` over *workspace*.

    Only files written at or after the node started count, so a retry cannot
    pass on an artefact an earlier attempt — or an earlier node — left behind.
    """

    def verify(node: Node, *, started_at: float) -> NodeResult:
        verdict = verify_deliverables(node, workspace, since=started_at)
        return NodeResult(ok=verdict.ok, summary=verdict.detail)

    return verify


__all__ = [
    "IGNORED_PARTS",
    "MIN_DELIVERABLE_BYTES",
    "Verdict",
    "deliverables_verifier",
    "find_deliverables",
    "matches",
    "verify_deliverables",
]
