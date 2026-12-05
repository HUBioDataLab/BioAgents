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

import json
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import TYPE_CHECKING

from bioagents.core.scheduler import NodeResult, ProducedFile

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from bioagents.core.plan import Node

#: Files smaller than this are treated as not produced. A zero-byte PNG and a
#: CSV holding only its header are both the shape of a tool that crashed after
#: opening its output.
MIN_DELIVERABLE_BYTES = 1

#: Directories never counted as deliverables.
IGNORED_PARTS = frozenset({"__pycache__", ".ipynb_checkpoints", ".git"})

#: Columns and keys named in one description. A 2048-column fingerprint
#: matrix is described by its shape, not by listing it.
MAX_NAMES = 12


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


def _describe_csv(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="strict") as handle:
        header = handle.readline().rstrip("\n\r")
        if not header:
            return ""
        # Counted a line at a time: a results table can be hundreds of
        # megabytes and this runs after every node.
        rows = sum(1 for _ in handle)
    names = [name.strip() for name in header.split(",") if name.strip()]
    shown = ", ".join(names[:MAX_NAMES]) + (", ..." if len(names) > MAX_NAMES else "")
    return f"{rows:,} rows x {len(names)} cols: {shown}"


def _describe_json(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        keys = list(payload)[:MAX_NAMES]
        more = ", ..." if len(payload) > MAX_NAMES else ""
        return "object with keys " + ", ".join(str(k) for k in keys) + more
    if isinstance(payload, list):
        return f"{len(payload):,} items"
    return f"a single {type(payload).__name__}"


def _describe_fasta(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="strict") as handle:
        count = sum(1 for line in handle if line.startswith(">"))
    return f"{count:,} sequence(s)"


def describe(path: Path | str) -> str:
    """One line on what *path* holds, or ``""`` when that cannot be said.

    Read by the next node instead of a cell that lists the workspace and
    prints a dataframe's head. That cell is a model call, a model call is
    wall clock, and every node after the first was spending one.

    Never raises: a description is a convenience, and a file that cannot be
    summarised is still a perfectly good deliverable.
    """
    target = Path(path)
    readers = {
        ".csv": _describe_csv,
        ".tsv": _describe_csv,
        ".json": _describe_json,
        ".fasta": _describe_fasta,
        ".fa": _describe_fasta,
        ".faa": _describe_fasta,
    }
    reader = readers.get(target.suffix.lower())
    if reader is None:
        return ""
    try:
        return reader(target)
    except (OSError, ValueError, UnicodeDecodeError):
        return ""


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
        root = Path(workspace)
        # Handed back rather than re-derived: the scheduler puts these on the
        # blackboard, and it should not have to walk the workspace a second
        # time to learn what this call already knows.
        files = tuple(
            ProducedFile(path=str(root / name), summary=describe(root / name))
            for name in verdict.found
        )
        return NodeResult(ok=verdict.ok, summary=verdict.detail, files=files)

    return verify


__all__ = [
    "IGNORED_PARTS",
    "MAX_NAMES",
    "MIN_DELIVERABLE_BYTES",
    "Verdict",
    "deliverables_verifier",
    "describe",
    "find_deliverables",
    "matches",
    "verify_deliverables",
]
