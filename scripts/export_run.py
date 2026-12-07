"""Turn a recorded benchmark run into something a scientist can review.

The run record is built for the harness, not for a reader: ``run.json``
is one long line of JSON with the agent's report, every code cell and the
scoring mixed together, and the deliverables live in a separate tree
under a run id nobody can map by eye.

A domain expert judging whether the *science* is right needs four things
per task, in this order: what was asked, what was answered, how it was
computed, and the files it produced. That is what this writes -- one
Markdown file per task, plus the artifacts beside it.

    python scripts/export_run.py runs/<dir> --out <somewhere>

Nothing here reads credentials, and the exporter refuses to write a
bundle containing anything shaped like an API key, because the point of
the bundle is to send it to someone else.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

#: Strings that must never leave the machine inside a bundle.
SECRET_SHAPES = re.compile(
    r"(sk-or-v1-[A-Za-z0-9]{16,}|sk-[A-Za-z0-9]{32,}|AIza[A-Za-z0-9_\-]{30,})"
)

#: Extensions worth scanning for the above; binaries are copied unread.
TEXT_SUFFIXES = frozenset(
    {".json", ".csv", ".tsv", ".txt", ".md", ".log", ".fasta", ".py", ".yaml", ".yml", ".pdb"}
)


def human_bytes(size: int) -> str:
    scaled = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if scaled < 1024 or unit == "GB":
            return f"{scaled:,.0f} {unit}" if unit == "B" else f"{scaled:.1f} {unit}"
        scaled /= 1024.0
    return f"{scaled:.1f} GB"


def load_case(path: Path) -> dict[str, Any]:
    case: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))["results"][0]
    return case


def find_artifacts(root: Path, case_id: str) -> Path | None:
    """The deliverable directory for *case_id*, under a run-id folder."""
    if not root.exists():
        return None
    matches = sorted(root.glob(f"*/{case_id}-*"), key=lambda p: p.name)
    return matches[-1] if matches else None


def render_case(case: dict[str, Any], artifacts: Path | None, index: int) -> str:
    out: list[str] = []
    name = case.get("use_case_name") or case["use_case_id"]
    outcome = "COMPLETED" if case.get("workflow_completed") else "INCOMPLETE"
    missing = case.get("missing_deliverables") or []

    out.append(f"# {index}. {name}\n")
    out.append(f"`{case['use_case_id']}` — **{outcome}**")
    if missing:
        out.append(f"\n> Missing deliverables: {', '.join(missing)}")
    secs = case.get("execution_time") or 0
    out.append(f"\nWall clock {secs:,.0f}s. Scored on deliverables, not on prose.\n")

    out.append("\n## What was asked\n")
    out.append("```text\n" + (case.get("prompt") or "").strip() + "\n```\n")

    out.append("\n## What it answered\n")
    out.append((case.get("raw_output") or "_No final report recorded._").strip() + "\n")

    out.append("\n## Files it produced\n")
    if artifacts and artifacts.exists():
        files = sorted(p for p in artifacts.rglob("*") if p.is_file())
        if files:
            out.append("| file | size |")
            out.append("| --- | --- |")
            out.extend(
                f"| `{f.relative_to(artifacts)}` | {human_bytes(f.stat().st_size)} |" for f in files
            )
            out.append(f"\nAll of them are in `files/{case['use_case_id']}/`.\n")
        else:
            out.append("_The directory exists but is empty._\n")
    else:
        out.append("_No artifact directory was recorded for this case._\n")

    out.append("\n## How it computed that\n")
    out.append(
        "Every code cell, in the order it ran. Each heading is one agent;"
        " they share a filesystem but not a Python namespace.\n"
    )
    for node in case.get("agent_steps") or []:
        cells = node.get("internal_steps") or []
        if not cells:
            continue
        out.append(f"\n### agent `{node.get('agent', '?')}` — {len(cells)} cells\n")
        for cell in cells:
            code = (cell.get("code") or "").strip()
            if code:
                out.append(f"```python\n{code}\n```\n")
    return "\n".join(out)


def scan_for_secrets(root: Path) -> list[Path]:
    found = []
    for f in root.rglob("*"):
        if not f.is_file() or f.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if f.stat().st_size > 20_000_000:
            continue
        if SECRET_SHAPES.search(f.read_text(errors="replace")):
            found.append(f)
    return found


def main(argv: list[str] | None = None) -> int:  # debt: split before adding to it  # noqa: PLR0915
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="a run directory, e.g. runs/<dir>")
    parser.add_argument("--out", type=Path, required=True, help="where to write the bundle")
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help="deliverables tree (default: generated_artifacts/<run dir name>)",
    )
    parser.add_argument(
        "--no-files", action="store_true", help="write the Markdown only, copy no artifacts"
    )
    parser.add_argument("--title", default=None, help="heading for the index page")
    parser.add_argument(
        "--note",
        type=Path,
        default=None,
        help="a Markdown file to copy in as KNOWN_ISSUES.md and link from the index",
    )
    args = parser.parse_args(argv)

    cases = sorted(args.run.glob("*/run.json"))
    if not cases:
        print(f"no run.json under {args.run}", file=sys.stderr)
        return 1

    art_root = args.artifact_root or Path("generated_artifacts") / args.run.name
    args.out.mkdir(parents=True, exist_ok=True)

    index = ["# " + (args.title or f"Benchmark run: {args.run.name}"), ""]
    index.append("One file per task: what was asked, what it answered, how it")
    index.append("computed it, and the files it produced.")
    index.append("")
    index.append("| # | task | outcome | wall |")
    index.append("| --- | --- | --- | --- |")

    for i, record in enumerate(cases, 1):
        case = load_case(record)
        case_id = case["use_case_id"]
        artifacts = find_artifacts(art_root, case_id)
        page = args.out / f"{i:02d}_{case_id}.md"
        page.write_text(render_case(case, artifacts, i), encoding="utf-8")

        console = record.parent / "console.log"
        if console.exists() and not args.no_files:
            logs = args.out / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            shutil.copy2(console, logs / f"{case_id}.log")

        if artifacts and not args.no_files:
            dest = args.out / "files" / case_id
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(artifacts, dest)

        outcome = "completed" if case.get("workflow_completed") else "INCOMPLETE"
        index.append(
            f"| {i} | [{case.get('use_case_name', case_id)}]({page.name}) "
            f"| {outcome} | {case.get('execution_time', 0):,.0f}s |"
        )
        print(f"  wrote {page.name}")

    index.append("")
    index.append("Each task's full console log is in `logs/<task>.log`, and the")
    index.append("files it wrote are in `files/<task>/`.")
    if args.note and args.note.exists():
        shutil.copy2(args.note, args.out / "KNOWN_ISSUES.md")
        index.insert(1, "")
        index.insert(2, "> **Read [KNOWN_ISSUES.md](KNOWN_ISSUES.md) first** — it lists the")
        index.insert(3, "> results we already know to be wrong, so you need not find them.")

    (args.out / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")

    leaked = scan_for_secrets(args.out)
    if leaked:
        print("\nREFUSING: the bundle contains api-key-shaped strings:", file=sys.stderr)
        for f in leaked:
            print(f"  {f}", file=sys.stderr)
        return 2

    total = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file())
    print(f"\n{args.out} — {len(cases)} tasks, {human_bytes(total)}, no secrets found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
