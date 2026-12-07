"""PR mutation testing gate over changed Python source files.

Line coverage can be satisfied by tests that execute code without asserting its
behaviour. Mutation testing flips operators, literals, and branches in the
changed code and verifies that the test suite catches the faults.

Typical CI usage::

    uv run python scripts/mutation_gate.py --base origin/main --threshold 85

By default, only mutants whose source span overlaps the lines added or modified
relative to ``--base`` are executed (using mutmut 3.x's per-mutant line spans).
Pass ``--whole-file`` to test every mutant in each changed file instead, or
``--files path1.py ...`` to run directly on specific files without git diff.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil

# Used only for fixed git diff invocations without a shell.
# Invokes git with fixed argument lists only.
import subprocess  # nosec B404
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

#: Package directories subject to the mutation gate.
MUTATED_ROOTS = ("bioagents/", "biokit/")

#: Unified-diff hunk header: ``@@ -old_start[,old_count] +new_start[,new_count] @@``
_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


@dataclass(frozen=True)
class FileMutationScore:
    """Mutation testing outcome for one source file."""

    path: str
    total: int
    killed: int
    timeout: int
    survived: int
    no_tests: int
    other: int = 0
    surviving_keys: tuple[str, ...] = ()

    @property
    def caught(self) -> int:
        """Mutants detected by the suite (failed tests or infinite-loop timeouts)."""
        return self.killed + self.timeout

    @property
    def score(self) -> float:
        """Percentage of tested mutants caught; 100.0 when no mutants apply."""
        if self.total == 0:
            return 100.0
        return (self.caught / self.total) * 100.0


def filter_source_files(paths: Iterable[str]) -> list[str]:
    """Keep Python source files under ``bioagents/`` and ``biokit/``.

    Package ``__init__.py`` files are skipped because they are re-export shells
    excluded from mutation in ``pyproject.toml``.
    """
    selected: set[str] = set()
    for raw in paths:
        normalized = Path(raw).as_posix().lstrip("./")
        if not normalized.endswith(".py"):
            continue
        if Path(normalized).name == "__init__.py":
            continue
        if any(normalized.startswith(root) for root in MUTATED_ROOTS):
            selected.add(normalized)
    return sorted(selected)


def parse_changed_lines(diff_text: str) -> dict[str, set[int]]:
    """Parse ``git diff --unified=0`` into ``{posix_path: {1-based changed line numbers}}``.

    Files with only deletions still appear with an empty set so the caller
    knows they were touched without inventing line numbers.
    """
    changed: dict[str, set[int]] = {}
    current_path: str | None = None

    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            target = line[4:].strip()
            if target == "/dev/null":
                current_path = None
                continue
            current_path = target.removeprefix("b/")
            changed.setdefault(current_path, set())
            continue

        if current_path is None:
            continue

        match = _HUNK_RE.match(line)
        if not match:
            continue
        start = int(match.group(1))
        count = int(match.group(2)) if match.group(2) is not None else 1
        if count > 0:
            changed[current_path].update(range(start, start + count))

    return changed


def select_mutants_for_lines(
    source_spans: Mapping[str, tuple[int, int]],
    changed_lines: set[int] | None,
) -> list[str]:
    """Return mutant keys whose ``(start_line, end_line)`` overlaps *changed_lines*.

    When *changed_lines* is ``None`` (whole-file mode), every mutant key is kept.
    """
    if changed_lines is None:
        return sorted(source_spans)
    if not changed_lines:
        return []
    return sorted(
        key
        for key, (start, end) in source_spans.items()
        if any(start <= line_no <= end for line_no in changed_lines)
    )


def compute_file_score(
    path: str,
    exit_code_by_key: Mapping[str, int | None],
    *,
    keys: Sequence[str] | None = None,
) -> FileMutationScore:
    """Compute a :class:`FileMutationScore` from mutmut's exit codes."""
    from mutmut.stats import status_by_exit_code

    selected = list(exit_code_by_key) if keys is None else list(keys)
    killed = 0
    timeout = 0
    survived = 0
    no_tests = 0
    other = 0
    survivors: list[str] = []

    for key in selected:
        status = status_by_exit_code[exit_code_by_key.get(key)]
        if status == "killed":
            killed += 1
        elif status == "timeout":
            timeout += 1
        elif status == "survived":
            survived += 1
            survivors.append(key)
        elif status == "no tests":
            no_tests += 1
            survivors.append(key)
        else:
            other += 1

    return FileMutationScore(
        path=path,
        total=len(selected),
        killed=killed,
        timeout=timeout,
        survived=survived,
        no_tests=no_tests,
        other=other,
        surviving_keys=tuple(sorted(survivors)),
    )


def evaluate_gate(scores: Sequence[FileMutationScore], threshold: float) -> bool:
    """True when every file with at least one mutant meets *threshold*."""
    return all(entry.score >= threshold for entry in scores if entry.total > 0)


_BIOAGENTS_TEST_GLOBS: dict[str, tuple[str, ...]] = {
    "core": ("test_core_*.py",),
    "admin": ("test_server_*.py", "test_admin_*.py"),
    "server": ("test_server_*.py", "test_admin_*.py"),
    "benchmarks": ("test_benchmark_*.py",),
    "sandbox": ("test_sandbox_*.py",),
}


def _tests_for_file(rel: str, tests_dir: Path) -> list[Path]:
    parts = Path(rel).parts
    if len(parts) < 2:
        return []
    pkg = parts[0]
    if pkg == "bioagents":
        globs = _BIOAGENTS_TEST_GLOBS.get(parts[1], ())
        return [p for pattern in globs for p in tests_dir.glob(pattern)]
    if pkg == "biokit":
        direct = tests_dir / f"test_biokit_{Path(rel).stem}.py"
        return [direct] if direct.is_file() else list(tests_dir.glob("test_biokit_*.py"))
    return []


def select_test_files(changed_files: Sequence[str], tests_dir: Path = Path("tests")) -> list[str]:
    """Map changed source files to the matching test modules for fast stats collection.

    Falls back to the entire ``tests/`` directory whenever a changed file has
    no dedicated test group, so mutants are never silently starved of tests.
    """
    if not tests_dir.is_dir():
        return []

    selected: set[str] = set()
    for rel in changed_files:
        matches = _tests_for_file(rel, tests_dir)
        if not matches:
            return [tests_dir.as_posix()]
        selected.update(p.as_posix() for p in matches)

    return sorted(selected)


def format_report_table(scores: Sequence[FileMutationScore], threshold: float) -> str:
    """Render a per-file summary table suitable for terminal and CI logs."""
    name_width = max(len("File"), *(len(s.path) for s in scores)) if scores else len("File")
    header = (
        f"{'File':<{name_width}}  {'Total':>5}  {'Killed':>6}  {'Tout':>4}  "
        f"{'Surv':>4}  {'NoTst':>5}  {'Score':>7}  Status"
    )
    sep = "-" * len(header)
    lines = [header, sep]

    for entry in scores:
        if entry.total == 0:
            status = "SKIP (0 mutants)"
        elif entry.score >= threshold:
            status = "PASS"
        else:
            status = f"FAIL (< {threshold:.1f}%)"
        lines.append(
            f"{entry.path:<{name_width}}  {entry.total:>5}  {entry.killed:>6}  "
            f"{entry.timeout:>4}  {entry.survived:>4}  {entry.no_tests:>5}  "
            f"{entry.score:>6.1f}%  {status}"
        )

    tot_all = sum(s.total for s in scores)
    tot_killed = sum(s.killed for s in scores)
    tot_tout = sum(s.timeout for s in scores)
    tot_surv = sum(s.survived for s in scores)
    tot_notst = sum(s.no_tests for s in scores)
    tot_score = ((tot_killed + tot_tout) / tot_all * 100.0) if tot_all else 100.0
    overall = "PASS" if evaluate_gate(scores, threshold) else "FAIL"
    lines.append(sep)
    lines.append(
        f"{'TOTAL':<{name_width}}  {tot_all:>5}  {tot_killed:>6}  "
        f"{tot_tout:>4}  {tot_surv:>4}  {tot_notst:>5}  "
        f"{tot_score:>6.1f}%  {overall}"
    )
    return "\n".join(lines)


def _git_diff_against(base: str) -> str:
    git_bin = shutil.which("git") or "git"
    # Prefer triple-dot (changes on HEAD since branching from base); fall back
    # to two-dot when history is shallow and git has no merge-base.
    for rev_spec in (f"{base}...HEAD", f"{base}..HEAD"):
        # Fixed git invocation with explicit argument list and no shell.
        # Invokes git with fixed argument lists only.
        proc = subprocess.run(  # nosec B603
            [
                git_bin,
                "diff",
                "--unified=0",
                "--no-color",
                "--diff-filter=ACMR",
                rev_spec,
                "--",
                "bioagents",
                "biokit",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout
    raise RuntimeError(
        f"git diff against {base!r} failed: {proc.stderr.strip() or 'unknown git error'}"
    )


def _run_mutmut_for_targets(
    targets: Mapping[str, set[int] | None],
    *,
    max_children: int | None,
) -> list[FileMutationScore]:
    """Generate and execute mutmut mutants in an isolated temporary directory."""
    import mutmut.__main__ as mutmut_main
    import mutmut.configuration as mutmut_cfg
    from mutmut.mutation.data import SourceFileMutationData
    from mutmut.state import reset_state
    from mutmut.utils.file_utils import copy_also_copy_files, copy_src_dir, setup_source_paths

    changed_files = sorted(targets)
    test_selection = select_test_files(changed_files)
    workers = max_children or (os.cpu_count() or 2)

    tmp_dir = Path(tempfile.mkdtemp(prefix=".mutmut-gate-", dir=Path.cwd()))
    rel_tmp_dir = tmp_dir.relative_to(Path.cwd())
    original_sys_path = list(sys.path)

    try:
        mutmut_cfg.reset_config()
        reset_state()
        base_cfg = mutmut_cfg.config()
        resolved_sources = [(tmp_dir / p).resolve() for p in base_cfg.source_paths]
        custom_cfg = replace(
            base_cfg,
            only_mutate=list(changed_files),
            mutants_dir=rel_tmp_dir,
            resolved_mutated_source_paths=resolved_sources,
            pytest_add_cli_args_test_selection=test_selection,
            timeout_multiplier=5.0,
            log_file_path=str(rel_tmp_dir / "mutmut-debug.log"),
        )
        mutmut_cfg._config = custom_cfg

        # Stage 1: generate mutants only for the changed files to read their line spans.
        with mutmut_main.CatchOutput(spinner_title="Preparing mutants"):
            copy_src_dir()
            copy_also_copy_files()
            setup_source_paths()
            mutmut_main.create_mutants(workers)

        selected_by_file: dict[str, list[str]] = {}
        all_selected: list[str] = []
        for rel_path in changed_files:
            data = SourceFileMutationData(path=Path(rel_path))
            data.load()
            spans = {
                key: (span.start_line, span.end_line)
                for key, span in data.source_span_by_key.items()
            }
            keys = select_mutants_for_lines(spans, targets[rel_path])
            selected_by_file[rel_path] = keys
            all_selected.extend(keys)

        if not all_selected:
            return [
                FileMutationScore(
                    path=rel_path, total=0, killed=0, timeout=0, survived=0, no_tests=0
                )
                for rel_path in changed_files
            ]

        # Stage 2: run mutmut restricted strictly to the selected mutants.
        mutmut_main._run(all_selected, max_children=workers)

        scores: list[FileMutationScore] = []
        for rel_path in changed_files:
            data = SourceFileMutationData(path=Path(rel_path))
            data.load()
            scores.append(
                compute_file_score(
                    rel_path,
                    data.exit_code_by_key,
                    keys=selected_by_file[rel_path],
                )
            )
        return scores
    finally:
        sys.path[:] = original_sys_path
        mutmut_cfg.reset_config()
        reset_state()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run mutation testing on Python files changed relative to a git base ref."
    )
    parser.add_argument(
        "--base",
        default="origin/main",
        help="Git base ref to diff against (default: origin/main).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=85.0,
        help="Minimum required mutation score percentage per file (default: 85).",
    )
    parser.add_argument(
        "--whole-file",
        action="store_true",
        help="Test every mutant in each changed file instead of only changed line ranges.",
    )
    parser.add_argument(
        "--max-children",
        type=int,
        default=None,
        help="Maximum concurrent mutmut worker processes (default: CPU count).",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="Explicit Python files to check (whole-file mode; bypasses git diff).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.files is not None:
        filtered = [p for p in filter_source_files(args.files) if Path(p).is_file()]
        targets: dict[str, set[int] | None] = dict.fromkeys(filtered, None)
    else:
        try:
            diff_text = _git_diff_against(args.base)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        changed_by_file = parse_changed_lines(diff_text)
        filtered = [p for p in filter_source_files(changed_by_file) if Path(p).is_file()]
        targets = {p: (None if args.whole_file else changed_by_file[p]) for p in filtered}

    if not targets:
        print("No changed Python source files under bioagents/ or biokit/; skipping mutation gate.")
        return 0

    mode = "whole-file" if args.whole_file or args.files is not None else "changed-lines"
    print(f"Mutation gate ({mode}, threshold {args.threshold:.1f}%): {', '.join(targets)}")
    started = time.monotonic()
    scores = _run_mutmut_for_targets(targets, max_children=args.max_children)
    elapsed = time.monotonic() - started

    print()
    print(format_report_table(scores, args.threshold))
    print(f"\nCompleted in {elapsed:.1f}s.")

    surviving = [(s.path, key) for s in scores for key in s.surviving_keys]
    if surviving:
        print(f"\nSurviving / untested mutants ({len(surviving)}):")
        for path, key in surviving[:30]:
            print(f"  - {path}: {key}")
        if len(surviving) > 30:
            print(f"  ... and {len(surviving) - 30} more")

    if not evaluate_gate(scores, args.threshold):
        print(
            f"\nMutation gate FAILED: at least one file scored below {args.threshold:.1f}%.",
            file=sys.stderr,
        )
        return 1

    print(f"\nMutation gate PASSED (all files >= {args.threshold:.1f}%).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
