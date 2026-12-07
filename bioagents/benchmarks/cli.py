"""Command-line driver for the computational-biology use-case benchmark.

The original driver that produced ``runs/task*/`` was never committed, which made
the headline benchmark unreproducible. This module is its replacement and the
only supported entrypoint::

    uv run bioagents-bench --file use_cases/benchmark7.yaml --out runs/
    uv run bioagents-bench --case task7_esol_regression --timeout 3600

Each use case runs in its own experiment so that a crash or timeout in one
cannot take the rest of the suite with it, and so that per-case artefacts land
in separate directories.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

from bioagents.benchmarks.use_case_loader import load_use_cases_from_file
from bioagents.benchmarks.use_case_models import ExperimentConfig, UseCase
from bioagents.core.env import load_env_and_log

logger = logging.getLogger(__name__)

DEFAULT_USE_CASE_FILE = Path("use_cases/benchmark7.yaml")
DEFAULT_OUTPUT_ROOT = Path("runs")
DEFAULT_ARTIFACT_ROOT = Path("generated_artifacts/experiments")

#: Appended to the prompt of a use case declaring ``autonomous: true``. The
#: block it replaces spent most of its length describing a tool-selection
#: protocol that no longer exists; the two rules that mattered survive.
AUTONOMY_BLOCK = (
    "\n\nRun autonomously; do not ask for input. Everything you write goes in"
    " /workspace, which is the run's output directory. The sandbox's packages"
    " are fixed: do not install, upgrade or downgrade anything — report a"
    " missing dependency instead. If you cannot compute what was asked, say so"
    " and keep the partial result; never substitute a different calculation."
    " If a method the task names cannot finish in the time you have — a queue"
    " whose own estimate outlasts your budget, a service that will not answer —"
    " report that plainly, then compute the equivalent another way and label it"
    " as the substitute it is, naming the method asked for, why it was"
    " unavailable, and what you did instead. An unlabelled substitution answers"
    " a question nobody asked; a labelled one next to the failure is the whole"
    " of what you could honestly deliver."
)


@dataclass(frozen=True)
class BenchmarkSettings:
    """Resolved invocation settings for one benchmark sweep."""

    use_case_file: Path
    output_root: Path
    artifact_root: Path
    case_ids: tuple[str, ...]
    max_steps: int
    timeout: int
    temperature: float
    judge: bool
    show_trace: bool
    image: str | None = None


def build_prompt(use_case: UseCase) -> str:
    """Return the fully rendered prompt for *use_case*.

    The raw task statement is kept in the YAML; the autonomy preamble is
    appended here so the stored use-case file stays readable and the rendering
    rule lives in exactly one place.
    """
    return use_case.prompt + (AUTONOMY_BLOCK if use_case.autonomous else "")


def _write_if_open(stream: TextIO, data: str) -> None:
    """Write *data* to *stream*, unless it has already been closed."""
    if stream.closed:
        return
    try:
        stream.write(data)
        stream.flush()
    except ValueError:
        # Closed between the check and the write. Nothing to do and nowhere
        # safe to report it: this runs inside logging, so raising here would
        # be the traceback it is meant to prevent.
        return


def _flush_if_open(stream: TextIO) -> None:
    """Flush *stream*, unless it has already been closed."""
    if stream.closed:
        return
    try:
        stream.flush()
    except ValueError:
        return


@dataclass
class _Mirror:
    """The file the console is being copied into, or None between cases.

    One of these is shared by every tee for the life of the process, which
    is what makes a stale tee harmless: it follows the current case instead
    of holding a handle that has closed.
    """

    handle: TextIO | None = None


_MIRROR = _Mirror()


class _Tee:
    """A console stream that also writes to whatever file *mirror* holds.

    Logging handlers bind the object in sys.stderr when they are built, and
    litellm builds its handler on first import -- which happens inside the
    first case. A tee that owned its file would therefore leave every later
    case's records writing into case one's closed file, where they raised
    ValueError inside logging.emit and were lost. Owning only a reference
    to the shared mirror means a handler bound in case one keeps working,
    and its records land in the log of whichever case is running.
    """

    def __init__(self, console: TextIO, mirror: _Mirror) -> None:
        self._console = console
        self._mirror = mirror

    def write(self, data: str) -> int:
        _write_if_open(self._console, data)
        handle = self._mirror.handle
        if handle is not None:
            _write_if_open(handle, data)
        return len(data)

    def flush(self) -> None:
        _flush_if_open(self._console)
        handle = self._mirror.handle
        if handle is not None:
            _flush_if_open(handle)


@contextlib.contextmanager
def tee_stdout(path: Path) -> Iterator[None]:
    """Mirror stdout and stderr into *path* while leaving the console intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    original_out, original_err = sys.stdout, sys.stderr
    with path.open("w", encoding="utf-8") as handle:
        previous = _MIRROR.handle
        _MIRROR.handle = handle
        sys.stdout = _Tee(original_out, _MIRROR)
        sys.stderr = _Tee(original_err, _MIRROR)
        try:
            yield
        finally:
            sys.stdout, sys.stderr = original_out, original_err
            _MIRROR.handle = previous


def select_use_cases(all_cases: Sequence[UseCase], case_ids: Sequence[str]) -> list[UseCase]:
    """Filter *all_cases* down to *case_ids*, preserving the requested order."""
    if not case_ids:
        return list(all_cases)

    by_id = {case.id: case for case in all_cases}
    unknown = [case_id for case_id in case_ids if case_id not in by_id]
    if unknown:
        available = ", ".join(sorted(by_id))
        raise SystemExit(f"Unknown use case(s): {', '.join(unknown)}. Available: {available}")
    return [by_id[case_id] for case_id in case_ids]


def run_single_case(
    use_case: UseCase, index: int, settings: BenchmarkSettings
) -> dict[str, object]:
    """Run one use case end to end and persist its run record and console log.

    Returns a summary dict for the suite-level report.
    """
    run_id = uuid.uuid4().hex
    output_dir = settings.artifact_root / run_id / "default" / f"{index:03d}_{use_case.id}"
    case_dir = settings.output_root / use_case.id
    case_dir.mkdir(parents=True, exist_ok=True)

    rendered = UseCase.from_dict({**use_case.to_dict(), "prompt": build_prompt(use_case)})
    config = ExperimentConfig(
        id=run_id[:8],
        name=f"{use_case.id}_{run_id[:8]}",
        max_steps=settings.max_steps,
        timeout=settings.timeout,
        temperature=settings.temperature,
        extra={"output_dirs": {use_case.id: output_dir.as_posix()}},
    )

    with tee_stdout(case_dir / "console.log"):
        print(f"BioAgents Experiment | run_id={run_id} | cases=1")
        print()
        print("─" * 80)
        print(f"USE CASE: {use_case.name}")
        print("─" * 80)
        return _finish(rendered, use_case, config, settings, case_dir, run_id, output_dir)


def _finish(
    rendered: UseCase,
    use_case: UseCase,
    config: ExperimentConfig,
    settings: BenchmarkSettings,
    case_dir: Path,
    run_id: str,
    output_dir: Path,
) -> dict[str, object]:
    """Run one case on the v2 runtime, writing the same files v1 writes."""
    from bioagents.benchmarks.judge import heuristic_score, judge_run_result
    from bioagents.benchmarks.v2_runner import run_use_case_v2
    from bioagents.core.llm import LitellmChat

    result = run_use_case_v2(
        rendered, config, workspace_root=settings.artifact_root / run_id, image=settings.image
    )
    if settings.judge:
        try:
            score, reasoning, breakdown = judge_run_result(use_case, result, LitellmChat())
        except Exception as exc:  # a judge outage must not void the run itself  # noqa: BLE001
            logger.warning("judge unavailable (%s); scoring heuristically", exc)
            score, reasoning, breakdown = heuristic_score(use_case, result)
        result.judge_score, result.judge_reasoning = score, reasoning
        result.judge_breakdown = breakdown
    print(result.raw_output or result.error_message or "(no answer)")
    (case_dir / "run.json").write_text(
        json.dumps(
            {"run_id": run_id, "results": [result.to_dict()]},
            indent=1,
            default=str,
        ),
        encoding="utf-8",
    )
    return {
        "use_case_id": use_case.id,
        "run_id": run_id,
        "output_dir": output_dir.as_posix(),
        "failure_mode": result.failure_mode.value,
        "execution_time": result.execution_time,
        "judge_score": result.judge_score,
        "missing_deliverables": result.missing_deliverables,
    }


def parse_args(argv: Sequence[str] | None = None) -> BenchmarkSettings:
    parser = argparse.ArgumentParser(
        prog="bioagents-bench",
        description="Run the computational-biology use-case benchmark.",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=DEFAULT_USE_CASE_FILE,
        help="Use-case YAML/JSON file (default: %(default)s)",
    )
    parser.add_argument(
        "--case",
        dest="cases",
        action="append",
        default=[],
        help="Run only this use-case id; repeatable. Default: all.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory for per-case run.json and console.log (default: %(default)s)",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=DEFAULT_ARTIFACT_ROOT,
        help="Root for per-run agent output directories (default: %(default)s)",
    )
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="Per-use-case wall-clock cap in seconds (default: %(default)s)",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--judge", action="store_true", help="Enable scoring of each run.")
    parser.add_argument("--show-trace", action="store_true", help="Print the per-step trace.")
    parser.add_argument(
        "--image",
        default=None,
        help="Sandbox image for runs (default: the runtime's own).",
    )
    parser.add_argument("--list", action="store_true", help="List available use cases and exit.")

    args = parser.parse_args(argv)

    if args.list:
        for case in load_use_cases_from_file(args.file):
            print(f"{case.id:30} {case.name}")
        raise SystemExit(0)

    return BenchmarkSettings(
        use_case_file=args.file,
        output_root=args.out,
        artifact_root=args.artifact_root,
        case_ids=tuple(args.cases),
        max_steps=args.max_steps,
        timeout=args.timeout,
        temperature=args.temperature,
        judge=args.judge,
        show_trace=args.show_trace,
        image=args.image,
    )


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # A benchmark that silently ran without the provider key in .env would
    # look like a model failure, so this happens before anything reads it.
    load_env_and_log()
    settings = parse_args(argv)

    use_cases = select_use_cases(
        load_use_cases_from_file(settings.use_case_file), settings.case_ids
    )
    if not use_cases:
        raise SystemExit(f"No use cases found in {settings.use_case_file}")

    started = datetime.now(tz=UTC)
    summaries: list[dict[str, object]] = []
    for index, use_case in enumerate(use_cases, start=1):
        print(f"\n=== [{index}/{len(use_cases)}] {use_case.id} ===", file=sys.stderr)
        summaries.append(run_single_case(use_case, index, settings))

    report = {
        "started_at": started.isoformat(),
        "finished_at": datetime.now(tz=UTC).isoformat(),
        "use_case_file": settings.use_case_file.as_posix(),
        "cases": summaries,
    }
    settings.output_root.mkdir(parents=True, exist_ok=True)
    report_path = settings.output_root / "suite.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    print(f"\nSuite report: {report_path}", file=sys.stderr)
    for summary in summaries:
        elapsed = summary.get("execution_time")
        elapsed_text = f"{elapsed:.0f}s" if isinstance(elapsed, (int, float)) else "n/a"
        print(
            f"  {summary['use_case_id']:30} {summary['failure_mode']!s:12} {elapsed_text:>8}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
