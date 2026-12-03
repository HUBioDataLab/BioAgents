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

from bioagents.benchmarks.experiment_runner import run_experiment
from bioagents.benchmarks.use_case_loader import load_use_cases_from_file
from bioagents.benchmarks.use_case_models import ExperimentConfig, UseCase

logger = logging.getLogger(__name__)

DEFAULT_USE_CASE_FILE = Path("use_cases/benchmark7.yaml")
DEFAULT_OUTPUT_ROOT = Path("runs")
DEFAULT_ARTIFACT_ROOT = Path("generated_artifacts/experiments")

#: Appended to prompts of use cases declaring ``autonomous: true``. Kept verbatim
#: from the original benchmark so re-runs stay byte-comparable with ``runs/``.
AUTONOMY_BLOCK = (
    " - Do not ask for user input. Run autonomously."
    " - Use available tools that compute the requested scientific quantity."
    " If the required capability is unavailable, report that limitation and"
    " preserve partial results; do not substitute a different calculation or"
    " fabricate results."
    " - Use preinstalled sandbox dependencies. Do not dynamically install,"
    " upgrade, or downgrade packages; report missing dependencies clearly."
    " Use valid Python literals for multiline strings."
    " - Final Answer Delivery: If using the Python execution sandbox, finish by"
    " calling its provided final_answer function; do not import it. Agents"
    " outside the Python sandbox should return their results through normal"
    " agent messages. Report completed computations, partial results, and"
    " unavailable capabilities separately."
)

#: The v2 equivalent. Shorter because v2 agents write code rather than
#: selecting tools, so most of the v1 block was telling them about a tool
#: protocol that no longer exists. The two substantive rules survive: do not
#: install packages, and do not fabricate a result you could not compute.
AUTONOMY_BLOCK_V2 = (
    "\n\nRun autonomously; do not ask for input. Everything you write goes in"
    " /workspace, which is the run's output directory. The sandbox's packages"
    " are fixed: do not install, upgrade or downgrade anything — report a"
    " missing dependency instead. If you cannot compute what was asked, say so"
    " and keep the partial result; never substitute a different calculation."
)

OUTPUT_DIR_BLOCK = (
    "\n\n\n[EXPERIMENT OUTPUT DIRECTORY]\n"
    "Save this task's outputs under {output_dir}. "
    "Use the declared parameters of your available tools."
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
    engine: str = "v1"
    image: str | None = None


def build_prompt(use_case: UseCase, output_dir: Path, *, engine: str = "v1") -> str:
    """Return the fully rendered prompt for *use_case*.

    The raw task statement is kept in the YAML; the autonomy preamble and the
    output-directory block are appended here so that the stored use-case file
    stays readable and the rendering rule lives in exactly one place.

    The v1 rendering is byte-for-byte what produced the runs in ``runs/``, so
    a re-run stays comparable. v2 gets its own preamble because it has a
    workspace rather than an output-directory argument.
    """
    prompt = use_case.prompt
    if engine == "v2":
        return prompt + (AUTONOMY_BLOCK_V2 if use_case.autonomous else "")
    if use_case.autonomous:
        prompt += AUTONOMY_BLOCK
    return prompt + OUTPUT_DIR_BLOCK.format(output_dir=output_dir.as_posix())


@contextlib.contextmanager
def tee_stdout(path: Path) -> Iterator[None]:
    """Mirror stdout and stderr into *path* while leaving the console intact."""

    class _Tee:
        def __init__(self, *streams: TextIO) -> None:
            self._streams = streams

        def write(self, data: str) -> int:
            for stream in self._streams:
                stream.write(data)
                stream.flush()
            return len(data)

        def flush(self) -> None:
            for stream in self._streams:
                stream.flush()

    path.parent.mkdir(parents=True, exist_ok=True)
    original_out, original_err = sys.stdout, sys.stderr
    with path.open("w", encoding="utf-8") as handle:
        sys.stdout = _Tee(original_out, handle)
        sys.stderr = _Tee(original_err, handle)
        try:
            yield
        finally:
            sys.stdout, sys.stderr = original_out, original_err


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

    rendered = UseCase.from_dict(
        {**use_case.to_dict(), "prompt": build_prompt(use_case, output_dir, engine=settings.engine)}
    )
    config = ExperimentConfig(
        id=run_id[:8],
        name=f"{use_case.id}_{run_id[:8]}",
        max_steps=settings.max_steps,
        timeout=settings.timeout,
        temperature=settings.temperature,
        extra={"output_dirs": {use_case.id: output_dir.as_posix()}},
    )

    with tee_stdout(case_dir / "console.log"):
        print(f"BioAgents Experiment | run_id={run_id} | engine={settings.engine} | cases=1")
        print()
        print("─" * 80)
        print(f"USE CASE: {use_case.name}")
        print("─" * 80)
        if settings.engine == "v2":
            return _finish_v2(rendered, use_case, config, settings, case_dir, run_id, output_dir)
        experiment = run_experiment(
            [rendered],
            config=config,
            skip_judge=not settings.judge,
            show_trace=settings.show_trace,
            run_id=run_id,
            save_results=False,
        )

    record = experiment.to_dict() if hasattr(experiment, "to_dict") else experiment
    (case_dir / "run.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")

    result = experiment.results[0] if experiment.results else None
    return {
        "use_case_id": use_case.id,
        "run_id": run_id,
        "output_dir": output_dir.as_posix(),
        "failure_mode": getattr(getattr(result, "failure_mode", None), "value", None),
        "execution_time": getattr(result, "execution_time", None),
        "judge_score": getattr(result, "judge_score", None),
        "missing_deliverables": getattr(result, "missing_deliverables", None),
    }


def _finish_v2(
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
        except Exception as exc:  # a judge outage must not void the run itself
            logger.warning("judge unavailable (%s); scoring heuristically", exc)
            score, reasoning, breakdown = heuristic_score(use_case, result)
        result.judge_score, result.judge_reasoning = score, reasoning
        result.judge_breakdown = breakdown
    print(result.raw_output or result.error_message or "(no answer)")
    (case_dir / "run.json").write_text(
        json.dumps(
            {"run_id": run_id, "engine": "v2", "results": [result.to_dict()]},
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
        "--engine",
        choices=("v1", "v2"),
        default="v1",
        help="Runtime to benchmark: v1 is the LangGraph tree, v2 the planner "
        "and scheduler (default: %(default)s)",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Sandbox image for --engine v2 (default: the runtime's own).",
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
        engine=args.engine,
        image=args.image,
    )


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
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
