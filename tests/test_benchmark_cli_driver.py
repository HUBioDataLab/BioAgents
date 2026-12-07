"""Tests for the benchmark driver's own behaviour: one case, then the sweep.

``test_benchmark_cli.py`` pins what the driver *asks* (prompt rendering, case
selection, settings). This file pins what it *does*: which files land where,
that one case's crash cannot take the sweep with it, that a judge outage
degrades to the heuristic instead of voiding the run, and that the console
mirror survives a file that has already been closed under it.

The runtime is faked at the module boundary (``run_use_case_v2``), so nothing
here starts a container or reaches a model.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from bioagents.benchmarks import cli, judge, v2_runner
from bioagents.benchmarks.cli import (
    BenchmarkSettings,
    _flush_if_open,
    _write_if_open,
    main,
    parse_args,
    run_single_case,
)
from bioagents.benchmarks.use_case_models import (
    FailureMode,
    JudgeBreakdown,
    RunResult,
    UseCase,
)

if TYPE_CHECKING:
    from pathlib import Path


def _settings(tmp_path: Path, **overrides: Any) -> BenchmarkSettings:
    base: dict[str, Any] = {
        "use_case_file": tmp_path / "cases.yaml",
        "output_root": tmp_path / "runs",
        "artifact_root": tmp_path / "artifacts",
        "case_ids": (),
        "max_steps": 7,
        "timeout": 11,
        "temperature": 0.5,
        "judge": False,
        "show_trace": False,
    }
    base.update(overrides)
    return BenchmarkSettings(**base)


def _result(**overrides: Any) -> RunResult:
    base: dict[str, Any] = {
        "use_case_id": "uc1",
        "use_case_name": "Case one",
        "prompt": "p",
        "execution_time": 12.5,
        "total_steps": 2,
        "workflow_completed": True,
        "agent_flow": ["coder"],
        "tool_calls": [],
        "final_messages": ["done"],
        "raw_output": "the answer",
    }
    base.update(overrides)
    return RunResult(**base)


@pytest.fixture
def case() -> UseCase:
    return UseCase(id="uc1", name="Case one", prompt="Do the thing.", autonomous=False)


@pytest.fixture
def fake_runtime(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace the v2 runtime with a recorder; return the calls it saw."""
    calls: list[dict[str, Any]] = []

    def fake_run(use_case: UseCase, config: Any, **kwargs: Any) -> RunResult:
        calls.append({"use_case": use_case, "config": config, **kwargs})
        return _result()

    monkeypatch.setattr(v2_runner, "run_use_case_v2", fake_run)
    return calls


def _write_case_file(path: Path, *ids: str) -> None:
    body = "use_cases:\n" + "".join(
        f"  - id: {case_id}\n    name: Case {case_id}\n    prompt: do {case_id}\n"
        f"    autonomous: false\n"
        for case_id in ids
    )
    path.write_text(body, encoding="utf-8")


# --------------------------------------------------------------------------
# The console mirror, when the file under it has closed
# --------------------------------------------------------------------------


class _ClosedStream:
    """A stream that reports itself closed, as a finished log file does."""

    closed = True

    def write(self, data: str) -> int:  # pragma: no cover - must never be called
        raise AssertionError("wrote to a stream that said it was closed")

    def flush(self) -> None:  # pragma: no cover - must never be called
        raise AssertionError("flushed a stream that said it was closed")


class _LyingStream:
    """Reports itself open, then raises as a file closed mid-write does.

    This is the real race: the sandbox's reader thread checks ``closed``,
    the case ends, and the write lands on the closed handle.
    """

    closed = False

    def __init__(self) -> None:
        self.attempts = 0

    def write(self, data: str) -> int:
        self.attempts += 1
        raise ValueError("I/O operation on closed file")

    def flush(self) -> None:
        self.attempts += 1
        raise ValueError("I/O operation on closed file")


def test_a_write_to_a_closed_stream_is_dropped_without_touching_it() -> None:
    """Checked first so the common case costs nothing and raises nothing."""
    # Act / Assert: _ClosedStream raises if it is written to at all.
    _write_if_open(_ClosedStream(), "late record\n")  # type: ignore[arg-type]


def test_a_write_that_loses_the_race_is_swallowed_rather_than_raised() -> None:
    """This runs inside logging.emit; raising here is the traceback per late
    record that the mirror exists to prevent."""
    # Arrange
    stream = _LyingStream()

    # Act
    _write_if_open(stream, "late record\n")  # type: ignore[arg-type]

    # Assert: it really did try, and really did not propagate.
    assert stream.attempts == 1


def test_a_flush_of_a_closed_stream_is_dropped_without_touching_it() -> None:
    # Act / Assert
    _flush_if_open(_ClosedStream())  # type: ignore[arg-type]


def test_a_flush_that_loses_the_race_is_swallowed_rather_than_raised() -> None:
    # Arrange
    stream = _LyingStream()

    # Act
    _flush_if_open(stream)  # type: ignore[arg-type]

    # Assert
    assert stream.attempts == 1


def test_flushing_the_console_also_flushes_the_mirror_file(tmp_path: Path) -> None:
    """Without the mirror flush, a case that is killed mid-run leaves a log
    with the last few hundred lines missing -- exactly the lines wanted."""
    # Arrange
    log = tmp_path / "console.log"

    # Act: write without a newline, then flush explicitly, and read the file
    # from inside the context while it is still open.
    import sys

    with cli.tee_stdout(log):
        sys.stdout.write("unterminated line")
        sys.stdout.flush()
        mirrored = log.read_text(encoding="utf-8")

    # Assert
    assert mirrored == "unterminated line"


# --------------------------------------------------------------------------
# Running one case
# --------------------------------------------------------------------------


def test_a_case_writes_its_run_json_and_console_log_under_its_own_id(
    tmp_path: Path, case: UseCase, fake_runtime: list[dict[str, Any]]
) -> None:
    """Per-case directories are what keep one crash from clobbering another
    case's artefacts."""
    # Arrange
    settings = _settings(tmp_path)

    # Act
    summary = run_single_case(case, 1, settings)

    # Assert
    case_dir = tmp_path / "runs" / "uc1"
    record = json.loads((case_dir / "run.json").read_text(encoding="utf-8"))
    assert record["run_id"] == summary["run_id"]
    assert record["results"][0]["use_case_id"] == "uc1"
    assert "USE CASE: Case one" in (case_dir / "console.log").read_text(encoding="utf-8")


def test_a_case_summary_reports_what_the_sweep_table_prints(
    tmp_path: Path, case: UseCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """These six keys are the whole suite report; a missing one is a KeyError
    at the end of an hour-long sweep."""
    # Arrange
    monkeypatch.setattr(
        v2_runner,
        "run_use_case_v2",
        lambda *a, **k: _result(
            failure_mode=FailureMode.INCOMPLETE, missing_deliverables=["task_result.json"]
        ),
    )

    # Act
    summary = run_single_case(case, 3, _settings(tmp_path))

    # Assert
    assert summary["use_case_id"] == "uc1"
    assert summary["failure_mode"] == "incomplete"
    assert summary["execution_time"] == pytest.approx(12.5)
    assert summary["judge_score"] is None
    assert summary["missing_deliverables"] == ["task_result.json"]
    assert summary["output_dir"].endswith("/default/003_uc1")


def test_a_case_passes_its_settings_through_to_the_runtime(
    tmp_path: Path, case: UseCase, fake_runtime: list[dict[str, Any]]
) -> None:
    """--max-steps, --timeout, --temperature and --image are only meaningful
    if they reach the thing that runs the case."""
    # Arrange
    settings = _settings(tmp_path, image="bioagents-sandbox:test")

    # Act
    run_single_case(case, 1, settings)

    # Assert
    call = fake_runtime[0]
    assert call["image"] == "bioagents-sandbox:test"
    assert call["config"].max_steps == 7
    assert call["config"].timeout == 11
    assert call["config"].temperature == pytest.approx(0.5)
    assert call["workspace_root"].parent == tmp_path / "artifacts"


def test_a_case_hands_the_runtime_the_rendered_prompt_not_the_raw_one(
    tmp_path: Path, fake_runtime: list[dict[str, Any]]
) -> None:
    """The autonomy preamble is appended here; a runtime given the raw prompt
    would run a different experiment from the one the golden fixture pins."""
    # Arrange
    autonomous = UseCase(id="uc1", name="Case one", prompt="Do the thing.", autonomous=True)

    # Act
    run_single_case(autonomous, 1, _settings(tmp_path))

    # Assert
    assert fake_runtime[0]["use_case"].prompt == cli.build_prompt(autonomous)
    assert cli.AUTONOMY_BLOCK in fake_runtime[0]["use_case"].prompt


def test_the_answer_is_echoed_to_the_case_log(
    tmp_path: Path, case: UseCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The log is what a reviewer reads without unpacking run.json."""
    # Arrange
    monkeypatch.setattr(v2_runner, "run_use_case_v2", lambda *a, **k: _result(raw_output="42"))

    # Act
    run_single_case(case, 1, _settings(tmp_path))

    # Assert
    assert "42" in (tmp_path / "runs" / "uc1" / "console.log").read_text(encoding="utf-8")


def test_a_case_that_produced_no_answer_falls_back_to_its_error_then_to_a_marker(
    tmp_path: Path, case: UseCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty log would be indistinguishable from a driver that never ran."""
    # Arrange
    monkeypatch.setattr(
        v2_runner, "run_use_case_v2", lambda *a, **k: _result(raw_output=None, error_message="boom")
    )

    # Act
    run_single_case(case, 1, _settings(tmp_path))
    with_error = (tmp_path / "runs" / "uc1" / "console.log").read_text(encoding="utf-8")

    monkeypatch.setattr(
        v2_runner, "run_use_case_v2", lambda *a, **k: _result(raw_output=None, error_message=None)
    )
    run_single_case(case, 1, _settings(tmp_path))
    with_nothing = (tmp_path / "runs" / "uc1" / "console.log").read_text(encoding="utf-8")

    # Assert
    assert "boom" in with_error
    assert "(no answer)" in with_nothing


# --------------------------------------------------------------------------
# Judging
# --------------------------------------------------------------------------


def test_judging_attaches_the_score_reasoning_and_breakdown_to_the_record(
    tmp_path: Path,
    case: UseCase,
    fake_runtime: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--judge is only useful if its verdict survives into run.json."""
    # Arrange
    monkeypatch.setattr(
        judge,
        "judge_run_result",
        lambda *a, **k: (4.25, "solid", JudgeBreakdown(correctness=4.0)),
    )
    monkeypatch.setattr("bioagents.core.llm.LitellmChat", lambda *a, **k: object())

    # Act
    summary = run_single_case(case, 1, _settings(tmp_path, judge=True))

    # Assert
    record = json.loads((tmp_path / "runs" / "uc1" / "run.json").read_text(encoding="utf-8"))
    assert summary["judge_score"] == pytest.approx(4.25)
    assert record["results"][0]["judge_reasoning"] == "solid"
    assert record["results"][0]["judge_breakdown"]["correctness"] == 4.0


def test_a_judge_outage_degrades_to_the_heuristic_instead_of_voiding_the_run(
    tmp_path: Path,
    case: UseCase,
    fake_runtime: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An hour of compute must not be thrown away because the judge's
    provider was down for the thirty seconds after it."""

    # Arrange
    def explode(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("provider unreachable")

    monkeypatch.setattr(judge, "judge_run_result", explode)
    monkeypatch.setattr(
        judge, "heuristic_score", lambda *a, **k: (2.0, "heuristic verdict", JudgeBreakdown())
    )
    monkeypatch.setattr("bioagents.core.llm.LitellmChat", lambda *a, **k: object())

    # Act
    with caplog.at_level("WARNING"):
        summary = run_single_case(case, 1, _settings(tmp_path, judge=True))

    # Assert
    assert summary["judge_score"] == pytest.approx(2.0)
    assert "provider unreachable" in caplog.text
    assert "scoring heuristically" in caplog.text


def test_a_run_is_left_unscored_when_judging_was_not_asked_for(
    tmp_path: Path,
    case: UseCase,
    fake_runtime: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default-on judging would spend money on every local sweep."""

    # Arrange
    def never(*_a: Any, **_k: Any) -> None:
        raise AssertionError("the judge was called without --judge")

    monkeypatch.setattr(judge, "judge_run_result", never)
    monkeypatch.setattr(judge, "heuristic_score", never)

    # Act
    summary = run_single_case(case, 1, _settings(tmp_path, judge=False))

    # Assert
    assert summary["judge_score"] is None


# --------------------------------------------------------------------------
# --list
# --------------------------------------------------------------------------


def test_listing_the_cases_prints_each_id_with_its_name_and_exits_clean(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--list is a query, not a failure; a non-zero exit would break scripts."""
    # Arrange
    path = tmp_path / "cases.yaml"
    _write_case_file(path, "task_a", "task_b")

    # Act / Assert
    with pytest.raises(SystemExit) as exit_info:
        parse_args(["--file", str(path), "--list"])

    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "task_a" in out
    assert "Case task_b" in out


# --------------------------------------------------------------------------
# The sweep
# --------------------------------------------------------------------------


def test_a_sweep_runs_every_case_and_writes_one_suite_report(
    tmp_path: Path, fake_runtime: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """suite.json is the artefact the benchmark claim is read off."""
    # Arrange
    path = tmp_path / "cases.yaml"
    _write_case_file(path, "task_a", "task_b")
    monkeypatch.setattr(cli, "load_env_and_log", lambda: None)

    # Act
    exit_code = main(
        [
            "--file",
            str(path),
            "--out",
            str(tmp_path / "runs"),
            "--artifact-root",
            str(tmp_path / "art"),
        ]
    )

    # Assert
    assert exit_code == 0
    report = json.loads((tmp_path / "runs" / "suite.json").read_text(encoding="utf-8"))
    assert [c["use_case_id"] for c in report["cases"]] == ["task_a", "task_b"]
    assert report["use_case_file"] == path.as_posix()
    assert report["started_at"] <= report["finished_at"]
    assert len(fake_runtime) == 2


def test_a_sweep_honours_case_selection_and_its_order(
    tmp_path: Path, fake_runtime: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """--case is how a failing task is re-run on its own."""
    # Arrange
    path = tmp_path / "cases.yaml"
    _write_case_file(path, "task_a", "task_b", "task_c")
    monkeypatch.setattr(cli, "load_env_and_log", lambda: None)

    # Act
    main(
        [
            "--file",
            str(path),
            "--out",
            str(tmp_path / "runs"),
            "--artifact-root",
            str(tmp_path / "art"),
            "--case",
            "task_c",
            "--case",
            "task_a",
        ]
    )

    # Assert
    report = json.loads((tmp_path / "runs" / "suite.json").read_text(encoding="utf-8"))
    assert [c["use_case_id"] for c in report["cases"]] == ["task_c", "task_a"]


def test_a_sweep_that_selected_nothing_refuses_rather_than_reporting_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty suite.json with exit 0 reads as 'the benchmark passed'."""
    # Arrange
    path = tmp_path / "cases.yaml"
    path.write_text("use_cases: []\n", encoding="utf-8")
    monkeypatch.setattr(cli, "load_env_and_log", lambda: None)

    # Act / Assert
    with pytest.raises(SystemExit, match="No use cases found"):
        main(["--file", str(path), "--out", str(tmp_path / "runs")])


def test_a_sweep_loads_the_environment_before_it_reads_a_single_setting(
    tmp_path: Path, fake_runtime: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A benchmark run without the provider key in .env looks like a model
    failure for an hour before anyone checks."""
    # Arrange
    order: list[str] = []
    path = tmp_path / "cases.yaml"
    _write_case_file(path, "task_a")
    monkeypatch.setattr(cli, "load_env_and_log", lambda: order.append("env"))
    real_parse = cli.parse_args
    monkeypatch.setattr(
        cli, "parse_args", lambda argv=None: (order.append("args"), real_parse(argv))[1]
    )

    # Act
    main(["--file", str(path), "--out", str(tmp_path / "runs"), "--artifact-root", str(tmp_path)])

    # Assert
    assert order == ["env", "args"]


def test_the_sweep_table_prints_a_rounded_time_per_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The closing table is the only output a long sweep leaves on screen."""
    # Arrange
    path = tmp_path / "cases.yaml"
    _write_case_file(path, "task_a")
    monkeypatch.setattr(cli, "load_env_and_log", lambda: None)
    monkeypatch.setattr(
        v2_runner,
        "run_use_case_v2",
        lambda *a, **k: _result(execution_time=12.5, failure_mode=FailureMode.TIMEOUT),
    )

    # Act
    main(["--file", str(path), "--out", str(tmp_path / "runs"), "--artifact-root", str(tmp_path)])

    # Assert
    err = capsys.readouterr().err
    assert "task_a" in err
    assert "timeout" in err
    assert "12s" in err
    assert "suite.json" in err


def test_the_sweep_table_says_n_a_when_a_case_reported_no_elapsed_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Formatting None as a float is a TypeError at the very end of a sweep,
    after every case has already been paid for."""
    # Arrange
    path = tmp_path / "cases.yaml"
    _write_case_file(path, "task_a")
    monkeypatch.setattr(cli, "load_env_and_log", lambda: None)
    monkeypatch.setattr(v2_runner, "run_use_case_v2", lambda *a, **k: _result())
    real_run_single_case = cli.run_single_case

    def drop_the_time(*args: Any, **kwargs: Any) -> dict[str, object]:
        summary = real_run_single_case(*args, **kwargs)
        return {**summary, "execution_time": None}

    monkeypatch.setattr(cli, "run_single_case", drop_the_time)

    # Act
    main(["--file", str(path), "--out", str(tmp_path / "runs"), "--artifact-root", str(tmp_path)])

    # Assert
    assert "n/a" in capsys.readouterr().err
