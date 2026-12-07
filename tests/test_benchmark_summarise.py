"""Tests for the benchmark table.

The table is what a claim about this project is argued from, so the thing
worth pinning is that it cannot overstate: an estimate must never render as
a measurement, and an unpriced run must never render as a free one.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from bioagents.benchmarks.summarise import UNPRICED, Row, estimate_cost, main, read_runs, render

if TYPE_CHECKING:
    from pathlib import Path

MODEL = "openrouter/z-ai/glm-5.3-flash"


def _run(tmp_path: Path, case: str, **usage: object) -> None:
    directory = tmp_path / case
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "run.json").write_text(
        json.dumps(
            {
                "run_id": "x",
                "results": [
                    {
                        "use_case_id": case,
                        "failure_mode": "completed",
                        "execution_time": 100.0,
                        "time_breakdown": {"model_sec": 60.0, "sandbox_sec": 30.0},
                        "token_usage": usage,
                        "missing_deliverables": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def _row(**kwargs: object) -> Row:
    base = {
        "case": "c",
        "outcome": "completed",
        "wall_sec": 1.0,
        "model_sec": 1.0,
        "sandbox_sec": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
        "calls": None,
        "cost_usd": None,
        "missing": (),
    }
    return Row(**{**base, **kwargs})  # type: ignore[arg-type]  # test double


# -- reading -------------------------------------------------------------


def test_every_run_under_the_directory_is_read(tmp_path: Path) -> None:
    _run(tmp_path, "a", input_tokens=1, output_tokens=2)
    _run(tmp_path, "b", input_tokens=3, output_tokens=4)
    rows = read_runs(tmp_path)
    assert [r.case for r in rows] == ["a", "b"]
    assert rows[1].total_tokens == 7


def test_a_run_recorded_before_cost_tracking_still_reads(tmp_path: Path) -> None:
    # The fields simply are not there; the table must not crash on them.
    _run(tmp_path, "old", input_tokens=10, output_tokens=5)
    row = read_runs(tmp_path)[0]
    assert row.cost_usd is None
    assert row.calls is None
    assert row.cached_tokens == 0


def test_a_run_json_without_results_key_yields_no_rows(tmp_path: Path) -> None:
    """An incomplete run.json missing 'results' must not crash read_runs."""
    directory = tmp_path / "empty_case"
    directory.mkdir()
    (directory / "run.json").write_text('{"run_id": "x"}', encoding="utf-8")
    assert read_runs(tmp_path) == []


# -- what the table may and may not claim --------------------------------


def test_an_unpriced_run_is_named_not_shown_as_free() -> None:
    table = render([_row(case="x", input_tokens=10, output_tokens=5)])
    assert UNPRICED in table
    assert "$0.0000" not in table


def test_an_estimate_is_marked_as_an_upper_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a recorded cache split every input token is priced as fresh.

    A bound rendered as a measurement is exactly the number that ends up
    quoted in a README and cannot be defended later.
    """
    from bioagents.core import pricing

    flash = pricing.Price(input_usd=1.5e-07, output_usd=5e-07, cached_input_usd=3e-08)
    monkeypatch.setattr("bioagents.benchmarks.summarise.price_for", lambda model: flash)
    table = render([_row(input_tokens=1_000_000, output_tokens=0)], estimate_with=MODEL)
    assert "≤$" in table


def test_a_measured_cost_is_not_marked_as_an_estimate() -> None:
    table = render([_row(cost_usd=0.0123, input_tokens=10, output_tokens=5)], estimate_with=MODEL)
    assert "$0.0123" in table
    assert "≤$0.0123" not in table


def test_the_total_is_bounded_when_any_row_was_estimated(monkeypatch: pytest.MonkeyPatch) -> None:
    from bioagents.core import pricing

    flash = pricing.Price(input_usd=1.5e-07, output_usd=5e-07, cached_input_usd=3e-08)
    monkeypatch.setattr("bioagents.benchmarks.summarise.price_for", lambda model: flash)
    rows = [_row(cost_usd=0.01, input_tokens=1), _row(input_tokens=1_000_000)]
    assert "≤$" in render(rows, estimate_with=MODEL).splitlines()[-1]


def test_the_total_is_exact_when_every_row_was_measured() -> None:
    rows = [_row(cost_usd=0.01, input_tokens=1), _row(cost_usd=0.02, input_tokens=1)]
    last = render(rows).splitlines()[-1]
    assert "$0.0300" in last
    assert "≤" not in last


# -- the estimate itself -------------------------------------------------


def test_the_estimate_uses_the_models_published_rates(monkeypatch: pytest.MonkeyPatch) -> None:
    # The rates are supplied here rather than read from whichever litellm is
    # installed: its table changes between releases, and a test that reads it
    # tests the release, not the arithmetic.
    from bioagents.core import pricing

    flash = pricing.Price(input_usd=1.5e-07, output_usd=5e-07, cached_input_usd=3e-08)
    monkeypatch.setattr("bioagents.benchmarks.summarise.price_for", lambda model: flash)
    cost = estimate_cost(_row(input_tokens=1_000_000, output_tokens=1_000_000), MODEL)
    # $0.15/M in + $0.50/M out: both rates applied, not one blended one.
    assert cost == pytest.approx(0.65)


def test_an_unknown_model_cannot_be_estimated() -> None:
    assert estimate_cost(_row(input_tokens=10), "nobody/prices-this") is None


# -- the command ---------------------------------------------------------


def test_an_empty_directory_is_an_error_not_an_empty_table(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as raised:
        main([str(tmp_path)])
    assert raised.value.code != 0


def test_the_command_prints_a_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _run(tmp_path, "case1", input_tokens=10, output_tokens=5, cost_usd=0.5)
    assert main([str(tmp_path)]) == 0
    assert "case1" in capsys.readouterr().out
