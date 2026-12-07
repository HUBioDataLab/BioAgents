"""Tests for the judge's heuristic fallback and the sections it builds.

When the model judge is unreachable the heuristic is what scores the run, so
its arithmetic decides what the benchmark reports. The property that matters
most is the deliverable cap: a run that wrote none of the files it was told to
write must not be rescued by having produced a lot of prose. Everything below
asserts a number or a specific sentence, not merely that the code ran.
"""

from __future__ import annotations

from typing import Any

import pytest

from bioagents.benchmarks.judge import (
    _build_criteria_section,
    _build_error_section,
    _build_reference_section,
    _build_tools_summary,
    heuristic_score,
)
from bioagents.benchmarks.use_case_models import (
    FailureMode,
    RunResult,
    ToolCallRecord,
    UseCase,
)


def _case(**kwargs: Any) -> UseCase:
    base: dict[str, Any] = {"id": "uc", "name": "Dock", "prompt": "Dock aspirin."}
    base.update(kwargs)
    return UseCase(**base)


def _result(**kwargs: Any) -> RunResult:
    base: dict[str, Any] = {
        "use_case_id": "uc",
        "use_case_name": "Dock",
        "prompt": "Dock aspirin.",
        "execution_time": 12.0,
        "total_steps": 2,
        "workflow_completed": True,
        "agent_flow": ["docking"],
        "tool_calls": [],
        "final_messages": ["Best score -9.4."],
    }
    base.update(kwargs)
    return RunResult(**base)


# --------------------------------------------------------------------------
# Completion
# --------------------------------------------------------------------------


def test_completing_the_workflow_is_worth_two_of_the_five_points() -> None:
    """The single largest component of the heuristic; the rest hangs off it."""
    # Arrange: nothing else scores — no expectations, output under 100 chars.
    completed = _result(workflow_completed=True, raw_output="short")
    failed = _result(workflow_completed=False, raw_output="short")

    # Act
    done, _, _ = heuristic_score(_case(), completed)
    not_done, _, _ = heuristic_score(_case(), failed)

    # Assert
    assert done == pytest.approx(2.0)
    assert not_done == pytest.approx(0.0)


def test_an_incomplete_run_is_told_which_failure_mode_ended_it() -> None:
    """'Did not complete' without the mode sends a reader back to the logs."""
    # Act
    _, reasoning, _ = heuristic_score(
        _case(), _result(workflow_completed=False, failure_mode=FailureMode.TIMEOUT)
    )

    # Assert
    assert "Workflow did NOT complete (timeout)" in reasoning


# --------------------------------------------------------------------------
# Expectation coverage
# --------------------------------------------------------------------------


def test_agent_coverage_is_scored_as_the_fraction_of_expected_agents_seen() -> None:
    """Half the expected agents is half a point, not a pass or a fail."""
    # Arrange
    case = _case(expected_agents=["docking", "chemistry"])
    result = _result(agent_flow=["docking"], raw_output="short")

    # Act
    score, reasoning, _ = heuristic_score(case, result)

    # Assert: 2.0 for completion + 0.5 for one of two agents.
    assert score == pytest.approx(2.5)
    assert "Agent coverage: 1/2" in reasoning


def test_a_case_that_expects_no_agents_is_not_scored_on_agents_at_all() -> None:
    """Awarding the point for free would make unspecified cases score higher."""
    # Act
    score, reasoning, _ = heuristic_score(_case(), _result(raw_output="short"))

    # Assert
    assert score == pytest.approx(2.0)
    assert "Agent coverage" not in reasoning


def test_tool_coverage_counts_the_tools_the_run_actually_called() -> None:
    """The run's own tool_calls, not the agent names, are the evidence."""
    # Arrange
    case = _case(expected_tools=["dock", "fold", "blast"])
    result = _result(
        tool_calls=[ToolCallRecord(tool_name="dock"), ToolCallRecord(tool_name="dock")],
        raw_output="short",
    )

    # Act
    score, reasoning, _ = heuristic_score(case, result)

    # Assert: 2.0 + 1/3 of a point; a repeated call is still one tool covered.
    assert score == pytest.approx(2.0 + 1 / 3)
    assert "Tool coverage: 1/3" in reasoning


def test_expected_content_is_matched_without_regard_to_case() -> None:
    """The strings are authored in prose; an agent writing 'Affinity' passes."""
    # Arrange
    case = _case(expected_output_contains=["affinity", "kcal/mol"])
    result = _result(raw_output="Binding AFFINITY was -9.4 KCAL/MOL.")

    # Act
    score, reasoning, _ = heuristic_score(case, result)

    # Assert: 2.0 + both strings found.
    assert score == pytest.approx(3.0)
    assert "Expected content: 2/2" in reasoning


def test_expected_content_missing_from_an_empty_answer_scores_nothing_for_it() -> None:
    """A run with no output must not match by accident on the empty string."""
    # Arrange
    case = _case(expected_output_contains=["affinity"])

    # Act
    score, reasoning, _ = heuristic_score(case, _result(raw_output=None))

    # Assert
    assert score == pytest.approx(2.0)
    assert "Expected content: 0/1" in reasoning


# --------------------------------------------------------------------------
# Output length
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("length", "bonus", "note"),
    [
        (501, 1.0, "Substantial output produced."),
        (500, 0.5, "Brief output produced."),
        (101, 0.5, "Brief output produced."),
        (100, 0.0, "Output is very short or empty."),
        (0, 0.0, "Output is very short or empty."),
    ],
)
def test_the_output_length_bonus_sits_on_the_documented_thresholds(
    length: int, bonus: float, note: str
) -> None:
    """The boundaries are 500 and 100 exclusive. An off-by-one here shifts
    every unjudged run's score."""
    # Arrange
    result = _result(raw_output="x" * length)

    # Act
    score, reasoning, _ = heuristic_score(_case(), result)

    # Assert
    assert score == pytest.approx(2.0 + bonus)
    assert note in reasoning


# --------------------------------------------------------------------------
# Deliverables: the cap that stops prose standing in for files
# --------------------------------------------------------------------------


def test_a_run_that_wrote_none_of_its_required_files_scores_zero() -> None:
    """Issue #87. Before the cap, a chatty run that produced no artefact at
    all scored above 3 and read as a success."""
    # Arrange
    case = _case(expected_output_files=["task_result.json", "plot.png"])
    result = _result(raw_output="x" * 2000, missing_deliverables=["task_result.json", "plot.png"])

    # Act
    score, reasoning, _ = heuristic_score(case, result)

    # Assert
    assert score == pytest.approx(0.0)
    assert "Deliverables: 0/2 required files written." in reasoning
    assert "Missing: task_result.json, plot.png." in reasoning


def test_missing_half_the_deliverables_halves_the_score() -> None:
    """The cap is proportional, so a partial delivery is partly credited."""
    # Arrange
    case = _case(expected_output_files=["a.json", "b.csv"])
    uncapped = heuristic_score(_case(), _result(raw_output="x" * 2000))[0]

    # Act
    score, reasoning, _ = heuristic_score(
        case, _result(raw_output="x" * 2000, missing_deliverables=["b.csv"])
    )

    # Assert
    assert score == pytest.approx(uncapped / 2)
    assert "Deliverables: 1/2 required files written." in reasoning


def test_a_complete_delivery_is_not_penalised_and_lists_no_missing_file() -> None:
    """The cap must be a no-op when everything asked for was written."""
    # Arrange
    case = _case(expected_output_files=["a.json"])

    # Act
    score, reasoning, _ = heuristic_score(case, _result(raw_output="x" * 2000))

    # Assert
    assert score == pytest.approx(3.0)
    assert "Deliverables: 1/1 required files written." in reasoning
    assert "Missing:" not in reasoning


def test_the_heuristic_never_exceeds_the_judges_five_point_scale() -> None:
    """A case that expects everything would otherwise total 5.5 and make a
    heuristic run incomparable with a judged one."""
    # Arrange
    case = _case(
        expected_agents=["docking"],
        expected_tools=["dock"],
        expected_output_contains=["affinity"],
    )
    result = _result(
        agent_flow=["docking"],
        tool_calls=[ToolCallRecord(tool_name="dock")],
        raw_output="affinity " + "x" * 2000,
    )

    # Act
    score, _, _ = heuristic_score(case, result)

    # Assert
    assert score == pytest.approx(5.0)


def test_the_heuristic_marks_its_breakdown_as_heuristic_not_judged() -> None:
    """A reader comparing runs has to be able to tell the two apart, and a
    heuristic run must not present per-dimension scores it never computed."""
    # Act
    _, reasoning, breakdown = heuristic_score(_case(), _result(raw_output="short"))

    # Assert
    assert breakdown.dimensions["method"] == "heuristic"
    assert breakdown.dimensions["notes"] == ("Workflow completed.; Output is very short or empty.")
    assert reasoning == "Workflow completed. Output is very short or empty."
    assert breakdown.correctness is None
    assert breakdown.tool_use is None
    assert breakdown.clarity is None
    assert breakdown.completeness is None


# --------------------------------------------------------------------------
# Prompt sections
# --------------------------------------------------------------------------


def test_the_criteria_section_is_empty_for_a_case_that_declares_nothing() -> None:
    """An empty section keeps the judge prompt free of dangling headings."""
    # Act / Assert
    assert _build_criteria_section(_case()) == ""


def test_the_criteria_section_carries_every_declared_expectation() -> None:
    """Each of these is a separate reason the judge might mark a run down;
    dropping one silently loosens the rubric."""
    # Arrange
    case = _case(
        evaluation_criteria="Must report kcal/mol.",
        expected_agents=["docking", "chemistry"],
        expected_tools=["dock"],
        expected_output_contains=["affinity"],
        expected_output_files=["task_result.json"],
    )

    # Act
    section = _build_criteria_section(case)

    # Assert
    assert "## Evaluation Criteria\nMust report kcal/mol." in section
    assert "Expected agents: docking, chemistry" in section
    assert "Expected tools: dock" in section
    assert "Response must contain:\n- affinity" in section
    assert "Required output files:\n- task_result.json" in section


def test_the_reference_section_appears_only_when_a_reference_exists() -> None:
    """A heading with nothing under it invites the judge to invent one."""
    # Act / Assert
    assert _build_reference_section(_case()) == ""
    assert _build_reference_section(_case(reference_output="-9.4")) == (
        "## Reference / Expected Output\n-9.4"
    )


def test_the_error_section_reports_both_the_message_and_the_mode() -> None:
    """The mode is how the judge tells a timeout from a crash."""
    # Act
    section = _build_error_section(
        _result(error_message="boom", failure_mode=FailureMode.EXCEPTION)
    )

    # Assert
    assert "- Error: boom" in section
    assert "- Failure mode: exception" in section


def test_a_run_without_an_error_gets_no_error_section() -> None:
    """Otherwise every successful run is shown to the judge under a heading
    that implies something went wrong."""
    # Act / Assert
    assert _build_error_section(_result()) == ""


def test_the_tools_summary_says_so_plainly_when_nothing_was_called() -> None:
    """'0 calls — ' would read as a formatting bug to the judge."""
    # Act / Assert
    assert _build_tools_summary(_result()) == "(no tools called)"


def test_the_tools_summary_counts_every_call_but_names_each_tool_once() -> None:
    """Twelve calls to one tool is a different story from twelve tools."""
    # Arrange
    result = _result(
        tool_calls=[
            ToolCallRecord(tool_name="dock"),
            ToolCallRecord(tool_name="fold"),
            ToolCallRecord(tool_name="dock"),
        ]
    )

    # Act / Assert
    assert _build_tools_summary(result) == "3 calls — dock, fold"
