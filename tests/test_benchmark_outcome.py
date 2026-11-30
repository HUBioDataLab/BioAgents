"""Outcome classification for benchmark runs (issues #87, #94)."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from bioagents.benchmarks.runner import (
    _derive_failure_mode,
    _outcome_signals_incomplete,
    _select_raw_output,
)
from bioagents.benchmarks.use_case_models import FailureMode


def _turn(*msgs):
    return [HumanMessage(content="Run the analysis"), *msgs]


def test_raw_output_skips_supervisor_timeout_system_message():
    messages = _turn(
        AIMessage(content="Here are the docking results.", name="Docking"),
        SystemMessage(content="[TIMEOUT] Supervisor routing call exceeded time limit."),
    )

    assert _select_raw_output(messages) == "Here are the docking results."


def test_supervisor_timeout_after_answer_is_incomplete():
    messages = _turn(
        AIMessage(content="Partial findings so far.", name="Research"),
        SystemMessage(content="[TIMEOUT] Supervisor routing call exceeded time limit."),
    )

    raw = _select_raw_output(messages)

    assert _outcome_signals_incomplete(messages, raw) is not None


def test_failure_marker_wins_over_earlier_completion_marker():
    messages = _turn(
        AIMessage(content="Downloaded files.\n[CODER_STATUS: completed]", name="Coder"),
        AIMessage(content="Stopped.\n[CODER_STATUS: max_steps_reached]", name="Coder"),
    )

    assert _outcome_signals_incomplete(messages, _select_raw_output(messages)) is not None


def test_partial_research_timeout_is_incomplete():
    raw = "[PARTIAL RESULT — MERGE TIMEOUT] Collected 2 of 3 sub-agent outputs."
    messages = _turn(AIMessage(content=raw, name="Research"))

    assert _outcome_signals_incomplete(messages, raw) is not None


def test_ordinary_scientific_prose_is_not_flagged():
    raw = "The phase III trial did not complete enrollment; the drug was withdrawn in 2019."
    messages = _turn(AIMessage(content=raw, name="Research"))

    assert _outcome_signals_incomplete(messages, raw) is None


def test_honest_non_completion_statement_is_flagged():
    raw = "The docking computation was never executed because Vina is unavailable."
    messages = _turn(AIMessage(content=raw, name="Report"))

    assert _outcome_signals_incomplete(messages, raw) is not None


def test_clean_completion_is_not_flagged():
    messages = _turn(
        AIMessage(content="RMSD = 1.2 A\n[CODER_STATUS: completed]", name="Coder"),
        ToolMessage(content="ok", tool_call_id="1"),
        AIMessage(content="Final report: RMSD 1.2 A.", name="Report"),
    )

    assert _outcome_signals_incomplete(messages, _select_raw_output(messages)) is None


def test_signalled_incomplete_maps_to_incomplete_not_exception():
    mode = _derive_failure_mode(
        workflow_completed=False,
        error_message="Final report indicates partial completion.",
        total_steps=3,
        max_steps=50,
        timed_out=False,
        interrupted=True,
    )

    assert mode == FailureMode.INCOMPLETE
