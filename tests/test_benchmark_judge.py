"""Tests for the LLM-as-a-judge.

The judge is what makes a v1 number and a v2 number mean the same thing, so
the rubric is pinned here: the prompts are compared against the text that
scored the runs in `runs/`, and the scoring arithmetic is checked separately
from the model call.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from bioagents.benchmarks.judge import (
    _JUDGE_HUMAN_PROMPT,
    _JUDGE_SYSTEM_PROMPT,
    _SCHEMA_INSTRUCTION,
    MAX_JUDGE_ATTEMPTS,
    JudgeError,
    heuristic_score,
    judge_run_result,
)
from bioagents.benchmarks.use_case_models import FailureMode, RunResult, UseCase
from bioagents.core.llm import Reply

if TYPE_CHECKING:
    from collections.abc import Sequence

    from bioagents.core.llm import Message


class StubChat:
    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)
        self.seen: list[list[Message]] = []
        self.models: list[str] = []

    def __call__(self, messages: Sequence[Message], *, model: str, timeout: float = 180.0) -> Reply:
        self.seen.append(list(messages))
        self.models.append(model)
        if not self.texts:
            raise AssertionError("the judge asked for more replies than the test supplied")
        return Reply(text=self.texts.pop(0), model=model, prompt_tokens=1, completion_tokens=1)


def _evaluation(**overrides: Any) -> str:
    body: dict[str, Any] = {
        "overall_score": 4.25,
        "overall_reasoning": "Solid, with one gap.",
        "correctness": {"score": 4.5, "reasoning": "Right numbers."},
        "tool_use": {"score": 4.0, "reasoning": "Sensible approach."},
        "clarity": {"score": 4.0, "reasoning": "Readable."},
        "completeness": {"score": 4.5, "reasoning": "Covered it."},
    }
    body.update(overrides)
    return json.dumps(body)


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


# -- the model call -----------------------------------------------------


def test_a_valid_evaluation_is_scored() -> None:
    # Arrange
    chat = StubChat(_evaluation())

    # Act
    score, reasoning, breakdown = judge_run_result(_case(), _result(), chat)

    # Assert
    assert score == 4.25
    assert reasoning == "Solid, with one gap."
    assert breakdown.correctness == 4.5
    assert breakdown.dimensions["clarity_reasoning"] == "Readable."


def test_a_fenced_evaluation_is_accepted() -> None:
    # Models fence their JSON however often you ask them not to.
    chat = StubChat(f"```json\n{_evaluation()}\n```")

    # Act
    score, _, _ = judge_run_result(_case(), _result(), chat)

    # Assert
    assert score == 4.25


def test_an_unusable_reply_is_retried_with_the_reason() -> None:
    # Arrange
    chat = StubChat("not json", _evaluation())

    # Act
    score, _, _ = judge_run_result(_case(), _result(), chat)

    # Assert
    assert score == 4.25
    assert "not valid" in chat.seen[1][-1].content


def test_a_judge_that_never_complies_raises_for_the_fallback() -> None:
    # Arrange: the caller falls back to the heuristic rather than recording a
    # score nobody computed.
    chat = StubChat(*["nope"] * MAX_JUDGE_ATTEMPTS)

    # Act / Assert
    with pytest.raises(JudgeError):
        judge_run_result(_case(), _result(), chat)


def test_scores_outside_the_scale_are_clamped() -> None:
    # A judge that returns 11/5 must not make a run look better than possible.
    chat = StubChat(_evaluation(overall_score=11.0, correctness={"score": -3.0, "reasoning": "x"}))

    # Act
    score, _, breakdown = judge_run_result(_case(), _result(), chat)

    # Assert
    assert score == 5.0
    assert breakdown.correctness == 0.0


def test_a_very_long_answer_is_truncated_before_it_is_judged() -> None:
    # Arrange: an unbounded answer would make the judge call the most
    # expensive call of the whole sweep.
    chat = StubChat(_evaluation())

    # Act
    judge_run_result(_case(), _result(raw_output="x" * 20_000), chat)

    # Assert
    prompt = chat.seen[0][-1].content
    assert "[truncated]" in prompt
    assert len(prompt) < 12_000


def test_the_judge_sees_every_fact_of_the_run_in_its_prompt() -> None:
    # Arrange
    chat = StubChat(_evaluation())

    # Act
    judge_run_result(_case(), _result(agent_flow=["planner", "docking"]), chat)

    # Assert
    message = chat.seen[0][-1]
    assert message.role == "user"
    assert message.content.startswith("## User Prompt\nDock aspirin.\n")
    assert (
        "- Workflow completed: Yes\n"
        "- Steps taken: 2\n"
        "- Execution time: 12.0s\n"
        "- Agent flow: planner → docking\n"
        "- Tools called: (no tools called)\n"
    ) in message.content
    assert "## Agent Response\nBest score -9.4.\n" in message.content
    assert message.content.endswith(_SCHEMA_INSTRUCTION)


def test_the_judge_is_told_when_a_run_produced_no_output() -> None:
    # Arrange
    chat = StubChat(_evaluation())

    # Act
    judge_run_result(
        _case(), _result(raw_output=None, final_messages=[], workflow_completed=False), chat
    )

    # Assert
    prompt = chat.seen[0][-1].content
    assert "- Workflow completed: No\n" in prompt
    assert "## Agent Response\n(No output captured)\n" in prompt


def test_the_judge_runs_on_the_cheaper_report_tier() -> None:
    # Arrange
    chat = StubChat(_evaluation())

    # Act
    judge_run_result(_case(), _result(), chat)

    # Assert
    assert chat.models == ["gpt-5.1-mini"]


def test_the_judge_is_told_the_run_did_not_complete() -> None:
    # Arrange
    chat = StubChat(_evaluation())

    # Act
    judge_run_result(
        _case(), _result(workflow_completed=False, failure_mode=FailureMode.INCOMPLETE), chat
    )

    # Assert
    assert "Workflow completed: No" in chat.seen[0][-1].content


# -- the rubric ---------------------------------------------------------


def test_the_four_dimensions_are_still_the_four_dimensions() -> None:
    # Changing the rubric would change the scores, and then a v1 number and a
    # v2 number would no longer mean the same thing.
    for dimension in ("Correctness", "Tool Use", "Clarity", "Completeness"):
        assert dimension in _JUDGE_SYSTEM_PROMPT


def test_the_scale_is_still_zero_to_five() -> None:
    assert "0.0 - 5.0" in _JUDGE_SYSTEM_PROMPT


def test_the_human_prompt_still_reports_execution_facts() -> None:
    for field in ("workflow_completed", "total_steps", "execution_time", "agent_flow"):
        assert "{" + field in _JUDGE_HUMAN_PROMPT


# -- the heuristic fallback ---------------------------------------------


def test_the_heuristic_rewards_a_completed_run() -> None:
    # Act
    complete, _, _ = heuristic_score(_case(), _result())
    incomplete, _, _ = heuristic_score(
        _case(), _result(workflow_completed=False, failure_mode=FailureMode.INCOMPLETE)
    )

    # Assert
    assert complete > incomplete


def test_the_heuristic_names_the_failure_mode() -> None:
    # Act
    _, notes, _ = heuristic_score(
        _case(), _result(workflow_completed=False, failure_mode=FailureMode.TIMEOUT)
    )

    # Assert
    assert "timeout" in notes


def test_the_heuristic_stays_on_the_same_scale_as_the_judge() -> None:
    # Act
    score, _, _ = heuristic_score(_case(), _result())

    # Assert — a fallback on a different scale would silently skew a sweep.
    assert 0.0 <= score <= 5.0
