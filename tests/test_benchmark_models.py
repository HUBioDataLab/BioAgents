"""Tests for the benchmark record types.

These dataclasses are the on-disk format of a benchmark run: ``to_dict`` output
is what ``summarise`` reads back and what a reviewer compares two runs with. A
dropped key or a miscounted aggregate is therefore a silent corruption of the
evidence, not a cosmetic bug, so every accessor below is asserted on its value
rather than merely exercised.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from bioagents.benchmarks.use_case_models import (
    AgentStep,
    ExperimentConfig,
    ExperimentRun,
    FailureMode,
    JudgeBreakdown,
    RunResult,
    TokenUsage,
    ToolCallRecord,
    UseCase,
)


def _result(**overrides: object) -> RunResult:
    """A minimally-filled RunResult; tests override only what they assert on."""
    base: dict[str, object] = {
        "use_case_id": "uc1",
        "use_case_name": "Case one",
        "prompt": "do the thing",
        "execution_time": 1.5,
        "total_steps": 3,
        "workflow_completed": True,
        "agent_flow": ["planner", "coder"],
        "tool_calls": [],
        "final_messages": ["done"],
    }
    base.update(overrides)
    return RunResult(**base)  # type: ignore[arg-type]  # test double


# --------------------------------------------------------------------------
# UseCase
# --------------------------------------------------------------------------


def test_a_use_case_round_trips_through_dict_without_losing_a_field() -> None:
    """to_dict/from_dict is how a case survives being written to a run file."""
    # Arrange
    original = UseCase(
        id="uc1",
        name="Dock a ligand",
        prompt="dock it",
        description="desc",
        expected_agents=["coder"],
        expected_tools=["dock"],
        expected_output_contains=["affinity"],
        expected_output_files=["task_result.json"],
        reference_output="ref",
        evaluation_criteria="crit",
        autonomous=False,
        tags=["docking"],
        category="chem",
    )

    # Act
    restored = UseCase.from_dict(original.to_dict())

    # Assert
    assert restored == original


def test_a_use_case_without_an_id_is_given_a_generated_one() -> None:
    """Cases authored by hand omit ids; two of them must not collide."""
    # Act
    first = UseCase.from_dict({"name": "a", "prompt": "p"})
    second = UseCase.from_dict({"name": "a", "prompt": "p"})

    # Assert
    assert first.id
    assert second.id
    assert first.id != second.id


def test_a_use_case_defaults_to_autonomous_but_honours_an_explicit_false() -> None:
    """The flag decides whether the autonomy preamble is appended, so a
    missing key and an explicit ``false`` must not mean the same thing."""
    # Act / Assert
    assert UseCase.from_dict({"name": "a", "prompt": "p"}).autonomous is True
    assert UseCase.from_dict({"name": "a", "prompt": "p", "autonomous": False}).autonomous is False


def test_a_use_case_copies_its_lists_instead_of_aliasing_the_source_dict() -> None:
    """Loading two cases from one shared template must not couple them."""
    # Arrange
    tags: list[str] = ["shared"]

    # Act
    case = UseCase.from_dict({"name": "a", "prompt": "p", "tags": tags})
    tags.append("mutated-after-load")

    # Assert
    assert case.tags == ["shared"]


def test_a_use_case_with_no_optional_fields_reports_them_as_empty_not_absent() -> None:
    """summarise indexes to_dict() by key; an absent key is a KeyError there."""
    # Act
    data = UseCase.from_dict({"name": "a", "prompt": "p"}).to_dict()

    # Assert
    assert data["expected_output_files"] == []
    assert data["reference_output"] is None
    assert data["category"] is None


# --------------------------------------------------------------------------
# ExperimentConfig
# --------------------------------------------------------------------------


def test_an_experiment_config_round_trips_through_dict() -> None:
    """A run file records the config it was produced with; a re-run reads it back."""
    # Arrange
    original = ExperimentConfig(
        name="baseline",
        id="cfg1",
        description="d",
        max_steps=12,
        timeout=90,
        system_prompt_overrides={"planner": "be brief"},
        model_override={"model": "gpt-5.1"},
        temperature=0.7,
        extra={"note": "n"},
    )

    # Act
    restored = ExperimentConfig.from_dict(original.to_dict())

    # Assert
    assert restored == original


def test_an_experiment_config_falls_back_to_the_documented_defaults() -> None:
    """These numbers bound every run; a wrong default silently changes results."""
    # Act
    config = ExperimentConfig.from_dict({})

    # Assert
    assert config.name == "default"
    assert config.max_steps == 50
    assert config.timeout == 180
    assert config.temperature == 0.0
    assert config.system_prompt_overrides == {}


def test_an_experiment_config_coerces_numbers_written_as_strings_in_yaml() -> None:
    """YAML quotes numbers by accident; max_steps must still be usable in range()."""
    # Act
    config = ExperimentConfig.from_dict({"max_steps": "7", "timeout": "30", "temperature": "0.25"})

    # Assert
    assert config.max_steps == 7
    assert config.timeout == 30
    assert config.temperature == pytest.approx(0.25)


def test_two_experiment_configs_without_ids_get_distinct_ids() -> None:
    """Config ids name directories; a collision overwrites a previous run."""
    # Act / Assert
    assert ExperimentConfig(name="a").id != ExperimentConfig(name="b").id


# --------------------------------------------------------------------------
# AgentStep / ToolCallRecord / TokenUsage / JudgeBreakdown
# --------------------------------------------------------------------------


def test_an_agent_step_omits_internal_detail_when_the_agent_had_none() -> None:
    """Most steps have no inner loop; emitting empty internal keys for all of
    them inflates every run file."""
    # Act
    data = AgentStep(step=1, agent="planner", elapsed_ms=10.0).to_dict()

    # Assert
    assert data["step"] == 1
    assert data["agent"] == "planner"
    assert data["routing_decision"] is None
    assert "internal_steps" not in data
    assert "internal_step_count" not in data
    assert "routing_reasoning" not in data


def test_an_agent_step_counts_only_actions_as_internal_steps() -> None:
    """A sub-agent emits observations and errors alongside actions. Counting
    those as steps overstates how much work the agent did."""
    # Arrange
    step = AgentStep(
        step=2,
        agent="coder",
        elapsed_ms=5.0,
        internal_steps=[
            {"type": "action"},
            {"type": "observation"},
            {"type": "action"},
            {"type": "error"},
            {"no_type_key": "defaults to action"},
        ],
    )

    # Act
    data = step.to_dict()

    # Assert
    assert data["internal_step_count"] == 3
    assert len(data["internal_steps"]) == 5


def test_an_agent_step_reports_its_internal_summary_even_with_no_steps() -> None:
    """A parallel sub-agent reports rounds instead of a step list; dropping the
    summary would leave that run looking like it did nothing."""
    # Act
    data = AgentStep(
        step=3, agent="coder", elapsed_ms=1.0, internal_summary={"parallel_rounds": 4}
    ).to_dict()

    # Assert
    assert data["internal_summary"] == {"parallel_rounds": 4}
    assert data["internal_step_count"] == 0


def test_an_agent_step_keeps_routing_reasoning_when_the_router_gave_one() -> None:
    """Why the graph moved is the only record of a mis-route."""
    # Act
    data = AgentStep(
        step=1,
        agent="planner",
        elapsed_ms=1.0,
        routing_decision="coder",
        routing_reasoning="needs code",
    ).to_dict()

    # Assert
    assert data["routing_decision"] == "coder"
    assert data["routing_reasoning"] == "needs code"


def test_a_tool_call_record_serialises_every_field() -> None:
    """The tool-call list is how a run is audited for what it actually ran."""
    # Act
    data = ToolCallRecord(
        tool_name="dock", args={"ligand": "x"}, result_preview="-7.1", tool_call_id="c1"
    ).to_dict()

    # Assert
    assert data == {
        "tool_name": "dock",
        "args": {"ligand": "x"},
        "result_preview": "-7.1",
        "tool_call_id": "c1",
    }


def test_token_usage_distinguishes_an_unknown_cost_from_a_free_run() -> None:
    """None means 'no published price for this model'; 0.0 means 'free'. A
    summary that conflates them reports a paid run as costing nothing."""
    # Act
    unknown = TokenUsage(input_tokens=10).to_dict()
    free = TokenUsage(input_tokens=10, cost_usd=0.0).to_dict()

    # Assert
    assert unknown["cost_usd"] is None
    assert free["cost_usd"] == 0.0
    assert unknown["cached_tokens"] is None
    assert unknown["calls"] is None


def test_a_judge_breakdown_serialises_each_dimension_and_the_raw_dict() -> None:
    """Per-dimension scores are what a disputed judge verdict is checked against."""
    # Act
    data = JudgeBreakdown(
        correctness=4.0,
        tool_use=3.0,
        clarity=5.0,
        completeness=2.0,
        dimensions={"correctness": {"reason": "mostly right"}},
    ).to_dict()

    # Assert
    assert data["correctness"] == 4.0
    assert data["tool_use"] == 3.0
    assert data["clarity"] == 5.0
    assert data["completeness"] == 2.0
    assert data["dimensions"]["correctness"]["reason"] == "mostly right"


# --------------------------------------------------------------------------
# RunResult
# --------------------------------------------------------------------------


def test_a_run_result_sums_internal_steps_per_agent_across_graph_steps() -> None:
    """total_steps counts graph steps; one coder step can hide fifty. The
    per-agent count is the only place that work shows up."""
    # Arrange
    result = _result(
        agent_steps=[
            AgentStep(1, "coder", 1.0, internal_steps=[{"type": "action"}, {"type": "action"}]),
            AgentStep(2, "coder", 1.0, internal_steps=[{"type": "action"}]),
            AgentStep(3, "critic", 1.0, internal_steps=[{"type": "action"}]),
        ]
    )

    # Act
    counts = result.subagent_internal_step_counts()

    # Assert
    assert counts == {"coder": 3, "critic": 1}


def test_a_run_result_falls_back_to_parallel_rounds_when_no_steps_were_recorded() -> None:
    """The parallel coder reports rounds, not steps. Without the fallback the
    run looks like the agent never acted."""
    # Arrange
    result = _result(
        agent_steps=[AgentStep(1, "coder", 1.0, internal_summary={"parallel_rounds": 4})]
    )

    # Act / Assert
    assert result.subagent_internal_step_counts() == {"coder": 4}


def test_a_run_result_prefers_recorded_steps_over_the_parallel_rounds_fallback() -> None:
    """The fallback is for an empty step list only; otherwise it would double count."""
    # Arrange
    result = _result(
        agent_steps=[
            AgentStep(
                1,
                "coder",
                1.0,
                internal_steps=[{"type": "action"}],
                internal_summary={"parallel_rounds": 9},
            )
        ]
    )

    # Act / Assert
    assert result.subagent_internal_step_counts() == {"coder": 1}


@pytest.mark.parametrize("rounds", [0, -1, "3", None, 2.5])
def test_a_run_result_ignores_a_round_count_that_is_not_a_positive_int(rounds: object) -> None:
    """A malformed summary must leave the agent out rather than record a
    nonsense step count."""
    # Arrange
    result = _result(
        agent_steps=[AgentStep(1, "coder", 1.0, internal_summary={"parallel_rounds": rounds})]
    )

    # Act / Assert
    assert result.subagent_internal_step_counts() == {}


def test_a_run_result_ignores_an_internal_summary_that_is_not_a_mapping() -> None:
    """Older run files carried a string there; reading one must not raise."""
    # Arrange
    result = _result(agent_steps=[AgentStep(1, "coder", 1.0, internal_summary="legacy")])  # type: ignore[arg-type]

    # Act / Assert
    assert result.subagent_internal_step_counts() == {}


def test_a_run_result_dict_carries_the_failure_mode_as_its_string_value() -> None:
    """The run file is JSON; an Enum member is not serialisable."""
    # Act
    data = _result(failure_mode=FailureMode.TIMEOUT).to_dict()

    # Assert
    assert data["failure_mode"] == "timeout"


def test_a_run_result_dict_nests_its_token_usage_and_judge_breakdown() -> None:
    """These are the two optional sub-records a reader indexes into."""
    # Act
    data = _result(
        token_usage=TokenUsage(total_tokens=99, cost_usd=1.25),
        judge_breakdown=JudgeBreakdown(correctness=3.0),
        judge_score=3.5,
        judge_reasoning="ok",
    ).to_dict()

    # Assert
    assert data["token_usage"]["total_tokens"] == 99
    assert data["token_usage"]["cost_usd"] == 1.25
    assert data["judge_breakdown"]["correctness"] == 3.0
    assert data["judge_score"] == 3.5
    assert data["judge_reasoning"] == "ok"


def test_a_run_result_dict_uses_none_not_an_empty_dict_for_an_unjudged_run() -> None:
    """A run with no judge must be visibly unjudged, not judged with blanks."""
    # Act
    data = _result().to_dict()

    # Assert
    assert data["token_usage"] is None
    assert data["judge_breakdown"] is None


def test_a_run_result_dict_records_missing_deliverables_and_the_time_split() -> None:
    """Issue #87: a FINISHed run that wrote no files is incomplete, and the
    evidence for that lives in these two keys."""
    # Act
    data = _result(
        failure_mode=FailureMode.INCOMPLETE,
        missing_deliverables=["task_result.json"],
        time_breakdown={"model": 10.0, "sandbox": 5.0},
        dependency_audit={"install_attempts": 2},
    ).to_dict()

    # Assert
    assert data["missing_deliverables"] == ["task_result.json"]
    assert data["time_breakdown"] == {"model": 10.0, "sandbox": 5.0}
    assert data["dependency_audit"] == {"install_attempts": 2}


def test_a_run_result_dict_serialises_its_nested_steps_and_tool_calls() -> None:
    """These are lists of dataclasses; leaving them unconverted makes the run
    file unserialisable."""
    # Act
    data = _result(
        agent_steps=[AgentStep(1, "planner", 2.0)],
        tool_calls=[ToolCallRecord(tool_name="dock")],
    ).to_dict()

    # Assert
    assert data["agent_steps"] == [
        {
            "step": 1,
            "agent": "planner",
            "elapsed_ms": 2.0,
            "messages": [],
            "routing_decision": None,
        }
    ]
    assert data["tool_calls"][0]["tool_name"] == "dock"


# --------------------------------------------------------------------------
# ExperimentRun aggregates
# --------------------------------------------------------------------------


def _run(results: list[RunResult]) -> ExperimentRun:
    return ExperimentRun(
        run_id="r1",
        experiment_config=ExperimentConfig(name="baseline", id="cfg1"),
        use_cases=[UseCase(id="uc1", name="n", prompt="p")],
        results=results,
        started_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def test_a_run_averages_only_the_cases_the_judge_actually_scored() -> None:
    """Treating an unjudged case as zero would drag the mean down and make a
    judge outage look like a regression."""
    # Arrange
    run = _run([_result(judge_score=4.0), _result(judge_score=2.0), _result(judge_score=None)])

    # Act / Assert
    assert run.mean_score() == pytest.approx(3.0)


def test_a_run_with_no_judged_case_reports_no_mean_rather_than_zero() -> None:
    """Zero is a score; 'not judged' is not."""
    # Act / Assert
    assert _run([_result(judge_score=None)]).mean_score() is None
    assert _run([]).mean_score() is None


def test_a_success_rate_counts_completed_workflows_over_all_cases() -> None:
    """The headline number of a benchmark."""
    # Arrange
    run = _run(
        [
            _result(workflow_completed=True),
            _result(workflow_completed=False),
            _result(workflow_completed=True),
            _result(workflow_completed=False),
        ]
    )

    # Act / Assert
    assert run.success_rate() == pytest.approx(0.5)


def test_an_empty_run_has_a_zero_success_rate_and_does_not_divide_by_zero() -> None:
    """A sweep filtered down to nothing must report 0, not crash the summary."""
    # Act / Assert
    assert _run([]).success_rate() == 0.0


def test_a_run_sums_execution_time_across_its_cases() -> None:
    # Arrange
    run = _run([_result(execution_time=1.5), _result(execution_time=2.25)])

    # Act / Assert
    assert run.total_execution_time() == pytest.approx(3.75)


def test_a_run_sums_only_the_cases_that_reported_a_token_total() -> None:
    """A provider that returns no usage must not be counted as zero tokens."""
    # Arrange
    run = _run(
        [
            _result(token_usage=TokenUsage(total_tokens=100)),
            _result(token_usage=TokenUsage(total_tokens=None)),
            _result(token_usage=None),
            _result(token_usage=TokenUsage(total_tokens=50)),
        ]
    )

    # Act / Assert
    assert run.total_tokens() == 150


def test_a_run_with_no_token_data_at_all_reports_none_not_zero() -> None:
    """Zero tokens would claim the run happened without talking to a model."""
    # Act / Assert
    assert _run([_result(token_usage=None)]).total_tokens() is None


def test_a_run_tallies_how_many_cases_hit_each_failure_mode() -> None:
    """The breakdown that says whether a bad run was timeouts or exceptions."""
    # Arrange
    run = _run(
        [
            _result(failure_mode=FailureMode.COMPLETED),
            _result(failure_mode=FailureMode.TIMEOUT),
            _result(failure_mode=FailureMode.TIMEOUT),
            _result(failure_mode=FailureMode.MAX_STEPS),
        ]
    )

    # Act / Assert
    assert run.failure_mode_counts() == {"completed": 1, "timeout": 2, "max_steps": 1}


def test_a_run_sums_install_attempts_and_outcomes_over_its_cases() -> None:
    """Dependency churn is per-case in the records and only visible summed."""
    # Arrange
    run = _run(
        [
            _result(
                dependency_audit={
                    "install_attempts": 2,
                    "outcomes": {"ok": 1, "failed": 1},
                    "by_component": {"coder": 2},
                }
            ),
            _result(
                dependency_audit={
                    "install_attempts": 3,
                    "outcomes": {"ok": 3},
                    "by_component": {"coder": 1, "critic": 2},
                }
            ),
        ]
    )

    # Act
    totals = run.dependency_audit_totals()

    # Assert
    assert totals["install_attempts"] == 5
    assert totals["outcomes"] == {"ok": 4, "failed": 1}
    assert totals["by_component"] == {"coder": 3, "critic": 2}


@pytest.mark.parametrize(
    "audit",
    [
        {},
        {"install_attempts": None, "outcomes": None, "by_component": None},
        {"install_attempts": 0},
    ],
)
def test_a_run_tolerates_cases_with_no_dependency_audit(audit: dict[str, object]) -> None:
    """Most cases install nothing, and older run files have no audit key."""
    # Act
    totals = _run([_result(dependency_audit=audit)]).dependency_audit_totals()

    # Assert
    assert totals == {"install_attempts": 0, "outcomes": {}, "by_component": {}}


def test_a_run_dict_carries_the_aggregates_a_reader_compares_runs_on() -> None:
    """to_dict is the whole run file; summarise reads these keys by name."""
    # Arrange
    run = _run([_result(judge_score=4.0, token_usage=TokenUsage(total_tokens=20))])
    run.finished_at = datetime(2026, 1, 1, 0, 5, tzinfo=UTC)

    # Act
    data = run.to_dict()

    # Assert
    assert data["run_id"] == "r1"
    assert data["experiment_config"]["name"] == "baseline"
    assert data["use_cases"][0]["id"] == "uc1"
    assert data["started_at"] == "2026-01-01T00:00:00+00:00"
    assert data["finished_at"] == "2026-01-01T00:05:00+00:00"
    assert data["aggregates"]["mean_score"] == pytest.approx(4.0)
    assert data["aggregates"]["success_rate"] == pytest.approx(1.0)
    assert data["aggregates"]["total_tokens"] == 20
    assert data["aggregates"]["total_use_cases"] == 1
    assert data["aggregates"]["failure_mode_counts"] == {"completed": 1}
    assert data["aggregates"]["dependency_audit"]["install_attempts"] == 0


def test_a_run_dict_leaves_finished_at_null_while_the_run_is_still_going() -> None:
    """An interrupted run is written out too; it must be recognisable as one."""
    # Act
    data = _run([]).to_dict()

    # Assert
    assert data["finished_at"] is None
