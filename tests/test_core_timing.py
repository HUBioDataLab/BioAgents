"""Where a run's wall-clock went: model, sandbox, or neither."""

from __future__ import annotations

from bioagents.core.llm import Reply, Usage


def reply(**kwargs: object) -> Reply:
    return Reply(text="x", model="m", **kwargs)  # type: ignore[arg-type]  # test double


def test_usage_adds_up_the_time_spent_waiting_on_the_model() -> None:
    usage = Usage()

    usage.add(reply(prompt_tokens=10, completion_tokens=2, elapsed_sec=1.5))
    usage.add(reply(prompt_tokens=10, completion_tokens=2, elapsed_sec=2.5))

    assert usage.model_sec == 4.0
    assert usage.calls == 2


def test_sandbox_time_is_counted_separately() -> None:
    usage = Usage()

    usage.add_sandbox(3.0)
    usage.add_sandbox(1.0)

    assert usage.sandbox_sec == 4.0


def test_the_breakdown_names_what_is_left_over() -> None:
    usage = Usage()
    usage.add(reply(elapsed_sec=6.0))
    usage.add_sandbox(2.0)

    breakdown = usage.breakdown(wall_sec=10.0)

    assert breakdown["model_sec"] == 6.0
    assert breakdown["sandbox_sec"] == 2.0
    assert breakdown["other_sec"] == 2.0
    assert breakdown["model_share"] == 0.6


def test_parallel_work_can_exceed_the_wall_clock_without_going_negative() -> None:
    # Four nodes at once can spend forty seconds of model time in ten seconds
    # of wall-clock. The leftover is then zero, not minus thirty.
    usage = Usage()
    usage.add(reply(elapsed_sec=40.0))

    breakdown = usage.breakdown(wall_sec=10.0)

    assert breakdown["other_sec"] == 0.0


def test_a_run_with_no_wall_clock_does_not_divide_by_zero() -> None:
    assert Usage().breakdown(wall_sec=0.0)["model_share"] == 0.0


def test_the_summary_mentions_the_split() -> None:
    usage = Usage()
    usage.add(reply(prompt_tokens=100, completion_tokens=10, elapsed_sec=5.0))
    usage.add_sandbox(2.0)

    assert "5.0s model" in usage.summary()
    assert "2.0s sandbox" in usage.summary()


def test_counting_from_several_threads_loses_nothing() -> None:
    import concurrent.futures as futures

    usage = Usage()
    with futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: usage.add(reply(elapsed_sec=1.0)), range(200)))
        list(pool.map(lambda _: usage.add_sandbox(0.5), range(200)))

    assert usage.calls == 200
    assert usage.model_sec == 200.0
    assert usage.sandbox_sec == 100.0


def test_a_run_record_carries_the_time_split() -> None:
    """The breakdown has to survive into run.json, or the benchmark cannot use it."""
    from pathlib import Path

    from bioagents.core.blackboard import Blackboard
    from bioagents.core.plan import single_node_plan
    from bioagents.core.run import RunResult
    from bioagents.core.scheduler import RunReport

    usage = Usage()
    usage.add(reply(elapsed_sec=4.0))
    usage.add_sandbox(1.0)
    result = RunResult(
        task="t",
        answer="a",
        graph=single_node_plan("t"),
        report=RunReport(outcomes=(), elapsed_sec=10.0, blackboard=Blackboard()),
        usage=usage,
        workspace=Path.cwd(),
        elapsed_sec=10.0,
    )

    assert result.to_dict()["time"]["model_sec"] == 4.0
    assert result.to_dict()["time"]["other_sec"] == 5.0
