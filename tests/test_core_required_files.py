"""A run is told what it will be judged on."""

from __future__ import annotations

from bioagents.core.run import RunConfig, requirements_block, task_with_requirements


def test_a_run_with_no_required_files_asks_for_nothing_extra() -> None:
    assert task_with_requirements("compute the RMSD", ()) == "compute the RMSD"


def test_the_required_files_are_stated_in_the_task() -> None:
    text = task_with_requirements("train a classifier", ("*result*", "*.png"))

    assert "train a classifier" in text
    assert "*result*" in text
    assert "*.png" in text


def test_the_block_says_the_files_are_the_judgement() -> None:
    # The wording matters: an agent that reads this as a suggestion skips it,
    # which is exactly what happened when the benchmark kept its deliverable
    # list to itself and then marked the run incomplete.
    block = requirements_block(("*.png",))

    assert "judged" in block.lower()
    assert "/workspace" in block


def test_duplicates_and_blanks_are_dropped() -> None:
    block = requirements_block(("*.png", "*.png", "", "  ", "*.csv"))

    assert block.count("*.png") == 1
    assert "*.csv" in block


def test_the_config_carries_the_required_files() -> None:
    config = RunConfig(deliverables=("*.png",))

    assert config.deliverables == ("*.png",)


def test_the_default_config_requires_nothing() -> None:
    assert RunConfig().deliverables == ()


def test_the_benchmark_tells_the_run_what_it_grades_on(monkeypatch) -> None:  # type: ignore[no-untyped-def]  # test double
    """The use case's expected files must reach the runtime, not just the grader."""
    from bioagents.benchmarks import v2_runner
    from bioagents.benchmarks.use_case_models import UseCase

    seen: dict[str, object] = {}

    def fake_run_task(task, config, **kwargs):  # type: ignore[no-untyped-def]  # test double
        seen["deliverables"] = config.deliverables
        raise RuntimeError("stop here; the config is what this test is about")

    monkeypatch.setattr(v2_runner, "run_task", fake_run_task)
    case = UseCase.from_dict(
        {
            "id": "c1",
            "name": "c1",
            "prompt": "do the thing",
            "expected_output_files": ["*result*", "*.png"],
        }
    )

    v2_runner.run_use_case_v2(case)

    assert seen["deliverables"] == ("*result*", "*.png")
