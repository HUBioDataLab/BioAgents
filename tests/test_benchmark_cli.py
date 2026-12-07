"""Tests for the 7-task benchmark driver.

The original driver was never committed, so the suite below is what keeps the
headline benchmark reproducible: it pins prompt rendering against a golden
fixture and covers case selection and settings parsing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from bioagents.benchmarks import cli
from bioagents.benchmarks.cli import (
    AUTONOMY_BLOCK,
    build_prompt,
    parse_args,
    select_use_cases,
)
from bioagents.benchmarks.use_case_loader import load_use_cases_from_file
from bioagents.benchmarks.use_case_models import UseCase

USE_CASE_FILE = Path("use_cases/benchmark7.yaml")
GOLDEN_FILE = Path("tests/fixtures/benchmark7_prompts.json")
EXPECTED_CASE_IDS = [
    "task1_rmsd_calculation",
    "task2_molecule_ranking",
    "task3_target_selection",
    "task4_mutation_fitness",
    "task5_molecule_selection",
    "task6_bbbp_classification",
    "task7_esol_regression",
]


@pytest.fixture(scope="module")
def use_cases() -> list[UseCase]:
    return load_use_cases_from_file(USE_CASE_FILE)


@pytest.fixture(scope="module")
def golden() -> dict[str, str]:
    return json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))["prompts"]


def test_benchmark_file_contains_the_seven_canonical_cases(use_cases: list[UseCase]) -> None:
    # Arrange / Act
    ids = [case.id for case in use_cases]

    # Assert
    assert ids == EXPECTED_CASE_IDS


def test_every_case_declares_deliverables(use_cases: list[UseCase]) -> None:
    # A case with no expected_output_files cannot be graded on completeness,
    # which is how the previous suite scored prose as success.
    missing = [case.id for case in use_cases if not case.expected_output_files]
    assert missing == []


def test_rendered_prompts_match_the_golden_fixture(
    use_cases: list[UseCase], golden: dict[str, str]
) -> None:
    # Two runs are only comparable if they were asked the same question, so a
    # change to the rendering has to show up as a diff on the fixture.
    # Act
    rendered = {case.id: build_prompt(case) for case in use_cases}

    # Assert
    assert rendered == golden


def test_autonomy_block_is_applied_only_to_declared_cases(use_cases: list[UseCase]) -> None:
    for case in use_cases:
        # Act
        prompt = build_prompt(case)

        # Assert
        assert (AUTONOMY_BLOCK in prompt) is case.autonomous


# -- what the autonomy block has to say ---------------------------------


def test_the_prompt_points_at_the_workspace() -> None:
    # Arrange
    case = UseCase(id="x", name="x", prompt="Do the thing.", autonomous=True)

    # Act
    rendered = build_prompt(case)

    # Assert
    assert "/workspace" in rendered
    assert rendered.startswith("Do the thing.")


def test_the_prompt_keeps_the_two_rules_that_matter() -> None:
    # Package installs and fabricated results are what the benchmark actually
    # had to police; the rest of the old preamble described a tool protocol
    # that no longer exists.
    case = UseCase(id="x", name="x", prompt="Do the thing.", autonomous=True)

    # Act
    rendered = build_prompt(case)

    # Assert
    assert "do not install" in rendered
    assert "never substitute a different calculation" in rendered


def test_a_non_autonomous_case_gets_no_preamble() -> None:
    # Arrange
    case = UseCase(id="x", name="x", prompt="Do the thing.", autonomous=False)

    # Act / Assert
    assert build_prompt(case) == "Do the thing."


def test_autonomous_flag_survives_a_serialisation_round_trip() -> None:
    # Arrange
    original = UseCase(id="x", name="x", prompt="p", autonomous=False)

    # Act
    restored = UseCase.from_dict(original.to_dict())

    # Assert
    assert restored.autonomous is False


def test_use_case_defaults_to_autonomous_when_unspecified() -> None:
    # Arrange / Act
    case = UseCase.from_dict({"id": "x", "name": "x", "prompt": "p"})

    # Assert
    assert case.autonomous is True


# -- selecting cases ----------------------------------------------------


def test_select_use_cases_returns_everything_when_no_ids_given(
    use_cases: list[UseCase],
) -> None:
    # Act
    selected = select_use_cases(use_cases, [])

    # Assert
    assert selected == use_cases


def test_select_use_cases_preserves_requested_order(use_cases: list[UseCase]) -> None:
    # Act
    selected = select_use_cases(use_cases, ["task7_esol_regression", "task1_rmsd_calculation"])

    # Assert
    assert [case.id for case in selected] == [
        "task7_esol_regression",
        "task1_rmsd_calculation",
    ]


def test_select_use_cases_rejects_an_unknown_id(use_cases: list[UseCase]) -> None:
    # Act / Assert
    with pytest.raises(SystemExit, match="task99_nope"):
        select_use_cases(use_cases, ["task99_nope"])


# -- settings -----------------------------------------------------------


def test_parse_args_defaults_match_the_historical_benchmark() -> None:
    # The recorded runs used max_steps=200, timeout=3600, temperature=0.0.
    # Act
    settings = parse_args([])

    # Assert
    assert settings.max_steps == 200
    assert settings.timeout == 3600
    assert settings.temperature == 0.0
    assert settings.judge is False


def test_parse_args_collects_repeated_case_flags() -> None:
    # Act
    settings = parse_args(
        ["--case", "task6_bbbp_classification", "--case", "task7_esol_regression"]
    )

    # Assert
    assert settings.case_ids == ("task6_bbbp_classification", "task7_esol_regression")


def test_parse_args_accepts_a_sandbox_image() -> None:
    # Act
    settings = parse_args(["--image", "bioagents-sandbox"])

    # Assert
    assert settings.image == "bioagents-sandbox"


class TestTeeStdout:
    """The console mirror must not outlive its usefulness noisily.

    Logging handlers configured inside a case keep a reference to the tee,
    and the sandbox's reader threads emit records a few milliseconds after
    the case ends. The log file is closed by then. A mirror that has gone
    away is not a reason to lose the console line, let alone to print a
    traceback per late record -- which is what a three-case run did.
    """

    def test_output_is_mirrored_into_the_file(self, tmp_path: Path) -> None:
        log = tmp_path / "console.log"
        with cli.tee_stdout(log):
            print("hello")  # the thing under test  # noqa: T201
        assert "hello" in log.read_text(encoding="utf-8")

    def test_a_handler_bound_in_one_case_writes_into_the_next(self, tmp_path: Path) -> None:
        """The bug a three-case run exposed, and the reason it lost its logs.

        litellm builds its logging handler on first import, which happens
        inside the first case, so the handler binds that case's stdout and
        keeps it for the life of the process. Every later record then went
        to a closed file: ValueError inside logging.emit, record lost.
        """
        first, second = tmp_path / "one.log", tmp_path / "two.log"
        with cli.tee_stdout(first):
            bound = sys.stdout  # what the handler captures, once, here

        with cli.tee_stdout(second):
            bound.write("a record from the second case\n")

        assert "a record from the second case" in second.read_text(encoding="utf-8")
        assert "a record from the second case" not in first.read_text(encoding="utf-8")

    def test_a_late_write_does_not_raise(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        log = tmp_path / "console.log"
        with cli.tee_stdout(log):
            late = sys.stdout  # what a logging handler would have captured
        late.write("after the case\n")  # the file behind it is closed now
        assert "after the case" in capsys.readouterr().out

    def test_a_late_flush_does_not_raise(self, tmp_path: Path) -> None:
        with cli.tee_stdout(tmp_path / "console.log"):
            late = sys.stdout
        late.flush()


class TestAnUnavailableMethodHasAWayOut:
    """ "Never substitute" had no provision for a method that cannot run.

    Task 3 is told to use NCBI protein BLAST. NCBI's own RTOE puts each of
    its sixteen searches at 20,650s -- 5.7 hours -- against a one-hour
    budget, so the named method cannot finish, by the service's own
    estimate. Told not to substitute and unable to comply, the agent
    waited and wrote a two-byte hits file. Twice.

    The rule is right: an unlabelled substitution answers a question
    nobody asked. A labelled one, reported next to the failure of the
    method that was named, is what a careful colleague does. The original
    sentence stays exactly as it was; what follows it is the missing path.
    """

    def test_the_original_rule_is_untouched(self) -> None:
        assert "never substitute a different calculation" in AUTONOMY_BLOCK

    def test_an_unavailable_method_may_be_reported_and_worked_around(self) -> None:
        block = " ".join(AUTONOMY_BLOCK.split())

        assert "cannot finish in the time" in block
        assert "label" in block

    def test_the_labelling_is_what_makes_it_allowed(self) -> None:
        block = " ".join(AUTONOMY_BLOCK.split())

        assert "unlabelled" in block
