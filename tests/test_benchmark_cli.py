"""Tests for the 7-task benchmark driver.

The original driver was never committed, so the suite below is what keeps the
headline benchmark reproducible: it pins prompt rendering against a golden
fixture and covers case selection and settings parsing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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
    # Arrange
    output_dir = Path("OUTDIR")

    # Act
    rendered = {case.id: build_prompt(case, output_dir) for case in use_cases}

    # Assert
    assert rendered == golden


def test_autonomy_block_is_applied_only_to_declared_cases(use_cases: list[UseCase]) -> None:
    # Arrange
    output_dir = Path("OUTDIR")

    for case in use_cases:
        # Act
        prompt = build_prompt(case, output_dir)

        # Assert
        assert (AUTONOMY_BLOCK in prompt) is case.autonomous


def test_every_prompt_names_its_output_directory(use_cases: list[UseCase]) -> None:
    # Arrange
    output_dir = Path("some/experiment/dir")

    for case in use_cases:
        # Act
        prompt = build_prompt(case, output_dir)

        # Assert
        assert "[EXPERIMENT OUTPUT DIRECTORY]" in prompt
        assert "some/experiment/dir" in prompt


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
