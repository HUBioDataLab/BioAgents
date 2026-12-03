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
    AUTONOMY_BLOCK_V2,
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


# -- choosing a runtime -------------------------------------------------


def test_v1_is_the_default_engine() -> None:
    # The committed runs/ were produced by v1; changing the default would
    # silently change what a bare `bioagents-bench` measures.
    assert parse_args([]).engine == "v1"


def test_the_v2_engine_can_be_selected() -> None:
    # Act
    settings = parse_args(["--engine", "v2", "--image", "bioagents-sandbox:v2"])

    # Assert
    assert settings.engine == "v2"
    assert settings.image == "bioagents-sandbox:v2"


def test_an_unknown_engine_is_refused() -> None:
    with pytest.raises(SystemExit):
        parse_args(["--engine", "v3"])


def test_the_v2_prompt_points_at_the_workspace(tmp_path: Path) -> None:
    # Arrange
    case = UseCase(id="x", name="x", prompt="Do the thing.", autonomous=True)

    # Act
    rendered = build_prompt(case, tmp_path, engine="v2")

    # Assert
    assert "/workspace" in rendered
    assert rendered.startswith("Do the thing.")


def test_the_v2_prompt_drops_the_v1_tool_protocol(tmp_path: Path) -> None:
    # Most of the v1 block described selecting tools and calling final_answer
    # through a tool list. v2 agents write code; that text would be a lie.
    case = UseCase(id="x", name="x", prompt="Do the thing.", autonomous=True)

    # Act
    rendered = build_prompt(case, tmp_path, engine="v2")

    # Assert
    assert AUTONOMY_BLOCK not in rendered
    assert AUTONOMY_BLOCK_V2 in rendered


def test_the_v2_prompt_keeps_the_two_rules_that_matter(tmp_path: Path) -> None:
    # Arrange
    case = UseCase(id="x", name="x", prompt="Do the thing.", autonomous=True)

    # Act
    rendered = build_prompt(case, tmp_path, engine="v2")

    # Assert — package installs and fabricated results are what the benchmark
    # actually had to police.
    assert "do not install" in rendered
    assert "never substitute a different calculation" in rendered


def test_a_non_autonomous_case_gets_no_v2_preamble(tmp_path: Path) -> None:
    # Arrange
    case = UseCase(id="x", name="x", prompt="Do the thing.", autonomous=False)

    # Act / Assert
    assert build_prompt(case, tmp_path, engine="v2") == "Do the thing."


def test_v1_rendering_is_untouched_by_the_v2_path(tmp_path: Path) -> None:
    # Arrange
    case = UseCase(id="x", name="x", prompt="Do the thing.", autonomous=True)

    # Act
    rendered = build_prompt(case, tmp_path)

    # Assert
    assert AUTONOMY_BLOCK in rendered
    assert AUTONOMY_BLOCK_V2 not in rendered
