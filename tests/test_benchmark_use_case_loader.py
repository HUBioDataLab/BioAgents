"""Tests for the use-case file loader.

The loader is deliberately forgiving about *entries* and unforgiving about
*files*: a sweep over seven cases should still run the six that parse, but a
typo in the path must not silently produce an empty benchmark that then
"passes". Both halves of that contract are asserted below.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

import pytest

from bioagents.benchmarks.use_case_loader import load_use_cases_from_file

if TYPE_CHECKING:
    from pathlib import Path


def test_a_yaml_file_with_a_top_level_use_cases_key_is_loaded(tmp_path: Path) -> None:
    """The documented layout of a benchmark file."""
    # Arrange
    path = tmp_path / "cases.yaml"
    path.write_text(
        "use_cases:\n"
        "  - id: a\n"
        "    name: Case A\n"
        "    prompt: do a\n"
        "  - id: b\n"
        "    name: Case B\n"
        "    prompt: do b\n",
        encoding="utf-8",
    )

    # Act
    cases = load_use_cases_from_file(path)

    # Assert
    assert [c.id for c in cases] == ["a", "b"]
    assert cases[0].prompt == "do a"


def test_a_yaml_file_holding_a_bare_list_is_loaded_too(tmp_path: Path) -> None:
    """The second documented layout; dropping it would break existing files."""
    # Arrange
    path = tmp_path / "cases.yml"
    path.write_text("- id: a\n  name: A\n  prompt: p\n", encoding="utf-8")

    # Act
    cases = load_use_cases_from_file(path)

    # Assert
    assert [c.id for c in cases] == ["a"]


def test_a_json_file_is_loaded_with_the_same_shapes(tmp_path: Path) -> None:
    """.json is an advertised input format, not only .yaml."""
    # Arrange
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps({"use_cases": [{"id": "a", "name": "A", "prompt": "p"}]}), encoding="utf-8"
    )

    # Act
    cases = load_use_cases_from_file(path)

    # Assert
    assert [c.id for c in cases] == ["a"]


def test_a_path_given_as_a_string_is_accepted(tmp_path: Path) -> None:
    """The CLI hands the loader whatever argparse produced, which is a str."""
    # Arrange
    path = tmp_path / "cases.yaml"
    path.write_text("- {id: a, name: A, prompt: p}\n", encoding="utf-8")

    # Act
    cases = load_use_cases_from_file(str(path))

    # Assert
    assert [c.id for c in cases] == ["a"]


def test_a_missing_file_raises_rather_than_returning_an_empty_benchmark(
    tmp_path: Path,
) -> None:
    """A typo'd path that returned [] would report a green benchmark that
    never ran a single case."""
    # Arrange
    missing = tmp_path / "nope.yaml"

    # Act / Assert
    with pytest.raises(FileNotFoundError, match="Use case file not found"):
        load_use_cases_from_file(missing)


def test_an_unsupported_extension_is_refused_by_name(tmp_path: Path) -> None:
    """Silently treating a .txt as YAML would load whatever happened to parse."""
    # Arrange
    path = tmp_path / "cases.txt"
    path.write_text("- {id: a, name: A, prompt: p}\n", encoding="utf-8")

    # Act / Assert
    with pytest.raises(ValueError, match=r"Unsupported file type: \.txt"):
        load_use_cases_from_file(path)


def test_a_file_whose_top_level_is_not_a_list_loads_nothing_and_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A mapping-of-mappings is a plausible authoring mistake; it must be
    reported rather than crashing mid-iteration."""
    # Arrange
    path = tmp_path / "cases.yaml"
    path.write_text("use_cases:\n  first:\n    name: A\n", encoding="utf-8")

    # Act
    with caplog.at_level(logging.WARNING):
        cases = load_use_cases_from_file(path)

    # Assert
    assert cases == []
    assert "did not contain a list" in caplog.text


def test_a_mapping_without_a_use_cases_key_yields_no_cases(tmp_path: Path) -> None:
    """A config file pointed at by mistake must not half-load."""
    # Arrange
    path = tmp_path / "cases.yaml"
    path.write_text("experiment:\n  name: baseline\n", encoding="utf-8")

    # Act / Assert
    assert load_use_cases_from_file(path) == []


def test_an_empty_yaml_file_yields_no_cases_rather_than_raising(tmp_path: Path) -> None:
    """yaml.safe_load returns None for an empty document."""
    # Arrange
    path = tmp_path / "cases.yaml"
    path.write_text("", encoding="utf-8")

    # Act / Assert
    assert load_use_cases_from_file(path) == []


def test_one_malformed_entry_is_skipped_and_the_rest_of_the_sweep_still_loads(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The stated contract: six of seven cases should still run. The scalar
    entry below makes ``UseCase.from_dict`` raise on ``.get``."""
    # Arrange
    path = tmp_path / "cases.yaml"
    path.write_text(
        "use_cases:\n"
        "  - id: good1\n"
        "    name: A\n"
        "    prompt: p\n"
        "  - just-a-string\n"
        "  - id: good2\n"
        "    name: B\n"
        "    prompt: q\n",
        encoding="utf-8",
    )

    # Act
    with caplog.at_level(logging.WARNING):
        cases = load_use_cases_from_file(path)

    # Assert
    assert [c.id for c in cases] == ["good1", "good2"]
    assert "Skipping invalid use case entry" in caplog.text


def test_the_loader_reports_how_many_cases_it_loaded(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The count in the log is how an operator notices a filter ate the sweep."""
    # Arrange
    path = tmp_path / "cases.yaml"
    path.write_text("- {id: a, name: A, prompt: p}\n- {id: b, name: B, prompt: q}\n", "utf-8")

    # Act
    with caplog.at_level(logging.INFO):
        load_use_cases_from_file(path)

    # Assert
    assert "Loaded 2 use cases" in caplog.text
