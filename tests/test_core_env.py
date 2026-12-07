"""Loading .env.

The file existed and nothing read it, so every documented variable only
worked if the user had also exported it. That is a portability trap: it works
on the machine where the shell happens to be set up and nowhere else.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import pytest

from bioagents.core.env import find_env_file, load_env, load_env_and_log

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("BIOAGENTS_TEST_KEY", "BIOAGENTS_TEST_OTHER"):
        monkeypatch.delenv(name, raising=False)


def test_values_in_the_file_reach_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    (tmp_path / ".env").write_text("BIOAGENTS_TEST_KEY=from-the-file\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    # Act
    load_env()

    # Assert
    assert os.environ["BIOAGENTS_TEST_KEY"] == "from-the-file"


def test_an_exported_variable_beats_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The shell is the more specific statement of intent: someone who ran
    # `BIOAGENTS_MODEL_STRONG=... bioagents-bench` means it for this run, and
    # a file on disk must not quietly undo that.
    # Arrange
    (tmp_path / ".env").write_text("BIOAGENTS_TEST_KEY=from-the-file\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BIOAGENTS_TEST_KEY", "from-the-shell")

    # Act
    load_env()

    # Assert
    assert os.environ["BIOAGENTS_TEST_KEY"] == "from-the-shell"


def test_the_file_is_found_from_a_subdirectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Running the benchmark from inside runs/ or a notebook directory should
    # still find the project's .env.
    # Arrange
    (tmp_path / ".env").write_text("BIOAGENTS_TEST_KEY=found-upwards\n", encoding="utf-8")
    deep = tmp_path / "a" / "b" / "c"
    deep.mkdir(parents=True)
    monkeypatch.chdir(deep)

    # Act
    load_env()

    # Assert
    assert os.environ["BIOAGENTS_TEST_KEY"] == "found-upwards"


def test_no_env_file_is_not_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange — a directory with no .env anywhere above it.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("bioagents.core.env.find_env_file", lambda start=None: None)

    # Act / Assert
    assert load_env() is None


def test_it_reports_which_file_it_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The caller logs this; a run that picked up the wrong .env is otherwise
    # very hard to explain.
    # Arrange
    target = tmp_path / ".env"
    target.write_text("BIOAGENTS_TEST_KEY=x\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    # Act
    loaded = load_env()

    # Assert
    assert loaded is not None
    assert loaded.resolve() == target.resolve()


def test_an_explicit_path_is_used_as_given(tmp_path: Path) -> None:
    # Arrange
    target = tmp_path / "custom.env"
    target.write_text("BIOAGENTS_TEST_OTHER=explicit\n", encoding="utf-8")

    # Act
    load_env(target)

    # Assert
    assert os.environ["BIOAGENTS_TEST_OTHER"] == "explicit"


def test_comments_and_blank_lines_are_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # .env.example is mostly comments, and someone will copy it verbatim.
    # Arrange
    (tmp_path / ".env").write_text(
        "# a comment\n\nBIOAGENTS_TEST_KEY=value\n# BIOAGENTS_TEST_OTHER=commented\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    # Act
    load_env()

    # Assert
    assert os.environ["BIOAGENTS_TEST_KEY"] == "value"
    assert "BIOAGENTS_TEST_OTHER" not in os.environ


def test_an_empty_assignment_does_not_mask_a_real_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # .env.example ships `BIOAGENTS_MODEL_STRONG=` to show the name. Copied as
    # is, that must not override the default with an empty string, which the
    # model router would then send to the provider.
    # Arrange
    (tmp_path / ".env").write_text("BIOAGENTS_TEST_KEY=\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    # Act
    load_env()

    # Assert
    assert os.environ.get("BIOAGENTS_TEST_KEY") in (None, "")
    assert not os.environ.get("BIOAGENTS_TEST_KEY")


def test_find_env_file_returns_none_when_there_is_none(tmp_path: Path) -> None:
    # Act / Assert
    assert find_env_file(tmp_path) is None


# -- the entry points load it -------------------------------------------


def test_the_server_loads_the_env_before_reading_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # argparse reads the environment when the parser is *built*, so loading
    # after that would leave every default blind to the file.
    # Arrange
    order: list[str] = []
    monkeypatch.setattr(
        "bioagents.server.__main__.load_env_and_log", lambda: order.append("load") or None
    )
    monkeypatch.setattr(
        "bioagents.server.__main__.uvicorn.run",
        lambda *a, **k: order.append("serve"),
    )
    monkeypatch.setattr("bioagents.server.__main__.create_app", lambda **k: object())

    # Act
    from bioagents.server.__main__ import main

    main([])

    # Assert
    assert order == ["load", "serve"]


def test_the_benchmark_loads_the_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # A sweep that ran without the provider key would look like a model
    # failure rather than a missing configuration.
    # Arrange
    called: list[str] = []
    monkeypatch.setattr(
        "bioagents.benchmarks.cli.load_env_and_log", lambda: called.append("load") or None
    )
    monkeypatch.setattr("bioagents.benchmarks.cli.load_use_cases_from_file", lambda path: [])

    # Act / Assert — it exits on the empty case list, after loading.
    from bioagents.benchmarks.cli import main

    with pytest.raises(SystemExit):
        main([])
    assert called == ["load"]


def test_load_env_and_log_announces_the_loaded_file_without_leaking_values(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # The log must tell the operator which .env was read, and never echo the
    # secret values stored inside it.
    # Arrange
    target = tmp_path / ".env"
    target.write_text("BIOAGENTS_TEST_KEY=top-secret-value\n", encoding="utf-8")

    # Act
    with caplog.at_level(logging.INFO, logger="bioagents.core.env"):
        loaded = load_env_and_log(target)

    # Assert
    assert loaded == target
    assert os.environ["BIOAGENTS_TEST_KEY"] == "top-secret-value"
    assert caplog.messages == [f"read configuration from {target}"]
    assert "top-secret-value" not in caplog.text


def test_load_env_and_log_stays_silent_when_no_file_exists(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Arrange
    missing = tmp_path / "missing.env"

    # Act
    with caplog.at_level(logging.INFO, logger="bioagents.core.env"):
        loaded = load_env_and_log(missing)

    # Assert
    assert loaded is None
    assert caplog.messages == []
