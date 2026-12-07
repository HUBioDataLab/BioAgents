"""Tests for the sandbox's environment switcher.

This module is the only way an agent reaches the Boltz or PyTDC interpreter,
and it runs inside the image where a mistake is invisible until a prediction
has already been paid for. The properties worth pinning are the ones that fail
silently: that a typo'd environment name is refused instead of falling back to
the one that happens to exist, that the child really does get the other
interpreter rather than the caller's, and that a failing child is an error
rather than an empty-but-successful-looking result.

Nothing here spawns a process; subprocess is faked at the module boundary.
"""

from __future__ import annotations

import os
import subprocess
from typing import TYPE_CHECKING, Any

import pytest

from bioagents.sandbox import python_environments as pe

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def venv_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A venv root holding all three interpreters, pointed at by the env var."""
    for name in pe.ENVIRONMENTS:
        python = tmp_path / name / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("BIOAGENTS_VENV_ROOT", str(tmp_path))
    return tmp_path


# --------------------------------------------------------------------------
# Locating an interpreter
# --------------------------------------------------------------------------


def test_each_declared_environment_resolves_to_its_own_interpreter(venv_root: Path) -> None:
    """Three environments exist precisely because their pins conflict; they
    must not collapse onto one another."""
    # Act
    resolved = {name: pe.environment_python(name) for name in pe.ENVIRONMENTS}

    # Assert
    assert resolved["coder"] == venv_root / "coder" / "bin" / "python"
    assert resolved["boltz"] == venv_root / "boltz" / "bin" / "python"
    assert resolved["pytdc"] == venv_root / "pytdc" / "bin" / "python"
    assert len(set(resolved.values())) == 3


def test_an_unknown_environment_is_refused_and_the_choices_are_named(
    venv_root: Path,
) -> None:
    """Falling back to a working environment would run a Boltz job against
    the coder's torch and fail somewhere far from here."""
    # Act / Assert
    with pytest.raises(ValueError, match="Unknown Python environment 'bolz'") as error:
        pe.environment_python("bolz")

    assert "coder" in str(error.value)
    assert "pytdc" in str(error.value)


def test_a_missing_environment_says_which_image_would_have_built_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The usual cause is running on the plain sandbox image; the message has
    to say so, because the directory listing alone explains nothing."""
    # Arrange
    monkeypatch.setenv("BIOAGENTS_VENV_ROOT", str(tmp_path))

    # Act / Assert
    with pytest.raises(FileNotFoundError, match="'boltz' is missing") as error:
        pe.environment_python("boltz")

    assert "coder.Dockerfile" in str(error.value)
    assert str(tmp_path / "boltz" / "bin" / "python") in str(error.value)


def test_the_venv_root_defaults_to_the_images_own_location(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/opt/venvs is where the Dockerfile puts them; a changed default would
    break every image already built."""
    # Arrange
    monkeypatch.delenv("BIOAGENTS_VENV_ROOT", raising=False)

    # Act / Assert
    with pytest.raises(FileNotFoundError, match="/opt/venvs/coder/bin/python"):
        pe.environment_python("coder")


# --------------------------------------------------------------------------
# Running code in one
# --------------------------------------------------------------------------


@pytest.fixture
def recorded_run(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record subprocess.run calls instead of making them."""
    calls: list[dict[str, Any]] = []

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append({"argv": argv, **kwargs})
        return subprocess.CompletedProcess(argv, 0, stdout="ok", stderr="")

    monkeypatch.setattr(pe.subprocess, "run", fake_run)
    return calls


def test_code_is_run_by_the_named_environments_interpreter(
    venv_root: Path, recorded_run: list[dict[str, Any]]
) -> None:
    """The whole point of the module: the child is a different Python."""
    # Act
    result = pe.run_in_environment("boltz", "print(1)")

    # Assert
    assert recorded_run[0]["argv"] == [
        str(venv_root / "boltz" / "bin" / "python"),
        "-c",
        "print(1)",
    ]
    assert result.stdout == "ok"


def test_the_child_is_run_so_that_a_failure_cannot_pass_for_an_empty_result(
    venv_root: Path, recorded_run: list[dict[str, Any]]
) -> None:
    """check=True is the difference between 'the prediction produced nothing'
    and 'the prediction crashed', which read identically downstream. Output is
    captured as text because the caller reads results off stdout."""
    # Act
    pe.run_in_environment("coder", "print(1)")

    # Assert
    assert recorded_run[0]["check"] is True
    assert recorded_run[0]["capture_output"] is True
    assert recorded_run[0]["text"] is True


def test_a_child_that_exits_nonzero_propagates_rather_than_being_swallowed(
    venv_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The caller must see the crash; a swallowed one becomes a silently
    missing result file an hour later."""

    # Arrange
    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.CalledProcessError(returncode=1, cmd=argv, stderr="boom")

    monkeypatch.setattr(pe.subprocess, "run", fake_run)

    # Act / Assert
    with pytest.raises(subprocess.CalledProcessError):
        pe.run_in_environment("coder", "print(1)")


def test_a_child_that_outlives_its_timeout_propagates_rather_than_being_swallowed(
    venv_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hung prediction has to surface as a timeout, not as no output."""

    # Arrange
    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=argv, timeout=kwargs["timeout"])

    monkeypatch.setattr(pe.subprocess, "run", fake_run)

    # Act / Assert
    with pytest.raises(subprocess.TimeoutExpired):
        pe.run_in_environment("coder", "print(1)", timeout=1.0)


def test_the_timeout_is_passed_to_the_child(
    venv_root: Path, recorded_run: list[dict[str, Any]]
) -> None:
    """A child without a timeout holds the sandbox open until the run dies."""
    # Act
    pe.run_in_environment("coder", "print(1)", timeout=12.5)

    # Assert
    assert recorded_run[0]["timeout"] == pytest.approx(12.5)


def test_the_default_timeout_is_five_minutes(
    venv_root: Path, recorded_run: list[dict[str, Any]]
) -> None:
    """Documented default; a silent change here changes every caller's budget."""
    # Act
    pe.run_in_environment("coder", "print(1)")

    # Assert
    assert recorded_run[0]["timeout"] == 300


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_a_timeout_that_is_not_a_finite_positive_number_is_refused(
    timeout: float, venv_root: Path, recorded_run: list[dict[str, Any]]
) -> None:
    """``timeout=inf`` reaches subprocess as 'wait forever', which is how a
    sandbox ends up pinned by a hung child for the life of the run."""
    # Act / Assert
    with pytest.raises(ValueError, match="finite and positive"):
        pe.run_in_environment("coder", "print(1)", timeout=timeout)

    assert recorded_run == [], "nothing may be spawned once the timeout is refused"


def test_an_unknown_environment_is_refused_before_anything_is_spawned(
    venv_root: Path, recorded_run: list[dict[str, Any]]
) -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="Unknown Python environment"):
        pe.run_in_environment("tensorflow", "print(1)")

    assert recorded_run == []


# --------------------------------------------------------------------------
# The environment the child is handed
# --------------------------------------------------------------------------


def test_the_child_is_pointed_at_its_own_virtualenv(
    venv_root: Path, recorded_run: list[dict[str, Any]]
) -> None:
    """Without VIRTUAL_ENV and the PATH entry, a subprocess started by the
    child resolves back to the caller's interpreter."""
    # Act
    pe.run_in_environment("boltz", "print(1)")

    # Assert
    environment = recorded_run[0]["env"]
    assert environment["VIRTUAL_ENV"] == str(venv_root / "boltz")
    assert environment["PATH"].startswith(str(venv_root / "boltz" / "bin") + os.pathsep)


def test_the_callers_path_is_kept_behind_the_environments_own(
    venv_root: Path, recorded_run: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child still needs the image's own tools on PATH."""
    # Arrange
    monkeypatch.setenv("PATH", "/usr/bin")

    # Act
    pe.run_in_environment("coder", "print(1)")

    # Assert
    assert recorded_run[0]["env"]["PATH"].endswith(os.pathsep + "/usr/bin")


@pytest.mark.parametrize("variable", ["PIP_CONSTRAINT", "UV_CONSTRAINT", "PYTHONHOME"])
def test_the_coders_pip_guard_is_not_inherited_by_another_environment(
    variable: str,
    venv_root: Path,
    recorded_run: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The coder pins NumPy and RDKit to versions Boltz deliberately differs
    from. Leaking the constraint file makes the other environment unusable."""
    # Arrange
    monkeypatch.setenv(variable, "/opt/constraints.txt")

    # Act
    pe.run_in_environment("boltz", "print(1)")

    # Assert
    assert variable not in recorded_run[0]["env"]


def test_the_rest_of_the_environment_is_inherited(
    venv_root: Path, recorded_run: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """GPU visibility travels in the environment; dropping it would send a
    Boltz prediction to the CPU without saying so."""
    # Arrange
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    # Act
    pe.run_in_environment("boltz", "print(1)")

    # Assert
    assert recorded_run[0]["env"]["CUDA_VISIBLE_DEVICES"] == "0"


# --------------------------------------------------------------------------
# The command-line entrypoint
# --------------------------------------------------------------------------


@pytest.fixture
def recorded_exec(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record os.execve instead of replacing this process with a child."""
    calls: list[dict[str, Any]] = []

    def fake_execve(path: str, argv: list[str], env: dict[str, str]) -> None:
        calls.append({"path": path, "argv": argv, "env": env})

    monkeypatch.setattr(pe.os, "execve", fake_execve)
    return calls


def test_the_cli_execs_the_named_interpreter_with_the_remaining_arguments(
    venv_root: Path, recorded_exec: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``python_environments.py boltz script.py --flag`` has to reach the
    interpreter as ``python script.py --flag``."""
    # Arrange
    monkeypatch.setattr("sys.argv", ["python_environments.py", "boltz", "script.py", "--flag"])

    # Act
    pe.main()

    # Assert
    python = str(venv_root / "boltz" / "bin" / "python")
    assert recorded_exec[0]["path"] == python
    assert recorded_exec[0]["argv"] == [python, "script.py", "--flag"]
    assert recorded_exec[0]["env"]["VIRTUAL_ENV"] == str(venv_root / "boltz")


def test_the_cli_passes_flags_through_after_a_single_separator(
    venv_root: Path, recorded_exec: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Callers write ``-- -c 'code'`` so argparse does not eat the flags.
    argparse consumes that separator itself, and the flags must survive it."""
    # Arrange
    monkeypatch.setattr("sys.argv", ["prog", "coder", "--", "-c", "print(1)"])

    # Act
    pe.main()

    # Assert
    python = str(venv_root / "coder" / "bin" / "python")
    assert recorded_exec[0]["argv"] == [python, "-c", "print(1)"]


def test_the_cli_strips_a_second_separator_argparse_left_behind(
    venv_root: Path, recorded_exec: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """argparse removes exactly one ``--``. A wrapper that adds its own on top
    of the caller's leaves a second, and Python would then look for a file
    literally named ``--`` and exit 2 with nothing useful said."""
    # Arrange
    monkeypatch.setattr("sys.argv", ["prog", "coder", "--", "--", "-c", "print(1)"])

    # Act
    pe.main()

    # Assert
    python = str(venv_root / "coder" / "bin" / "python")
    assert recorded_exec[0]["argv"] == [python, "-c", "print(1)"]


def test_the_cli_runs_a_bare_interpreter_when_given_no_arguments(
    venv_root: Path, recorded_exec: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    monkeypatch.setattr("sys.argv", ["prog", "pytdc"])

    # Act
    pe.main()

    # Assert
    assert recorded_exec[0]["argv"] == [str(venv_root / "pytdc" / "bin" / "python")]


def test_the_cli_refuses_an_environment_it_does_not_know(
    venv_root: Path, recorded_exec: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """argparse's choices are the first guard; nothing may be exec'd past it."""
    # Arrange
    monkeypatch.setattr("sys.argv", ["prog", "jax"])

    # Act / Assert
    with pytest.raises(SystemExit) as exit_info:
        pe.main()

    assert exit_info.value.code == 2
    assert recorded_exec == []
