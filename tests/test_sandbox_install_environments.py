"""Tests for the builder of the sandbox image's three Python environments.

This runs once, inside a Docker build, where a mistake becomes an image that
looks fine until an agent reaches for the environment it broke. Three things
here are load-bearing and were untested:

* PyTDC needs Python 3.11 specifically, and the other two must *not* get it.
* torch is downloaded from the index the build selected, then installed from
  the local copy, so the pinned CUDA build is what lands.
* Boltz's triangle kernels are installed only on a CUDA build and only without
  their dependencies -- with them, pip cannot resolve the image at all; on a
  CPU image they are several hundred megabytes of device code that can never
  run.

Every subprocess is faked, so no test builds an environment.
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING, Any

import pytest

from bioagents.sandbox import install_environments as ie

if TYPE_CHECKING:
    from pathlib import Path

CPU_INDEX = "https://download.pytorch.org/whl/cpu"
CUDA_INDEX = "https://download.pytorch.org/whl/cu130"


class Build:
    """Everything the builder shells out to or creates, recorded."""

    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []
        self.venvs: list[str] = []
        self.find_calls: list[list[str]] = []

    @property
    def commands(self) -> list[list[str]]:
        return [call["argv"] for call in self.runs]

    def commands_matching(self, *words: str) -> list[list[str]]:
        """Commands whose argv contains each of *words* as a whole argument."""
        return [argv for argv in self.commands if all(word in argv for word in words)]

    def commands_containing(self, fragment: str) -> list[list[str]]:
        """Commands with *fragment* inside any argument, for path arguments."""
        return [argv for argv in self.commands if any(fragment in arg for arg in argv)]


@pytest.fixture
def build(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Build:
    recorder = Build()

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorder.runs.append({"argv": list(argv), **kwargs})
        return subprocess.CompletedProcess(argv, 0)

    def fake_check_output(argv: list[str], **_kwargs: Any) -> str:
        recorder.find_calls.append(list(argv))
        return "/managed/python3.11\n"

    class FakeEnvBuilder:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def create(self, directory: Path | str) -> None:
            recorder.venvs.append(str(directory))

    monkeypatch.setattr(ie.subprocess, "run", fake_run)
    monkeypatch.setattr(ie.subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(ie.venv, "EnvBuilder", FakeEnvBuilder)
    monkeypatch.setenv("BIOAGENTS_VENV_ROOT", str(tmp_path / "venvs"))
    monkeypatch.setenv("BIOAGENTS_INSTALL_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("TORCH_VERSION", raising=False)
    monkeypatch.delenv("TORCH_INDEX_URL", raising=False)
    return recorder


# --------------------------------------------------------------------------
# Which interpreter each environment is built on
# --------------------------------------------------------------------------


def test_the_coder_and_boltz_environments_are_built_with_the_images_python(
    build: Build, tmp_path: Path
) -> None:
    """Only PyTDC needs an older interpreter; pinning the others to it too
    would drag the whole image back to 3.11."""
    # Act
    ie.install_environments(("coder", "boltz"))

    # Assert
    assert build.venvs == [
        str(tmp_path / "venvs" / "coder"),
        str(tmp_path / "venvs" / "boltz"),
    ]
    assert build.find_calls == []


def test_pytdc_is_built_on_a_managed_python_3_11(build: Build, tmp_path: Path) -> None:
    """PyTDC does not import on 3.12; the environment exists for that reason."""
    # Act
    ie.install_environments(("pytdc",))

    # Assert
    assert build.find_calls == [
        ["uv", "python", "find", "--no-project", "--managed-python", "3.11"]
    ]
    assert build.venvs == [], "pytdc must not use the image's own venv builder"
    assert build.commands[0] == [
        "/managed/python3.11",
        "-m",
        "venv",
        str(tmp_path / "venvs" / "pytdc"),
    ]


def test_every_declared_environment_is_built_by_default(build: Build) -> None:
    """A dropped name is an image that is missing an environment entirely."""
    # Act
    ie.install_environments()

    # Assert
    for name in ie.ENVIRONMENTS:
        assert build.commands_containing(f"{name}.lock.txt"), f"{name} was never installed"


# --------------------------------------------------------------------------
# torch
# --------------------------------------------------------------------------


def test_torch_is_downloaded_from_the_selected_index_then_installed_offline(
    build: Build, tmp_path: Path
) -> None:
    """Installing straight from the index risks pip resolving a different
    build; downloading first and then installing --no-index pins exactly the
    wheel that was fetched."""
    # Act
    ie.install_environments(("coder",))

    # Assert
    download = build.commands_matching("download")[0]
    install = build.commands_matching("--no-index")[0]
    assert "torch==2.14.1" in download
    assert download[download.index("--index-url") + 1] == CPU_INDEX
    assert "torch==2.14.1" in install
    assert install[install.index("--find-links") + 1] == str(tmp_path / "cache" / "torch-wheels")
    assert build.commands.index(download) < build.commands.index(install)


def test_the_torch_version_and_index_are_taken_from_the_build_environment(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Dockerfile selects CPU or CUDA this way; hard-coding either here
    would make one of the two images silently wrong."""
    # Arrange
    monkeypatch.setenv("TORCH_VERSION", "2.15.0")
    monkeypatch.setenv("TORCH_INDEX_URL", CUDA_INDEX)

    # Act
    ie.install_environments(("coder",))

    # Assert
    download = build.commands_matching("download")[0]
    assert "torch==2.15.0" in download
    assert download[download.index("--index-url") + 1] == CUDA_INDEX


def test_torch_is_installed_before_the_lock_file_that_depends_on_it(
    build: Build,
) -> None:
    """A lock file installed first would pull its own torch off PyPI and
    overwrite the pinned build."""
    # Act
    ie.install_environments(("boltz",))

    # Assert
    torch_install = build.commands.index(build.commands_matching("--no-index")[0])
    lock_install = build.commands.index(build.commands_containing("boltz.lock.txt")[0])
    assert torch_install < lock_install


def test_pip_itself_is_pinned_before_anything_is_installed_with_it(
    build: Build,
) -> None:
    """An image whose pip floats is an image that stops reproducing."""
    # Act
    ie.install_environments(("coder",))

    # Assert
    upgrade = build.commands_matching("--upgrade")[0]
    assert "pip>=25.3,<27" in upgrade
    assert "setuptools==80.9.0" in upgrade
    assert build.commands.index(upgrade) == 0


# --------------------------------------------------------------------------
# The dependency check, and Boltz's triangle kernels
# --------------------------------------------------------------------------


def test_each_environment_is_checked_for_conflicts_before_it_is_accepted(
    build: Build,
) -> None:
    """``pip check`` is what turns a broken resolution into a failed build
    rather than an agent's ImportError an hour into a run."""
    # Act
    ie.install_environments(("coder",))

    # Assert
    checks = build.commands_matching("check")
    assert len(checks) == 1
    assert build.commands.index(checks[0]) == len(build.commands) - 1


def test_the_triangle_kernels_are_installed_for_boltz_on_a_cuda_build(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Boltz routes a GPU prediction through them and raises rather than
    degrading -- after the MSA has already been paid for."""
    # Arrange
    monkeypatch.setenv("TORCH_INDEX_URL", CUDA_INDEX)

    # Act
    ie.install_environments(("boltz",))

    # Assert
    kernels = build.commands_matching("--no-deps")
    assert len(kernels) == 1
    for package in ie.TRIANGLE_KERNELS:
        assert package in kernels[0]


def test_the_triangle_kernels_are_installed_without_their_dependencies(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Their declared dependency is a whole cuda-toolkit distribution that
    conflicts with the runtime torch already bundles; pip cannot satisfy both."""
    # Arrange
    monkeypatch.setenv("TORCH_INDEX_URL", CUDA_INDEX)

    # Act
    ie.install_environments(("boltz",))

    # Assert
    kernels = build.commands_matching("--no-deps")[0]
    assert "--no-deps" in kernels


def test_the_triangle_kernels_are_installed_after_pip_check_not_before(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Installed --no-deps, they fail ``pip check`` by design. Running the
    check afterwards would fail every CUDA image."""
    # Arrange
    monkeypatch.setenv("TORCH_INDEX_URL", CUDA_INDEX)

    # Act
    ie.install_environments(("boltz",))

    # Assert
    assert build.commands.index(build.commands_matching("check")[0]) < build.commands.index(
        build.commands_matching("--no-deps")[0]
    )


def test_a_cpu_image_does_not_carry_the_cuda_only_kernels(build: Build) -> None:
    """Several hundred megabytes of device code a CPU image can never run."""
    # Act
    ie.install_environments(("boltz",))

    # Assert
    assert build.commands_matching("--no-deps") == []


def test_the_kernels_belong_to_boltz_alone_even_on_a_cuda_build(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The coder and PyTDC environments neither need nor can resolve them."""
    # Arrange
    monkeypatch.setenv("TORCH_INDEX_URL", CUDA_INDEX)

    # Act
    ie.install_environments(("coder", "pytdc"))

    # Assert
    assert build.commands_matching("--no-deps") == []


# --------------------------------------------------------------------------
# The environment the build subprocesses inherit
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variable", ["PIP_CONSTRAINT", "UV_CONSTRAINT", "PYTHONHOME", "PYTHONPATH"]
)
def test_an_outer_pin_cannot_leak_into_the_environments_being_built(
    variable: str, build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The three environments pin deliberately different versions of NumPy and
    RDKit. An inherited constraint file silently overrides all three."""
    # Arrange
    monkeypatch.setenv(variable, "/opt/constraints.txt")

    # Act
    ie.install_environments(("coder",))

    # Assert
    assert all(variable not in call["env"] for call in build.runs)


def test_every_install_shares_one_wheel_cache(build: Build, tmp_path: Path) -> None:
    """Three environments install overlapping wheel sets; without a shared
    cache the build downloads torch three times."""
    # Act
    ie.install_environments()

    # Assert
    caches = {call["env"]["PIP_CACHE_DIR"] for call in build.runs}
    assert caches == {str(tmp_path / "cache")}


def test_a_build_without_a_declared_cache_uses_a_directory_it_cleans_up(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A CI build with no persistent cache must not leave the image's layers
    carrying a wheel cache it will never reuse."""
    # Arrange
    monkeypatch.delenv("BIOAGENTS_INSTALL_CACHE", raising=False)

    # Act
    ie.install_environments(("coder",))

    # Assert
    caches = {call["env"]["PIP_CACHE_DIR"] for call in build.runs}
    assert len(caches) == 1
    cache = caches.pop()
    assert "bioagents-wheel-cache-" in cache
    assert not ie.Path(cache).exists(), "the temporary cache must be removed after the build"


def test_every_step_is_run_with_check_so_a_failure_fails_the_image(
    build: Build,
) -> None:
    """A pip install that fails without check=True produces an image that is
    missing a package and says nothing about it."""
    # Act
    ie.install_environments()

    # Assert
    assert all(call["check"] is True for call in build.runs)
