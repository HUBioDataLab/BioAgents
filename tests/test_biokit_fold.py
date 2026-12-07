"""Tests for biokit.fold.

The model itself cannot run here — it needs the image, a GPU and a gigabyte of
weights — so these cover what the wrapper decides before and after Boltz runs:
the input it refuses, the YAML it writes, the refusal on a CPU-only sandbox,
and what it does with what Boltz leaves behind.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from biokit import fold

if TYPE_CHECKING:
    from collections.abc import Sequence

SEQUENCE = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
LIGAND = "CC(=O)Oc1ccccc1C(=O)O"


# -- what it refuses before spending anything ---------------------------


def test_a_pdb_id_is_not_a_sequence(tmp_path: Path) -> None:
    # The likeliest mistake: the agent has just fetched 4GV1 and passes the id.
    with pytest.raises(fold.FoldError, match="not an amino-acid sequence"):
        fold.cofold("4GV1", LIGAND, out_dir=tmp_path)


def test_a_fasta_header_is_not_a_sequence(tmp_path: Path) -> None:
    with pytest.raises(fold.FoldError, match="not an amino-acid sequence"):
        fold.cofold(">sp|P12345|KINASE\nMKTAYIAK", out_dir=tmp_path)


def test_no_protein_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(fold.FoldError, match="at least one protein"):
        fold.cofold([], LIGAND, out_dir=tmp_path)


def test_an_unknown_output_format_is_refused(tmp_path: Path) -> None:
    with pytest.raises(fold.FoldError, match="output_format"):
        fold.cofold(SEQUENCE, out_dir=tmp_path, output_format="xyz")


def test_a_cpu_only_sandbox_is_refused_rather_than_left_to_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Boltz on a CPU takes hours, and a run budget is an hour.

    Starting it anyway spends the whole budget and produces nothing, which is
    worse than saying so.
    """
    monkeypatch.setattr(
        fold, "available", lambda: fold.Capability(boltz=True, gpu=False, detail="no CUDA")
    )
    with pytest.raises(fold.FoldError, match="CPU"):
        fold.cofold(SEQUENCE, LIGAND, out_dir=tmp_path)


def test_a_sandbox_without_boltz_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        fold, "available", lambda: fold.Capability(boltz=False, gpu=True, detail="no venv")
    )
    with pytest.raises(fold.FoldError, match="not usable"):
        fold.cofold(SEQUENCE, out_dir=tmp_path)


# -- the input it writes ------------------------------------------------


def test_the_specification_names_every_chain_once() -> None:
    text = fold._yaml([SEQUENCE, "MKV"], [LIGAND])
    assert text.splitlines()[0] == "version: 1"
    assert "      id: A" in text
    assert "      id: B" in text
    assert "      id: C" in text
    assert f"      sequence: {SEQUENCE}" in text
    assert f"      smiles: '{LIGAND}'" in text


def test_a_ligand_only_complex_still_starts_chains_at_a() -> None:
    # Protein chains come first, so a single-protein run is always chain A —
    # which is what every downstream superposition assumes.
    text = fold._yaml([SEQUENCE], [])
    assert "      id: A" in text
    assert "      id: B" not in text


# -- what it does with Boltz's output -----------------------------------


class _Boltz:
    """A stand-in for the CLI that writes the files Boltz would write."""

    def __init__(self, *, returncode: int = 0, produce: bool = True) -> None:
        self.returncode = returncode
        self.produce = produce
        self.command: list[str] = []

    def __call__(self, command: Sequence[str], **kwargs: Any) -> Any:
        self.command = list(command)
        out_dir = Path(command[command.index("--out_dir") + 1])
        name = Path(command[2]).stem  # boltz predict <spec.yaml>
        if self.produce:
            nested = out_dir / f"boltz_results_{name}" / "predictions" / name
            nested.mkdir(parents=True, exist_ok=True)
            (nested / f"{name}_model_0.pdb").write_text("ATOM      1  N   MET A   1\n")
            (nested / f"confidence_{name}_model_0.json").write_text(
                json.dumps({"confidence_score": 0.81, "ptm": 0.77, "iptm": 0.64, "chains": ["A"]})
            )

        class _Completed:
            returncode = self.returncode
            stdout = ""
            stderr = "boltz exploded"

        return _Completed()


@pytest.fixture
def on_a_gpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        fold, "available", lambda: fold.Capability(boltz=True, gpu=True, version="2.2.1")
    )
    monkeypatch.setenv("BOLTZ_CACHE", str(tmp_path / "weights"))
    # Pinned, so these tests exercise the wrapper rather than this machine's
    # Boltz venv -- the kernel probe shells out, and `_Boltz` below is not it.
    monkeypatch.setattr(fold, "_kernels_available", lambda: True)


def test_a_successful_run_returns_the_structure_and_its_confidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_a_gpu: None
) -> None:
    monkeypatch.setattr(fold.subprocess, "run", _Boltz())
    prediction = fold.cofold(SEQUENCE, LIGAND, out_dir=tmp_path)

    assert prediction.structure == tmp_path / "complex.pdb"
    assert prediction.structure.is_file()
    # iptm, not ptm, is the number that means anything for a complex.
    assert prediction.iptm == pytest.approx(0.64)
    assert prediction.ptm == pytest.approx(0.77)
    # A non-numeric field in Boltz's json must not end up in a float dict.
    assert "chains" not in prediction.confidence


def test_the_structure_is_copied_to_a_predictable_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_a_gpu: None
) -> None:
    """Boltz buries its output under boltz_results_<name>/predictions/<name>/.

    An agent that has to guess that path writes a glob, gets it wrong, and
    reports a missing file for a prediction that succeeded.
    """
    monkeypatch.setattr(fold.subprocess, "run", _Boltz())
    prediction = fold.cofold(SEQUENCE, out_dir=tmp_path, name="p38")
    assert prediction.structure == tmp_path / "p38.pdb"


def test_a_failed_run_raises_with_boltzs_own_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_a_gpu: None
) -> None:
    monkeypatch.setattr(fold.subprocess, "run", _Boltz(returncode=1, produce=False))
    with pytest.raises(fold.FoldError, match="boltz exploded"):
        fold.cofold(SEQUENCE, out_dir=tmp_path)


def test_a_run_that_writes_nothing_is_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_a_gpu: None
) -> None:
    # Exit code 0 with no structure is the shape of a silent failure, and the
    # one case where a wrapper must not report success.
    monkeypatch.setattr(fold.subprocess, "run", _Boltz(produce=False))
    with pytest.raises(fold.FoldError, match="wrote no"):
        fold.cofold(SEQUENCE, out_dir=tmp_path)


def test_the_msa_server_is_used_unless_turned_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_a_gpu: None
) -> None:
    # Single-sequence Boltz is markedly worse, so the accurate path is default.
    boltz = _Boltz()
    monkeypatch.setattr(fold.subprocess, "run", boltz)
    fold.cofold(SEQUENCE, out_dir=tmp_path)
    assert "--use_msa_server" in boltz.command

    fold.cofold(SEQUENCE, out_dir=tmp_path, use_msa_server=False)
    assert "--use_msa_server" not in boltz.command


def test_the_weight_cache_is_passed_to_boltz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_a_gpu: None
) -> None:
    boltz = _Boltz()
    monkeypatch.setattr(fold.subprocess, "run", boltz)
    fold.cofold(SEQUENCE, out_dir=tmp_path)
    assert boltz.command[boltz.command.index("--cache") + 1] == str(fold.cache_dir())
    assert fold.cache_dir().is_dir()


# -- capability reporting -----------------------------------------------


def test_a_missing_environment_is_reported_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    """``available`` is the call a plan is made from; it must always answer."""
    monkeypatch.setattr(fold, "VENV_ROOT", Path("/nowhere"))
    capability = fold.available()
    assert capability.boltz is False
    assert capability.usable is False
    assert "/nowhere" in capability.detail


def test_boltz_without_a_gpu_is_not_usable() -> None:
    capability = fold.Capability(boltz=True, gpu=False)
    assert capability.usable is False
    assert capability.as_dict()["usable"] is False


class TestKernels:
    """Boltz's fast triangle kernels are optional; treating them as required
    turned a working GPU into no co-folding at all.

    On a GPU, Boltz routes through ``cuequivariance_ops_torch``. It is not on
    PyPI, it was not in the image, and Boltz does not degrade on its own: the
    benchmark's co-folding node reached the model in 69s and died there, every
    time, for want of a package the prediction does not actually need.
    """

    def test_kernels_are_disabled_when_the_ops_package_is_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(fold, "_kernels_available", lambda: False)

        assert "--no_kernels" in fold._predict_command(
            Path("spec.yaml"), Path("/out"), Path("/cache")
        )

    def test_kernels_are_left_on_when_the_ops_package_is_there(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """They are several times faster; turning them off blindly is a tax."""
        monkeypatch.setattr(fold, "_kernels_available", lambda: True)

        assert "--no_kernels" not in fold._predict_command(
            Path("spec.yaml"), Path("/out"), Path("/cache")
        )

    def test_the_check_asks_the_venv_that_actually_runs_boltz(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Boltz runs in its own environment, not the agent's.

        Importing the package here answers a question nobody asked: the
        agent's venv never has it and Boltz's may. Checked in the wrong
        interpreter the answer is always no, so the fast path would be
        switched off on exactly the machines that have it.
        """
        seen: list[list[str]] = []

        def _fake_run(command, **kwargs):  # type: ignore[no-untyped-def]  # test double
            seen.append(command)
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        fold._kernels_available.cache_clear()
        monkeypatch.setattr(fold.subprocess, "run", _fake_run)

        assert fold._kernels_available() is True
        assert str(fold.VENV_ROOT / "boltz" / "bin" / "python") == seen[0][0]
        fold._kernels_available.cache_clear()

    def test_the_check_answers_no_when_the_import_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fold._kernels_available.cache_clear()
        monkeypatch.setattr(
            fold.subprocess,
            "run",
            lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="no module"),
        )

        assert fold._kernels_available() is False
        fold._kernels_available.cache_clear()

    def test_the_check_survives_a_missing_interpreter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Asked on a host with no Boltz at all, it must answer, not raise."""
        fold._kernels_available.cache_clear()
        monkeypatch.setattr(
            fold.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError())
        )

        assert fold._kernels_available() is False
        fold._kernels_available.cache_clear()


class TestKernelLibraryPath:
    def test_the_ops_library_is_put_on_the_path_when_present(self, tmp_path: Path) -> None:
        """Its wheel ships libcue_ops.so somewhere the loader does not look."""
        lib = tmp_path / "boltz" / "lib" / "python3.12" / "site-packages"
        (lib / "cuequivariance_ops" / "lib").mkdir(parents=True)

        env = fold._boltz_environment({"PATH": "/usr/bin"}, venv_root=tmp_path)

        assert str(lib / "cuequivariance_ops" / "lib") in env["LD_LIBRARY_PATH"]
        assert env["PATH"] == "/usr/bin"

    def test_an_existing_library_path_is_kept(self, tmp_path: Path) -> None:
        lib = tmp_path / "boltz" / "lib" / "python3.12" / "site-packages"
        (lib / "cuequivariance_ops" / "lib").mkdir(parents=True)

        env = fold._boltz_environment({"LD_LIBRARY_PATH": "/already/here"}, venv_root=tmp_path)

        assert "/already/here" in env["LD_LIBRARY_PATH"]

    def test_nothing_is_added_when_the_library_is_not_installed(self, tmp_path: Path) -> None:
        assert "LD_LIBRARY_PATH" not in fold._boltz_environment({}, venv_root=tmp_path)

    def test_torchs_own_cuda_libraries_are_found_too(self, tmp_path: Path) -> None:
        """libcue_ops.so links against libnvrtc, which torch bundles and the
        loader is told about no more than it is told about libcue_ops."""
        packages = tmp_path / "boltz" / "lib" / "python3.12" / "site-packages"
        (packages / "cuequivariance_ops" / "lib").mkdir(parents=True)
        (packages / "nvidia" / "cu13" / "lib").mkdir(parents=True)

        path = fold._boltz_environment({}, venv_root=tmp_path)["LD_LIBRARY_PATH"]

        assert str(packages / "nvidia" / "cu13" / "lib") in path

    def test_the_cuda_major_version_is_not_hardcoded(self, tmp_path: Path) -> None:
        """cu12 and cu13 put it in differently named directories, and a
        pinned name means the next torch release loses the kernels."""
        packages = tmp_path / "boltz" / "lib" / "python3.12" / "site-packages"
        (packages / "cuequivariance_ops" / "lib").mkdir(parents=True)
        (packages / "nvidia" / "cu99" / "lib").mkdir(parents=True)

        path = fold._boltz_environment({}, venv_root=tmp_path)["LD_LIBRARY_PATH"]

        assert str(packages / "nvidia" / "cu99" / "lib") in path


class TestWhatATimeoutSays:
    """A prediction that ran out of time must say what it was doing.

    `capture_output=True` holds everything Boltz printed until it exits, so
    a run killed on the deadline threw all of it away and reported only the
    number of seconds. That is the difference between "it was slow" and "it
    was parked on a futex with the GPU at idle" -- one of which is a tuning
    problem and the other a bug, and the message could not tell them apart.
    """

    def test_the_tail_of_boltzs_output_survives_the_deadline(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_a_gpu: None
    ) -> None:
        def _timeout(*args: Any, **kwargs: Any) -> Any:
            raise subprocess.TimeoutExpired(
                cmd="boltz",
                timeout=60.0,
                output="Processing input data.\nRunning structure prediction",
                stderr="",
            )

        monkeypatch.setattr(fold.subprocess, "run", _timeout)

        with pytest.raises(fold.FoldError, match="Running structure prediction"):
            fold.cofold(SEQUENCE, out_dir=tmp_path, timeout_sec=60.0)

    def test_it_still_says_how_long_it_waited(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_a_gpu: None
    ) -> None:
        monkeypatch.setattr(
            fold.subprocess,
            "run",
            lambda *a, **k: (_ for _ in ()).throw(
                subprocess.TimeoutExpired(cmd="boltz", timeout=60.0)
            ),
        )

        with pytest.raises(fold.FoldError, match="60s"):
            fold.cofold(SEQUENCE, out_dir=tmp_path, timeout_sec=60.0)


# -- probing, capability reporting, and cache/confidence edges ----------


def test_prediction_as_dict_serialises_paths_and_copies_confidence(tmp_path: Path) -> None:
    """as_dict must stringify Path fields and isolate the returned confidence dict."""
    # Arrange
    pred = fold.Prediction(
        structure=tmp_path / "complex.pdb",
        confidence={"ptm": 0.8, "iptm": 0.7},
        out_dir=tmp_path,
    )

    # Act
    payload = pred.as_dict()
    payload["confidence"]["ptm"] = 0.0

    # Assert
    assert payload["structure"] == str(tmp_path / "complex.pdb")
    assert payload["out_dir"] == str(tmp_path)
    assert pred.ptm == pytest.approx(0.8)


def test_confidence_returns_empty_dict_when_no_json_was_written(tmp_path: Path) -> None:
    """Missing confidence JSON should yield an empty mapping rather than raising."""
    # Act / Assert
    assert fold._confidence(tmp_path, "missing") == {}


def test_unwritable_weight_cache_raises_fold_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_a_gpu: None
) -> None:
    """If BOLTZ_CACHE cannot be created (e.g. points to a file), fail before
    invoking Boltz with a message naming the cache path."""
    # Arrange
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("file", encoding="utf-8")
    monkeypatch.setenv("BOLTZ_CACHE", str(blocker))

    # Act / Assert
    with pytest.raises(fold.FoldError, match="not writable"):
        fold.cofold(SEQUENCE, out_dir=tmp_path / "out")


def test_gpu_visible_handles_true_false_and_probe_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_gpu_visible parses the probe output and returns False when the probe
    cannot run or times out."""
    # Arrange: fake boltz python executable inside tmp_path.
    boltz_py = tmp_path / "boltz" / "bin" / "python"
    boltz_py.parent.mkdir(parents=True)
    boltz_py.write_text("", encoding="utf-8")
    monkeypatch.setattr(fold, "VENV_ROOT", tmp_path)

    # Act / Assert: True
    monkeypatch.setattr(
        fold.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout="True\n", stderr=""),
    )
    assert fold._gpu_visible() is True

    # Act / Assert: False
    monkeypatch.setattr(
        fold.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout="False\n", stderr=""),
    )
    assert fold._gpu_visible() is False

    # Act / Assert: TimeoutExpired -> False
    def raise_timeout(*_a: Any, **_kw: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd="python", timeout=120)

    monkeypatch.setattr(fold.subprocess, "run", raise_timeout)
    assert fold._gpu_visible() is False


def test_available_reports_version_failure_cpu_only_and_gpu_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """available() must distinguish broken Boltz install, CPU-only host, and
    a fully usable GPU sandbox."""
    # Arrange
    boltz_py = tmp_path / "boltz" / "bin" / "python"
    boltz_py.parent.mkdir(parents=True)
    boltz_py.write_text("", encoding="utf-8")
    monkeypatch.setattr(fold, "VENV_ROOT", tmp_path)

    # Case 1: boltz metadata probe fails
    monkeypatch.setattr(
        fold.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=1, stdout="", stderr="PackageNotFoundError"),
    )
    broken = fold.available()
    assert broken.boltz is False
    assert broken.gpu is False
    assert "PackageNotFoundError" in broken.detail

    # Case 2: boltz installed, no GPU
    monkeypatch.setattr(
        fold.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout="2.2.1\n", stderr=""),
    )
    monkeypatch.setattr(fold, "_gpu_visible", lambda: False)
    cpu_only = fold.available()
    assert cpu_only.boltz is True
    assert cpu_only.gpu is False
    assert cpu_only.usable is False
    assert cpu_only.version == "2.2.1"
    assert "No CUDA device" in cpu_only.detail

    # Case 3: boltz installed + GPU visible
    monkeypatch.setattr(fold, "_gpu_visible", lambda: True)
    ready = fold.available()
    assert ready.boltz is True
    assert ready.gpu is True
    assert ready.usable is True
    assert ready.version == "2.2.1"
    assert ready.detail == ""
