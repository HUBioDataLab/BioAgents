"""Co-folding a protein with a ligand, using the Boltz-2 model in the image.

Benchmark task 1 — predict the 4GV1 complex and measure the ligand RMSD —
has never been completed by this project, and the reason turned out not to be
the science. Boltz 2.2.1 is installed in the image, in its own virtualenv at
``/opt/venvs/boltz``, because its dependency pins conflict with the coder
environment's. Nothing told the agent that. biokit exposed ``chem``, ``data``,
``dock``, ``esm`` and ``struct``, so the agent probed for a folding model,
found none importable, wrote an honest "missing capability" report and
stopped — having spent four minutes of model time proving the absence of
something that was two directories away.

So the capability is a module now. It appears in the API reference the agent
reads before writing its first line, and one call runs the model.

The separate interpreter is an implementation detail of the install, not of
the science, and is handled here rather than explained to the model.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil

# Runs the pinned Boltz CLI in its dedicated venv with explicit arg lists.
import subprocess  # nosec B404
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

logger = logging.getLogger(__name__)

#: Where install_environments.py puts the Boltz interpreter.
VENV_ROOT = Path(os.environ.get("BIOAGENTS_VENV_ROOT", "/opt/venvs"))

#: Where weights land when ``BOLTZ_CACHE`` says nothing. The sandbox sets
#: that variable to a host directory mounted into every container, so a
#: second prediction anywhere does not download the gigabyte again.
DEFAULT_CACHE = Path("/opt/boltz-cache")

#: Boltz's own defaults. Lowering recycling is the honest knob for a budget:
#: it trades accuracy for time in a way the caller can report.
DEFAULT_RECYCLING_STEPS = 3
DEFAULT_SAMPLING_STEPS = 200
DEFAULT_DIFFUSION_SAMPLES = 1

#: A prediction that has not finished in this long has, in practice, not
#: started: on a CPU the model takes hours, and a run budget is an hour.
DEFAULT_TIMEOUT_SEC = 3600.0

#: Chain ids assigned in order, protein first.
_CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

#: A sequence that is not this is a parsing mistake, not a protein.
_RESIDUES = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYXBZUO]+$", re.IGNORECASE)


class FoldError(RuntimeError):
    """A structure prediction could not be set up or completed."""


@dataclass(frozen=True)
class Capability:
    """What this sandbox can actually run, and on what.

    Returned by :func:`available` so a plan can be made before a model is
    loaded rather than after an hour of CPU inference.
    """

    boltz: bool
    gpu: bool
    version: str = ""
    detail: str = ""

    @property
    def usable(self) -> bool:
        """Boltz on a CPU finishes in hours, which no run budget allows."""
        return self.boltz and self.gpu

    def as_dict(self) -> dict[str, Any]:
        return {
            "boltz": self.boltz,
            "gpu": self.gpu,
            "version": self.version,
            "usable": self.usable,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class Prediction:
    """One predicted structure and the confidence Boltz reported for it."""

    structure: Path
    confidence: dict[str, float] = field(default_factory=dict)
    out_dir: Path = Path()

    @property
    def ptm(self) -> float | None:
        return self.confidence.get("ptm")

    @property
    def iptm(self) -> float | None:
        """Interface pTM: the number to quote for a protein-ligand complex."""
        return self.confidence.get("iptm")

    def as_dict(self) -> dict[str, Any]:
        return {
            "structure": str(self.structure),
            "confidence": dict(self.confidence),
            "out_dir": str(self.out_dir),
        }


def cache_dir() -> Path:
    """Where Boltz keeps its weights, read at call time.

    The sandbox points ``BOLTZ_CACHE`` at a mount shared by every run. Reading
    it here rather than at import means a test, or a caller with its own
    cache, does not have to reach into this module.
    """
    return Path(os.environ.get("BOLTZ_CACHE") or DEFAULT_CACHE)


def _python() -> Path:
    python = VENV_ROOT / "boltz" / "bin" / "python"
    if not python.is_file():
        raise FoldError(
            f"No Boltz environment at {python}. This module only works inside "
            "the sandbox image built from docker/coder.Dockerfile."
        )
    return python


def _gpu_visible() -> bool:
    try:
        # Invokes the fixed Boltz venv interpreter without a shell.
        probe = subprocess.run(  # nosec B603
            [str(_python()), "-c", "import torch; print(torch.cuda.is_available())"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (FoldError, OSError, subprocess.TimeoutExpired):
        return False
    return probe.stdout.strip().endswith("True")


def available() -> Capability:
    """Whether a co-folding prediction can be run here, and why not if not.

    Call this before planning a folding step. A CPU-only sandbox reports
    ``usable=False``: Boltz will still run if asked, but not inside an hour.
    """
    try:
        python = _python()
    except FoldError as error:
        return Capability(boltz=False, gpu=False, detail=str(error))
    # Invokes the fixed Boltz venv interpreter without a shell.
    probe = subprocess.run(  # nosec B603
        [
            str(python),
            "-c",
            "import importlib.metadata as m; print(m.version('boltz'))",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if probe.returncode != 0:
        return Capability(boltz=False, gpu=False, detail=probe.stderr.strip()[-300:])
    gpu = _gpu_visible()
    return Capability(
        boltz=True,
        gpu=gpu,
        version=probe.stdout.strip(),
        detail=(
            ""
            if gpu
            else "No CUDA device is visible to the sandbox, so a prediction would "
            "run on the CPU and take hours. Start the container with the GPU."
        ),
    )


def _yaml(sequences: Sequence[str], ligands: Sequence[str]) -> str:
    """Boltz's input schema, written out rather than depending on its parser."""
    lines = ["version: 1", "sequences:"]
    chains = iter(_CHAIN_IDS)
    for sequence in sequences:
        lines += ["  - protein:", f"      id: {next(chains)}", f"      sequence: {sequence}"]
    for smiles in ligands:
        lines += ["  - ligand:", f"      id: {next(chains)}", f"      smiles: '{smiles}'"]
    return "\n".join(lines) + "\n"


def _confidence(directory: Path, name: str) -> dict[str, float]:
    found = sorted(directory.rglob(f"confidence_{name}_model_0.json"))
    if not found:
        return {}
    payload = json.loads(found[0].read_text(encoding="utf-8"))
    return {k: float(v) for k, v in payload.items() if isinstance(v, int | float)}


#: Where a Boltz virtualenv keeps its installed packages.
_SITE_PACKAGES = Path("lib/python3.12/site-packages")

#: Shared libraries the loader is not told about: the triangle kernels'
#: own ``libcue_ops.so``, and the CUDA runtime torch bundles that it links
#: against. The ``nvidia/*/lib`` glob is deliberate -- cu12 and cu13 use
#: differently named directories, and a pinned one loses the kernels at the
#: next torch release.
_LIBRARY_GLOBS = ("cuequivariance_ops/lib", "nvidia/*/lib")


@lru_cache(maxsize=1)
def _kernels_available() -> bool:
    """Whether Boltz's accelerated triangle kernels can actually be used.

    Asked of the Boltz virtualenv, not this one. Boltz runs in its own
    environment; importing the package here would answer a question nobody
    asked, always with "no", and switch the fast path off on exactly the
    machines that have it.

    Without the kernels Boltz does not degrade -- it raises mid-prediction,
    after the MSA is already paid for -- and the slow path does not finish
    a 329-residue co-fold in 50 minutes, measured.
    """
    try:
        finished = subprocess.run(  # nosec B603 - fixed argv
            [
                str(VENV_ROOT / "boltz" / "bin" / "python"),
                "-c",
                "import cuequivariance_ops_torch",
            ],
            capture_output=True,
            text=True,
            timeout=60.0,
            check=False,
            env=_boltz_environment(dict(os.environ)),
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return finished.returncode == 0


def _boltz_environment(base: Mapping[str, str], *, venv_root: Path | None = None) -> dict[str, str]:
    """*base* with the kernel wheels' shared library made findable.

    Their wheel ships ``libcue_ops.so`` under the package rather than
    anywhere the dynamic loader looks, and declares a dependency on
    cuda-toolkit that conflicts with the CUDA runtime torch already
    bundles. Installed without that dependency, all it needs is the paths:
    its own, and torch's, since ``libcue_ops.so`` links against the
    ``libnvrtc`` torch carries and does not announce either.
    """
    environment = dict(base)
    packages = (venv_root or VENV_ROOT) / "boltz" / _SITE_PACKAGES
    found = [
        str(directory)
        for pattern in _LIBRARY_GLOBS
        for directory in sorted(packages.glob(pattern))
        if directory.is_dir()
    ]
    if not found:
        return environment
    existing = environment.get("LD_LIBRARY_PATH", "")
    environment["LD_LIBRARY_PATH"] = ":".join([*found, existing] if existing else found)
    return environment


def _tail(stream: str | bytes | None, limit: int = 600) -> str:
    """The last of what a killed subprocess managed to say."""
    if not stream:
        return ""
    text = stream.decode("utf-8", "replace") if isinstance(stream, bytes) else stream
    return text.strip()[-limit:]


def _predict_command(
    specification: Path,
    destination: Path,
    cache: Path,
    *,
    recycling_steps: int = DEFAULT_RECYCLING_STEPS,
    sampling_steps: int = DEFAULT_SAMPLING_STEPS,
    diffusion_samples: int = DEFAULT_DIFFUSION_SAMPLES,
    output_format: str = "pdb",
    use_msa_server: bool = True,
) -> list[str]:
    """The argv for one ``boltz predict`` run."""
    command = [
        str(VENV_ROOT / "boltz" / "bin" / "boltz"),
        "predict",
        str(specification),
        "--out_dir",
        str(destination),
        "--cache",
        str(cache),
        "--accelerator",
        "gpu",
        "--recycling_steps",
        str(recycling_steps),
        "--sampling_steps",
        str(sampling_steps),
        "--diffusion_samples",
        str(diffusion_samples),
        "--output_format",
        output_format,
        "--override",
    ]
    if use_msa_server:
        command.append("--use_msa_server")
    if not _kernels_available():
        # Slower, and it finishes. The alternative is not a faster
        # prediction, it is no prediction.
        command.append("--no_kernels")
    return command


def cofold(  # debt: split before adding to it  # noqa: C901
    protein: str | Sequence[str],
    ligand: str | Sequence[str] = (),
    *,
    out_dir: Path | str,
    name: str = "complex",
    recycling_steps: int = DEFAULT_RECYCLING_STEPS,
    sampling_steps: int = DEFAULT_SAMPLING_STEPS,
    diffusion_samples: int = DEFAULT_DIFFUSION_SAMPLES,
    use_msa_server: bool = True,
    output_format: str = "pdb",
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> Prediction:
    """Predict the structure of one or more chains, optionally with ligands.

    Args:
        protein: One amino-acid sequence, or several for a complex.
        ligand: SMILES for any small molecules to co-fold with it.
        out_dir: Directory for the prediction. Created if it does not exist.
        name: Basename for the prediction's files.
        recycling_steps: Boltz recycling iterations; fewer is faster and worse.
        sampling_steps: Diffusion steps.
        diffusion_samples: How many poses to generate; the first is returned.
        use_msa_server: Fetch an MSA from the public MMseqs2 server. Without
            one the prediction is single-sequence and markedly less accurate.
        output_format: ``pdb`` or ``mmcif``.
        timeout_sec: Give up after this long.

    Returns:
        The predicted structure's path and Boltz's confidence scores.

    Raises:
        FoldError: Boltz is missing, the input is not a protein, or the run
            failed. A CPU-only sandbox is refused rather than left to run for
            hours; call :func:`available` first to see that coming.
    """
    sequences = [protein] if isinstance(protein, str) else list(protein)
    ligands = [ligand] if isinstance(ligand, str) else list(ligand)
    if not sequences:
        raise FoldError("cofold needs at least one protein sequence")
    for sequence in sequences:
        cleaned = sequence.strip()
        if not cleaned or not _RESIDUES.match(cleaned):
            raise FoldError(
                f"{sequence[:40]!r} is not an amino-acid sequence. Pass the sequence "
                "itself, not a FASTA file, a PDB id or a nucleotide string."
            )
    if output_format not in {"pdb", "mmcif"}:
        raise FoldError(f"output_format must be 'pdb' or 'mmcif', not {output_format!r}")

    capability = available()
    if not capability.boltz:
        raise FoldError(f"Boltz is not usable in this sandbox: {capability.detail}")
    if not capability.gpu:
        raise FoldError(
            "Boltz would run on the CPU here, which takes hours and will exhaust "
            "the run budget without producing a structure. " + capability.detail
        )

    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    cache = cache_dir()
    try:
        cache.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise FoldError(f"Boltz weight cache {cache} is not writable: {error}") from error

    with tempfile.TemporaryDirectory(prefix="biokit-fold-") as staging:
        specification = Path(staging) / f"{name}.yaml"
        specification.write_text(_yaml(sequences, ligands), encoding="utf-8")
        command = _predict_command(
            specification,
            destination,
            cache,
            recycling_steps=recycling_steps,
            sampling_steps=sampling_steps,
            diffusion_samples=diffusion_samples,
            output_format=output_format,
            use_msa_server=use_msa_server,
        )
        logger.info("boltz predict %s (%d chains, %d ligands)", name, len(sequences), len(ligands))
        try:
            # Fixed boltz predict argument list, shell=False.
            completed = subprocess.run(  # nosec B603
                command,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
                cwd=staging,
                env=_boltz_environment(dict(os.environ)),
            )
        except subprocess.TimeoutExpired as error:
            # Whatever Boltz had said by then, which is the difference
            # between "it was slow" and "it was parked with the GPU idle":
            # one is a budget to raise and the other is a bug, and the
            # seconds alone cannot tell them apart.
            said = _tail(error.stdout) or _tail(error.stderr)
            detail = f" Boltz last said: {said}" if said else ""
            raise FoldError(
                f"boltz predict did not finish in {timeout_sec:.0f}s.{detail}"
            ) from error
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout).strip()[-800:]
            raise FoldError(f"boltz predict failed: {tail}")

    suffix = "pdb" if output_format == "pdb" else "cif"
    produced = sorted(destination.rglob(f"{name}_model_0.{suffix}"))
    if not produced:
        raise FoldError(
            f"boltz predict reported success but wrote no {name}_model_0.{suffix} "
            f"under {destination}"
        )
    final = destination / f"{name}.{suffix}"
    shutil.copyfile(produced[0], final)
    return Prediction(
        structure=final,
        confidence=_confidence(destination, name),
        out_dir=destination,
    )


__all__ = [
    "DEFAULT_CACHE",
    "Capability",
    "FoldError",
    "Prediction",
    "available",
    "cofold",
]
