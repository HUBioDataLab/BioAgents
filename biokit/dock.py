"""Molecular docking with AutoDock Vina, from a PDB block and SMILES.

Benchmark task 2 — rank a set of molecules by predicted affinity against a
target — never produced a ranked list. The previous docking path spread one
docking run across several LLM tool calls (prepare receptor, prepare ligand,
compute box, dock, parse), each one writing a file for the next to read, and
any single failure left a half-finished directory that nothing could resume
from. Docking twenty molecules meant a hundred tool calls.

Here one call docks a list of ligands and returns a ranked list of results,
with per-ligand failures reported as failures instead of taking the batch down.

The box matters more than anything else in this module. A box that does not
contain the real binding site produces confident, well-ranked, meaningless
affinities, so :func:`box_from_ligand` — deriving it from the structure's own
co-crystallised ligand — is the default path, and a hand-specified box must be
passed explicitly.
"""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from rdkit import Chem

from biokit._rdkit import AllChem
from biokit.struct import StructureError, bounding_box, read_ligand

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

#: Vina's default search effort. 8 is the documented default; 32 is the usual
#: setting when a ranking rather than a single pose is wanted.
DEFAULT_EXHAUSTIVENESS = 8

#: Angstroms of padding around a reference ligand when deriving a box.
DEFAULT_PADDING = 4.0

#: A box larger than this in any dimension is almost always a mistake — it
#: usually means the whole protein was used, which makes the search both slow
#: and meaningless.
MAX_BOX_EDGE = 40.0


def _triple(values: Any) -> tuple[float, float, float]:
    """Narrow a length-3 array to a typed tuple."""
    x, y, z = (float(v) for v in values)
    return (x, y, z)


class DockingError(RuntimeError):
    """A docking run could not be set up or completed."""


@dataclass(frozen=True)
class Box:
    """A docking search box, in Angstroms."""

    center: tuple[float, float, float]
    size: tuple[float, float, float]

    def __post_init__(self) -> None:
        if any(edge <= 0 for edge in self.size):
            raise DockingError(f"box size must be positive, got {self.size}")
        if any(edge > MAX_BOX_EDGE for edge in self.size):
            logger.warning(
                "box edge %.1f A exceeds %.1f A; a box this large usually means the whole "
                "protein was used and the affinities will not be meaningful",
                max(self.size),
                MAX_BOX_EDGE,
            )

    @property
    def volume(self) -> float:
        return float(np.prod(self.size))


@dataclass(frozen=True)
class Pose:
    """One docked pose."""

    affinity: float
    rmsd_lower_bound: float
    rmsd_upper_bound: float
    pdbqt: str


@dataclass(frozen=True)
class DockingResult:
    """The outcome of docking one ligand. ``error`` is set when it failed."""

    name: str
    smiles: str | None
    poses: tuple[Pose, ...] = ()
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.poses)

    @property
    def best_affinity(self) -> float | None:
        """Lowest (most favourable) predicted affinity in kcal/mol."""
        return self.poses[0].affinity if self.poses else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "smiles": self.smiles,
            "best_affinity_kcal_per_mol": self.best_affinity,
            "pose_count": len(self.poses),
            "error": self.error,
        }


# -- the box ------------------------------------------------------------


def box_from_ligand(reference: Chem.Mol | str | Path, *, padding: float = DEFAULT_PADDING) -> Box:
    """Derive a search box from a co-crystallised reference ligand.

    This is the only box worth trusting by default: it is centred on the site
    the compound was actually observed to bind.
    """
    molecule = reference if isinstance(reference, Chem.Mol) else read_ligand(reference)
    center, size = bounding_box(molecule, padding=padding)
    return Box(center=_triple(center), size=_triple(size))


def box_from_residues(
    pdb_text: str, residue_numbers: Sequence[int], *, chain: str | None = None, padding: float = 5.0
) -> Box:
    """Derive a search box from named pocket residues.

    The fallback when a structure has no bound ligand — for instance a pocket
    taken from UniProt binding-site annotations.
    """
    wanted = {int(n) for n in residue_numbers}
    if not wanted:
        raise DockingError("box_from_residues needs at least one residue number")

    points: list[list[float]] = []
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM  "):
            continue
        found = line[21].strip() or "A"
        if chain is not None and found != chain:
            continue
        try:
            if int(line[22:26]) not in wanted:
                continue
            points.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        except ValueError:
            continue

    if not points:
        raise DockingError(
            f"none of residues {sorted(wanted)} were found"
            + (f" in chain {chain}" if chain else "")
            + " — check the numbering matches this structure, not the UniProt entry"
        )
    coordinates = np.array(points, dtype=np.float64)
    low, high = coordinates.min(axis=0), coordinates.max(axis=0)
    center = (low + high) / 2.0
    size = (high - low) + 2.0 * padding
    return Box(center=_triple(center), size=_triple(size))


# -- preparation --------------------------------------------------------


def prepare_ligand(smiles: str, *, seed: int = 0xF00D, max_attempts: int = 3) -> str:
    """Build a 3-D conformer from SMILES and write it as PDBQT.

    Raises:
        DockingError: when embedding or typing fails, naming the molecule.
            The previous path returned an empty file and Vina then reported a
            confident affinity for nothing at all.
    """
    from meeko import MoleculePreparation, PDBQTWriterLegacy

    molecule = Chem.MolFromSmiles(str(smiles).strip())
    if molecule is None:
        raise DockingError(f"RDKit cannot parse the ligand SMILES {smiles!r}")
    molecule = Chem.AddHs(molecule)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    for attempt in range(max_attempts):
        params.randomSeed = seed + attempt
        if AllChem.EmbedMolecule(molecule, params) == 0:
            break
    else:
        raise DockingError(f"could not generate a 3-D conformer for {smiles!r}")
    AllChem.MMFFOptimizeMolecule(molecule, maxIters=500)

    preparator = MoleculePreparation()
    setups = preparator.prepare(molecule)
    if not setups:
        raise DockingError(f"meeko could not type the ligand {smiles!r}")
    text, ok, message = PDBQTWriterLegacy.write_string(setups[0])
    if not ok:
        raise DockingError(f"meeko could not write PDBQT for {smiles!r}: {message}")
    return str(text)


def prepare_receptor(pdb_text: str, *, allow_bad_residues: bool = True) -> str:
    """Strip a PDB block to a dockable receptor and convert it to PDBQT.

    Waters, ions and the co-crystallised ligand are removed. Leaving the
    reference ligand in place blocks its own site, and every affinity then
    describes a pocket that is already full — a failure that produces
    plausible-looking numbers rather than an error.

    Args:
        allow_bad_residues: Keep going past residues meeko cannot template
            (non-standard or incomplete ones). Crystal structures routinely
            contain them, and refusing the whole receptor over one modified
            residue is how a docking run ends with no result at all.

    Raises:
        DockingError: when the block has no protein atoms, or meeko fails.
    """
    from meeko import MoleculePreparation, PDBQTWriterLegacy, Polymer, ResidueChemTemplates

    kept = [line for line in pdb_text.splitlines() if line.startswith("ATOM  ")]
    if not kept:
        raise DockingError(
            "the receptor block has no ATOM records — this looks like a ligand "
            "or an empty file, not a protein"
        )

    try:
        polymer = Polymer.from_pdb_string(
            "\n".join(kept) + "\nEND\n",
            ResidueChemTemplates.create_from_defaults(),
            MoleculePreparation(),
            allow_bad_res=allow_bad_residues,
        )
        written = PDBQTWriterLegacy.write_string_from_polymer(polymer)
    except Exception as exc:  # meeko raises a wide range of its own types
        raise DockingError(
            "meeko could not prepare the receptor. Missing side chains and "
            f"non-standard residues are the usual cause: {exc}"
        ) from exc

    text = written[0] if isinstance(written, tuple) else written
    if not str(text).strip():
        raise DockingError("meeko produced an empty receptor PDBQT")
    return str(text)


# -- docking ------------------------------------------------------------


def dock(
    receptor_pdbqt: str | Path,
    ligands: Sequence[str] | Sequence[tuple[str, str]],
    box: Box,
    *,
    exhaustiveness: int = DEFAULT_EXHAUSTIVENESS,
    poses: int = 9,
    seed: int = 0xF00D,
    cpu: int = 0,
) -> list[DockingResult]:
    """Dock a batch of ligands and return them ranked by best affinity.

    Args:
        receptor_pdbqt: Receptor PDBQT text or a path to it. Prepared once and
            reused for every ligand — the previous path re-prepared it per call.
        ligands: SMILES strings, or ``(name, smiles)`` pairs.
        box: Search box. Derive it with :func:`box_from_ligand`.
        exhaustiveness: Vina's search effort.
        poses: Poses to keep per ligand.
        seed: Fixed so a rerun reproduces the same ranking.
        cpu: 0 lets Vina choose.

    Returns:
        One :class:`DockingResult` per ligand, successes first and sorted by
        affinity, failures last with ``error`` set. A ligand that cannot be
        prepared does not abort the batch; losing nineteen results to one bad
        SMILES is how the previous run produced nothing at all.
    """
    from vina import Vina

    pairs: list[tuple[str, str]] = []
    for index, entry in enumerate(ligands):
        if isinstance(entry, tuple):
            pairs.append((str(entry[0]), str(entry[1])))
        else:
            pairs.append((f"ligand_{index + 1}", str(entry)))
    if not pairs:
        raise DockingError("dock() needs at least one ligand")

    receptor_path = Path(receptor_pdbqt) if not str(receptor_pdbqt).startswith("ATOM") else None
    results: list[DockingResult] = []

    with tempfile.TemporaryDirectory() as workdir:
        if receptor_path is None:
            receptor_path = Path(workdir) / "receptor.pdbqt"
            receptor_path.write_text(str(receptor_pdbqt), encoding="utf-8")

        engine = Vina(sf_name="vina", cpu=cpu, seed=seed, verbosity=0)
        engine.set_receptor(str(receptor_path))
        engine.compute_vina_maps(center=list(box.center), box_size=list(box.size))

        for name, smiles in pairs:
            try:
                engine.set_ligand_from_string(prepare_ligand(smiles, seed=seed))
                engine.dock(exhaustiveness=exhaustiveness, n_poses=poses)
                energies = np.atleast_2d(engine.energies(n_poses=poses))
                blocks = _split_models(engine.poses(n_poses=poses))
                results.append(
                    DockingResult(
                        name=name,
                        smiles=smiles,
                        poses=tuple(
                            Pose(
                                affinity=float(row[0]),
                                rmsd_lower_bound=float(row[1]) if len(row) > 1 else 0.0,
                                rmsd_upper_bound=float(row[2]) if len(row) > 2 else 0.0,
                                pdbqt=blocks[index] if index < len(blocks) else "",
                            )
                            for index, row in enumerate(energies)
                        ),
                    )
                )
            except (DockingError, StructureError, RuntimeError, ValueError) as exc:
                logger.warning("docking %s failed: %s", name, exc)
                results.append(DockingResult(name=name, smiles=smiles, error=str(exc)))

    return rank(results)


def _split_models(pdbqt: str) -> list[str]:
    """Split Vina's multi-MODEL output into one self-contained block per pose.

    Vina returns every pose in one string. Handing that whole string to each
    pose would make them indistinguishable — and an RMSD computed against it
    silently uses pose 1 whichever pose was asked for.
    """
    blocks: list[str] = []
    current: list[str] = []
    for line in pdbqt.splitlines():
        if line.startswith("MODEL"):
            current = []
            continue
        if line.startswith("ENDMDL"):
            if current:
                blocks.append("\n".join(current) + "\n")
            current = []
            continue
        current.append(line)
    if current and not blocks:
        blocks.append("\n".join(current) + "\n")
    return blocks


def rank(results: Sequence[DockingResult]) -> list[DockingResult]:
    """Sort docking results: most favourable affinity first, failures last."""
    ok = sorted(
        (r for r in results if r.ok), key=lambda r: r.best_affinity if r.best_affinity else 0.0
    )
    return [*ok, *(r for r in results if not r.ok)]


def summarise(results: Sequence[DockingResult]) -> str:
    """A short human- and model-readable ranking table.

    Deliberately compact: the previous run pasted whole PDBQT pose blocks into
    the transcript, which is both unreadable and the bulk of its token cost.
    """
    lines = [f"{len(results)} ligands docked", ""]
    lines.append(f"{'rank':>4}  {'name':<24} {'affinity (kcal/mol)':>20}")
    for index, result in enumerate(rank(results), start=1):
        if result.ok:
            lines.append(f"{index:>4}  {result.name[:24]:<24} {result.best_affinity:>20.2f}")
        else:
            lines.append(
                f"{'-':>4}  {result.name[:24]:<24} {'FAILED: ' + (result.error or '')[:40]:>20}"
            )
    return "\n".join(lines)
