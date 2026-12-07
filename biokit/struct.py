"""Structural comparison: ligand pose RMSD and protein backbone RMSD.

Benchmark task 1 asked for the RMSD between a predicted ligand pose and the
crystallographic one. The old tree contained no RMSD implementation at all —
`grep -i rmsd` over every structural and docking module returns nothing — so
the agent wrote one inline, atom-by-atom in input order, and reported a number.

That number is wrong whenever the molecule has any symmetry. A benzene ring
can be numbered six ways and a carboxylate two; an index-wise RMSD over a
perfectly reproduced pose can read 2.5 A purely because the atom orders differ.
Nothing downstream can tell a symmetry artefact from a bad prediction.

Two RMSDs are offered here and they are *not* interchangeable:

- :func:`pose_rmsd` corrects for symmetry but does **not** superpose. This is
  what pose prediction is scored with: the prediction and the reference are
  already in the same frame, and re-aligning them hides exactly the error being
  measured.
- :func:`aligned_rmsd` superposes optimally first. This answers "are these the
  same conformer", not "did the docking put it in the right place".

Picking the second when you meant the first always reports a smaller, better
number, which is why they have different names rather than a boolean flag.
"""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolAlign

from biokit._rdkit import AllChem

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

#: Backbone atom used for protein RMSD. Comparing all atoms conflates backbone
#: displacement with side-chain rotamer differences.
BACKBONE_ATOM = "CA"

_THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "SEC": "U",
    "PYL": "O",
    "MSE": "M",
}


class StructureError(ValueError):
    """A structure could not be read, or two structures cannot be compared."""


@dataclass(frozen=True)
class Rmsd:
    """One RMSD measurement, with the context needed to interpret it."""

    value: float
    atom_count: int
    method: str
    superposed: bool

    def __str__(self) -> str:
        how = "after optimal superposition" if self.superposed else "in place"
        return f"{self.value:.3f} A over {self.atom_count} atoms ({self.method}, {how})"


# -- reading ------------------------------------------------------------


def read_ligand(source: str | Path, *, fmt: str | None = None, sanitize: bool = True) -> Chem.Mol:
    """Read a single ligand from a file path or an in-memory block.

    Args:
        source: A path, or the structure text itself.
        fmt: ``pdb``, ``sdf``, ``mol``, ``mol2`` or ``pdbqt``. Inferred from the
            file suffix when *source* is a path.
        sanitize: Leave on unless RDKit rejects a docking output's valences.

    Raises:
        StructureError: with the source named, rather than returning None — the
            old tools returned None and failed three calls later on an
            AttributeError that pointed at the wrong step.
    """
    path = source if isinstance(source, Path) else None
    if path is None and "\n" not in str(source) and len(str(source)) < 4096:
        candidate = Path(str(source))
        path = candidate if candidate.exists() else None

    if path is not None:
        text = path.read_text(encoding="utf-8", errors="replace")
        suffix = (fmt or path.suffix.lstrip(".")).lower()
    else:
        text = str(source)
        suffix = (fmt or "pdb").lower()

    if suffix == "pdbqt":
        return _read_pdbqt(text)

    if suffix == "sdf":
        supplier = Chem.SDMolSupplier()
        supplier.SetData(text, sanitize=sanitize, removeHs=False)
        molecule = next(iter(supplier), None)
    elif suffix == "mol":
        molecule = Chem.MolFromMolBlock(text, sanitize=sanitize, removeHs=False)
    elif suffix == "mol2":
        molecule = Chem.MolFromMol2Block(text, sanitize=sanitize, removeHs=False)
    else:
        molecule = Chem.MolFromPDBBlock(text, sanitize=sanitize, removeHs=False)

    if molecule is None:
        raise StructureError(
            f"RDKit could not read a {suffix} ligand from "
            f"{path if path is not None else 'the given block'}"
        )
    return molecule


def _read_pdbqt(text: str) -> Chem.Mol:
    """Read an AutoDock PDBQT pose with meeko.

    PDBQT puts AutoDock *types* in the element column — ``A`` for aromatic
    carbon, ``NA``/``OA`` for hydrogen-bond acceptors — so reading it as PDB
    fails with "Element 'A' not found". meeko reconstructs the real molecule
    from the SMILES recorded in the file's own REMARK lines, which also
    restores the bond orders a coordinate-only reader would have to guess.
    """
    from meeko import PDBQTMolecule, RDKitMolCreate

    with tempfile.TemporaryDirectory() as workdir:
        path = Path(workdir) / "pose.pdbqt"
        path.write_text(text, encoding="utf-8")
        try:
            pdbqt = PDBQTMolecule.from_file(str(path), skip_typing=True)
            molecules = RDKitMolCreate.from_pdbqt_mol(pdbqt)
        except Exception as exc:  # meeko raises its own types
            raise StructureError(f"meeko could not read the PDBQT pose: {exc}") from exc

    found = [m for m in molecules if m is not None]
    if not found:
        raise StructureError(
            "the PDBQT holds no reconstructable ligand. Poses written without "
            "meeko's REMARK SMILES lines cannot be read back with bond orders."
        )
    return Chem.Mol(found[0])


def assign_bond_orders(molecule: Chem.Mol, template_smiles: str) -> Chem.Mol:
    """Give a coordinate-only structure the bond orders of a known SMILES.

    A ligand pulled out of a PDB file has coordinates and elements but no bond
    orders — PDB does not record them. RDKit's symmetry matching works on the
    molecular *graph*, so without this step a crystal pose and a docked pose of
    the same compound are different molecules and the RMSD either refuses to
    compute or silently matches the wrong atoms.

    Args:
        template_smiles: The authoritative SMILES, e.g. from
            :meth:`biokit.data.pdb.Pdb.ligand_smiles`.
    """
    template = Chem.MolFromSmiles(str(template_smiles).strip())
    if template is None:
        raise StructureError(f"cannot parse the template SMILES {template_smiles!r}")
    try:
        assigned = Chem.Mol(AllChem.AssignBondOrdersFromTemplate(template, molecule))
    except ValueError as exc:
        raise StructureError(
            f"the structure does not match the template SMILES {template_smiles!r}: {exc}"
        ) from exc

    # RDKit returns the molecule *unchanged* when the template does not match,
    # rather than raising. Silently keeping the unassigned bonds is worse than
    # failing: the RMSD that follows then matches the wrong atoms.
    if Chem.MolToSmiles(Chem.RemoveHs(assigned)) != Chem.MolToSmiles(template):
        raise StructureError(
            f"the structure does not match the template SMILES {template_smiles!r} "
            f"({Chem.RemoveHs(molecule).GetNumAtoms()} heavy atoms vs "
            f"{template.GetNumAtoms()} in the template) — bond orders were not assigned"
        )
    return assigned


def strip_hydrogens(molecule: Chem.Mol) -> Chem.Mol:
    """Return a copy with explicit hydrogens removed.

    Pose RMSD is reported over heavy atoms: hydrogen positions are mostly
    inferred rather than observed, so including them measures the placement
    program's conventions, not the prediction.
    """
    return Chem.RemoveHs(molecule)


# -- ligand RMSD --------------------------------------------------------


def _comparable(reference: Chem.Mol, probe: Chem.Mol) -> tuple[Chem.Mol, Chem.Mol]:
    left, right = strip_hydrogens(reference), strip_hydrogens(probe)
    if left.GetNumAtoms() != right.GetNumAtoms():
        raise StructureError(
            f"the two ligands have different heavy-atom counts "
            f"({left.GetNumAtoms()} vs {right.GetNumAtoms()}). An RMSD between "
            "different molecules is meaningless — check that both files hold "
            "the same compound and that neither kept its hydrogens."
        )
    if left.GetNumConformers() == 0 or right.GetNumConformers() == 0:
        raise StructureError("both ligands need 3-D coordinates to compare")
    return left, right


#: How far two ligands may sit apart, as a multiple of their own radius,
#: before the comparison is treated as cross-frame rather than as a bad
#: pose. Beyond about 2.5 radii the two copies do not overlap at all --
#: they are more than a whole molecule apart -- and an RMSD between them
#: has stopped describing a pose.
#:
#: Erring tight on purpose. Refusing a real comparison costs one keyword
#: argument, which the message names; letting a cross-frame one through
#: costs a confident wrong number in a report, which is what happened. On
#: the run that prompted this the margin at 3.0 was 23.1 A against 20.8 A,
#: close enough that a slightly nearer prediction would have passed.
FRAME_MISMATCH_RATIO = 2.5

#: ...and never below this, so a small molecule modestly displaced is not
#: mistaken for one in the wrong frame.
FRAME_MISMATCH_FLOOR_A = 10.0


def _radius(molecule: Chem.Mol) -> float:
    """Furthest heavy atom from the centroid: the molecule's own scale."""
    positions = molecule.GetConformer().GetPositions()
    centre = positions.mean(axis=0)
    return float(max((((positions - centre) ** 2).sum(axis=1)) ** 0.5))


def _separation(left: Chem.Mol, right: Chem.Mol) -> float:
    a = left.GetConformer().GetPositions().mean(axis=0)
    b = right.GetConformer().GetPositions().mean(axis=0)
    return float((((a - b) ** 2).sum()) ** 0.5)


def _refuse_if_another_frame(left: Chem.Mol, right: Chem.Mol) -> None:
    """Stop a comparison between two coordinate systems.

    Raises:
        StructureError: when the two ligands are further apart than any
            pose error could put them, which means they were never in one
            frame to begin with.
    """
    separation = _separation(left, right)
    limit = max(FRAME_MISMATCH_RATIO * max(_radius(left), _radius(right)), FRAME_MISMATCH_FLOOR_A)
    if separation <= limit:
        return
    raise StructureError(
        f"these two ligands are {separation:.1f} A apart, far beyond the "
        f"{limit:.1f} A a misplaced pose could explain, so they are almost "
        "certainly in different coordinate frames -- a predicted complex "
        "carries its own origin, a crystal carries the PDB's. Superpose the "
        "two proteins first and apply that transform to the ligand, then "
        "compare. If the pose really is this far out and the frames do "
        "match, pass allow_distant=True."
    )


def pose_rmsd(reference: Chem.Mol, probe: Chem.Mol, *, allow_distant: bool = False) -> Rmsd:
    """Symmetry-corrected RMSD **without** superposition.

    This is the pose-prediction metric: the two structures are already in the
    same coordinate frame, and superposing them would absorb the very
    displacement being measured. Symmetric atoms are matched by graph
    automorphism, so a correctly reproduced ring does not score as an error
    merely because its atoms are numbered differently.

    That shared frame used to be assumed. It is now checked, because the
    assumption fails in exactly the comparison this function is reached
    for: a co-folded complex carries its own origin and a crystal carries
    the PDB's, and the number that comes back is then a measure of the gap
    between two origins rather than of anything about the pose.

    Args:
        allow_distant: Return the number anyway. For a pose that really is
            that far out, in frames the caller knows to match.

    Raises:
        StructureError: when the two ligands sit further apart than a
            misplaced pose could explain.
    """
    left, right = _comparable(reference, probe)
    if not allow_distant:
        _refuse_if_another_frame(left, right)
    value = float(rdMolAlign.CalcRMS(right, left))
    return Rmsd(
        value=value,
        atom_count=left.GetNumAtoms(),
        method="symmetry-corrected",
        superposed=False,
    )


def aligned_rmsd(reference: Chem.Mol, probe: Chem.Mol) -> Rmsd:
    """Symmetry-corrected RMSD **after** optimal superposition.

    Answers "is this the same conformer", not "was it placed correctly".
    ``probe`` is modified in place by RDKit, as its API requires.
    """
    left, right = _comparable(reference, probe)
    value = float(rdMolAlign.GetBestRMS(right, left))
    return Rmsd(
        value=value,
        atom_count=left.GetNumAtoms(),
        method="symmetry-corrected",
        superposed=True,
    )


def naive_rmsd(reference: Chem.Mol, probe: Chem.Mol) -> Rmsd:
    """Index-wise RMSD, with no symmetry correction.

    Present only so a run can show how much the symmetry correction was worth;
    never report this as *the* RMSD. It is what the previous benchmark run
    computed by hand.
    """
    left, right = _comparable(reference, probe)
    a = left.GetConformer().GetPositions()
    b = right.GetConformer().GetPositions()
    value = float(np.sqrt(((a - b) ** 2).sum(axis=1).mean()))
    return Rmsd(value=value, atom_count=len(a), method="index-wise", superposed=False)


# -- protein RMSD -------------------------------------------------------


@dataclass(frozen=True)
class Backbone:
    """C-alpha coordinates of one chain, with its sequence and residue numbers."""

    chain: str
    sequence: str
    residue_numbers: tuple[int, ...]
    coordinates: np.ndarray

    def __len__(self) -> int:
        return len(self.sequence)


def backbone(pdb_text: str, *, chain: str | None = None) -> Backbone:
    """Extract one chain's C-alpha trace from a PDB block.

    Args:
        chain: Chain identifier. Defaults to the first chain encountered, which
            is the right guess for a single-chain prediction and the wrong one
            for a complex — pass it explicitly when it matters.
    """
    rows: list[tuple[str, int, str, float, float, float]] = []
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if line[12:16].strip() != BACKBONE_ATOM:
            continue
        residue = line[17:20].strip().upper()
        letter = _THREE_TO_ONE.get(residue)
        if letter is None:
            continue
        found = line[21].strip() or "A"
        if chain is not None and found != chain:
            continue
        try:
            number = int(line[22:26])
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
        except ValueError:
            continue
        rows.append((found, number, letter, x, y, z))

    if not rows:
        where = f"chain {chain}" if chain else "any chain"
        raise StructureError(f"no C-alpha atoms found for {where}")

    picked = chain or rows[0][0]
    rows = [row for row in rows if row[0] == picked]
    # An altloc or a duplicated residue would otherwise contribute twice.
    seen: set[int] = set()
    unique = []
    for row in rows:
        if row[1] in seen:
            continue
        seen.add(row[1])
        unique.append(row)

    return Backbone(
        chain=picked,
        sequence="".join(row[2] for row in unique),
        residue_numbers=tuple(row[1] for row in unique),
        coordinates=np.array([[row[3], row[4], row[5]] for row in unique], dtype=np.float64),
    )


def kabsch_rmsd(reference: np.ndarray, probe: np.ndarray) -> float:
    """RMSD after the optimal rigid superposition of *probe* onto *reference*."""
    left = np.asarray(reference, dtype=np.float64)
    right = np.asarray(probe, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 2 or left.shape[1] != 3:
        raise StructureError(
            f"expected two matching (N, 3) arrays, got {left.shape} and {right.shape}"
        )
    if len(left) == 0:
        raise StructureError("cannot superpose zero atoms")

    left = left - left.mean(axis=0)
    right = right - right.mean(axis=0)
    u, _, vt = np.linalg.svd(right.T @ left)
    # Guard against a reflection: an improper rotation can fit a mirror image
    # and report a convincingly small RMSD for the wrong-handed structure.
    sign = np.sign(np.linalg.det(u @ vt))
    correction = np.diag([1.0, 1.0, sign])
    rotation = u @ correction @ vt
    rotated = right @ rotation
    return float(np.sqrt(((rotated - left) ** 2).sum(axis=1).mean()))


def _aligned_pairs(left: str, right: str) -> list[tuple[int, int]]:
    """Index pairs of residues that align between two sequences."""
    from Bio import Align

    aligner = Align.PairwiseAligner(scoring="blastp")
    aligner.mode = "global"
    alignment = next(iter(aligner.align(left, right)))
    pairs: list[tuple[int, int]] = []
    for left_block, right_block in zip(alignment.aligned[0], alignment.aligned[1], strict=True):
        pairs.extend(
            (left_block[0] + offset, right_block[0] + offset)
            for offset in range(left_block[1] - left_block[0])
        )
    return pairs


def protein_rmsd(
    reference_pdb: str,
    probe_pdb: str,
    *,
    chain: str | None = None,
    probe_chain: str | None = None,
) -> Rmsd:
    """C-alpha RMSD between two structures of the same protein.

    The residues are matched by **sequence alignment**, not by residue number.
    Crystal structures renumber, skip disordered loops and start at arbitrary
    offsets; pairing by residue number silently compares residue 1 of one
    structure with a different residue of the other and reports a large RMSD
    that looks like a bad prediction.

    Raises:
        StructureError: when fewer than three residues align, which is too few
            to superpose meaningfully.
    """
    left = backbone(reference_pdb, chain=chain)
    right = backbone(probe_pdb, chain=probe_chain if probe_chain is not None else chain)

    pairs = _aligned_pairs(left.sequence, right.sequence)
    if len(pairs) < 3:
        raise StructureError(
            f"only {len(pairs)} residues align between the two chains "
            f"({len(left)} vs {len(right)} residues) — are these the same protein?"
        )

    a = left.coordinates[[i for i, _ in pairs]]
    b = right.coordinates[[j for _, j in pairs]]
    return Rmsd(
        value=kabsch_rmsd(a, b),
        atom_count=len(pairs),
        method="C-alpha, sequence-aligned",
        superposed=True,
    )


@dataclass(frozen=True)
class Span:
    """A run of consecutive residues where two structures disagree."""

    start: int
    end: int
    max_distance: float

    @property
    def residues(self) -> int:
        return self.end - self.start + 1

    def __str__(self) -> str:
        where = f"{self.start}" if self.residues == 1 else f"{self.start}-{self.end}"
        return f"{where} ({self.residues} res, up to {self.max_distance:.1f} A)"


@dataclass(frozen=True)
class Disagreement:
    """Where two structures differ, not just by how much.

    One RMSD cannot tell a bad model from a good one with a loose loop.
    Task 1's co-fold scored 4.540 A against 4GV1, which reads as a poor
    prediction; eleven residues carried all of it and the other 318
    superposed at 1.268 A.
    """

    rmsd: float
    trimmed_rmsd: float
    residue_count: int
    outliers: tuple[Span, ...]
    cutoff: float

    def render(self) -> str:
        """One line, ready to put in an answer."""
        if not self.outliers:
            return f"{self.rmsd:.3f} A over {self.residue_count} residues, nowhere above {self.cutoff:.1f} A"
        dropped = sum(span.residues for span in self.outliers)
        where = "; ".join(str(span) for span in self.outliers)
        return (
            f"{self.rmsd:.3f} A over {self.residue_count} residues, but "
            f"{dropped} of them carry it: {where}. "
            f"The remaining {self.residue_count - dropped} superpose at "
            f"{self.trimmed_rmsd:.3f} A."
        )


def _superposed_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-point distance after optimally superposing *b* onto *a*."""
    a_centred, b_centred = a - a.mean(axis=0), b - b.mean(axis=0)
    u, _, vt = np.linalg.svd(b_centred.T @ a_centred)
    flip = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, flip]) @ u.T
    distances: np.ndarray = np.linalg.norm(a_centred - (rotation @ b_centred.T).T, axis=1)
    return distances


def _spans(numbers: list[int], distances: list[float]) -> tuple[Span, ...]:
    """Group consecutive residue numbers into runs."""
    out: list[Span] = []
    start = previous = None
    worst = 0.0
    for number, distance in zip(numbers, distances, strict=True):
        if start is None:
            start = previous = number
            worst = distance
        elif number == (previous or 0) + 1:
            previous = number
            worst = max(worst, distance)
        else:
            out.append(Span(start=start, end=previous or start, max_distance=worst))
            start = previous = number
            worst = distance
    if start is not None:
        out.append(Span(start=start, end=previous or start, max_distance=worst))
    return tuple(out)


def disagreement(
    reference_pdb: str,
    probe_pdb: str,
    *,
    cutoff: float = 5.0,
    chain: str | None = None,
    probe_chain: str | None = None,
) -> Disagreement:
    """Which residues two structures place differently, and what the rest is worth.

    Ask this whenever a protein RMSD looks bad. A prediction can be right
    everywhere that matters and still score badly, because one disordered
    loop with nothing holding it -- a missing phosphorylation, an absent
    binding partner -- drags the mean up on its own.

    Args:
        cutoff: Distance, in angstroms, past which a residue counts as
            disagreeing. Residue numbers are the reference's.

    Raises:
        StructureError: when fewer than three residues align.
    """
    left = backbone(reference_pdb, chain=chain)
    right = backbone(probe_pdb, chain=probe_chain if probe_chain is not None else chain)
    pairs = _aligned_pairs(left.sequence, right.sequence)
    if len(pairs) < 3:
        raise StructureError(
            f"only {len(pairs)} residues align between the two chains "
            f"({len(left)} vs {len(right)} residues) -- are these the same protein?"
        )

    a = left.coordinates[[i for i, _ in pairs]]
    b = right.coordinates[[j for _, j in pairs]]
    distances = _superposed_distances(a, b)
    numbers = [left.residue_numbers[i] for i, _ in pairs]

    over = distances > cutoff
    outliers = _spans(
        [n for n, flag in zip(numbers, over, strict=True) if flag],
        [float(d) for d, flag in zip(distances, over, strict=True) if flag],
    )
    kept = ~over
    trimmed = kabsch_rmsd(a[kept], b[kept]) if kept.sum() >= 3 else float("nan")
    return Disagreement(
        rmsd=kabsch_rmsd(a, b),
        trimmed_rmsd=trimmed,
        residue_count=len(pairs),
        outliers=outliers,
        cutoff=cutoff,
    )


# -- geometry helpers ---------------------------------------------------


def centroid(molecule: Chem.Mol) -> np.ndarray:
    """Geometric centre of a ligand's heavy atoms."""
    heavy = strip_hydrogens(molecule)
    if heavy.GetNumConformers() == 0:
        raise StructureError("the ligand has no 3-D coordinates")
    return np.asarray(heavy.GetConformer().GetPositions()).mean(axis=0)  # type: ignore[no-any-return]  # RDKit conformer returns untyped Any


def bounding_box(molecule: Chem.Mol, *, padding: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """Docking box ``(centre, size)`` derived from a reference ligand.

    Deriving the box from the crystallographic ligand is what makes a redocking
    run comparable to the reference; a box guessed from the whole protein's
    centroid usually does not contain the real site at all.

    Args:
        padding: Angstroms added on each side, so the ligand can move.
    """
    heavy = strip_hydrogens(molecule)
    if heavy.GetNumConformers() == 0:
        raise StructureError("the ligand has no 3-D coordinates")
    positions = np.asarray(heavy.GetConformer().GetPositions())
    low, high = positions.min(axis=0), positions.max(axis=0)
    return (low + high) / 2.0, (high - low) + 2.0 * padding


def contacts(
    pdb_text: str, ligand_atoms: Sequence[tuple[float, float, float]], *, cutoff: float = 4.0
) -> list[dict[str, Any]]:
    """Protein residues within *cutoff* Angstroms of any ligand atom.

    Returns one record per residue, nearest first, so a binding-site summary is
    a short ranked list rather than a dump of every atom pair.
    """
    if cutoff <= 0:
        raise StructureError("cutoff must be positive")
    ligand = np.asarray(ligand_atoms, dtype=np.float64)
    if ligand.ndim != 2 or ligand.shape[1] != 3:
        raise StructureError(f"expected ligand coordinates of shape (N, 3), got {ligand.shape}")

    nearest: dict[tuple[str, int, str], float] = {}
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM  "):
            continue
        residue = line[17:20].strip().upper()
        if residue not in _THREE_TO_ONE:
            continue
        try:
            number = int(line[22:26])
            point = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64
            )
        except ValueError:
            continue
        distance = float(np.sqrt(((ligand - point) ** 2).sum(axis=1)).min())
        if distance > cutoff:
            continue
        key = (line[21].strip() or "A", number, residue)
        if key not in nearest or distance < nearest[key]:
            nearest[key] = distance

    return [
        {
            "chain": chain,
            "residue_number": number,
            "residue_name": residue,
            "one_letter": _THREE_TO_ONE[residue],
            "min_distance": round(distance, 2),
        }
        for (chain, number, residue), distance in sorted(nearest.items(), key=lambda kv: kv[1])
    ]
