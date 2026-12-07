"""Cheminformatics: descriptors, fingerprints, scaffolds and splits.

Three benchmark tasks live here, and all three failed in the same way: the
agent had a *tool* for each step, so a scaffold split arrived as a JSON blob of
indices that the next tool had to re-read, and nothing could hold a fingerprint
matrix in memory between calls. These are plain functions returning plain
arrays — one sandbox cell composes the whole pipeline.

The scaffold split is deterministic by construction. A random split of a
molecular dataset inflates every metric, because near-duplicate analogues land
on both sides; the reference numbers this project is measured against
(BBBP AUROC 0.87, ESOL RMSE 1.83) are scaffold-split numbers, and a run that
quietly used a random split would report a better score for worse science.
"""

from __future__ import annotations

import logging
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import QED, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from biokit._rdkit import Crippen, Descriptors, Lipinski, RDLogger

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

#: RDKit logs a warning per unparsable SMILES. Over a 2,000-molecule dataset
#: that is 2,000 lines of noise in the transcript the model has to read.
RDLogger.DisableLog("rdApp.*")

DEFAULT_RADIUS = 2
DEFAULT_N_BITS = 2048


def _sa_scorer() -> Any | None:
    """RDKit ships the synthetic-accessibility scorer as a contrib script."""
    try:
        from rdkit.Chem import RDConfig

        contrib = str(Path(RDConfig.RDContribDir) / "SA_Score")
        if contrib not in sys.path:
            sys.path.append(contrib)
        import sascorer  # type: ignore[import-not-found]  # put on sys.path above
    except ImportError:  # pragma: no cover - depends on the RDKit build
        logger.warning("SA_Score contrib not available; sa_score will be None")
        return None
    return sascorer


_SASCORER = _sa_scorer()


class InvalidSmilesError(ValueError):
    """A SMILES string RDKit could not parse."""


def mol(smiles: str) -> Chem.Mol:
    """Parse one SMILES string.

    Raises:
        InvalidSmilesError: rather than returning None, which the previous tool
            did — a downstream ``mol.GetNumAtoms()`` then failed with an
            AttributeError that said nothing about which molecule was bad.
    """
    parsed = Chem.MolFromSmiles(str(smiles).strip())
    if parsed is None:
        raise InvalidSmilesError(f"RDKit cannot parse {smiles!r}")
    return parsed


def parse_many(smiles: Sequence[str]) -> tuple[list[Chem.Mol], list[int]]:
    """Parse a list, reporting which entries failed instead of dropping them.

    Returns:
        ``(molecules, failed_indices)``. Real datasets carry a few unparsable
        rows; silently shortening the list misaligns it with the labels, which
        is a scoring bug no metric reveals.
    """
    molecules: list[Chem.Mol] = []
    failed: list[int] = []
    for index, text in enumerate(smiles):
        parsed = Chem.MolFromSmiles(str(text).strip())
        if parsed is None:
            failed.append(index)
        else:
            molecules.append(parsed)
    return molecules, failed


def canonical(smiles: str) -> str:
    """Return the RDKit canonical form, for de-duplicating a compound list."""
    return str(Chem.MolToSmiles(mol(smiles)))


# -- descriptors --------------------------------------------------------


@dataclass(frozen=True)
class Properties:
    """Drug-likeness descriptors for one molecule."""

    smiles: str
    molecular_weight: float
    logp: float
    tpsa: float
    h_bond_donors: int
    h_bond_acceptors: int
    rotatable_bonds: int
    rings: int
    heavy_atoms: int
    qed: float
    sa_score: float | None

    @property
    def lipinski_violations(self) -> int:
        """Rule-of-five violations; 0 or 1 is conventionally acceptable."""
        return sum(
            (
                self.molecular_weight > 500,
                self.logp > 5,
                self.h_bond_donors > 5,
                self.h_bond_acceptors > 10,
            )
        )

    def as_dict(self) -> dict[str, Any]:
        """Flat mapping, ready for a DataFrame row."""
        return {
            "smiles": self.smiles,
            "molecular_weight": self.molecular_weight,
            "logp": self.logp,
            "tpsa": self.tpsa,
            "h_bond_donors": self.h_bond_donors,
            "h_bond_acceptors": self.h_bond_acceptors,
            "rotatable_bonds": self.rotatable_bonds,
            "rings": self.rings,
            "heavy_atoms": self.heavy_atoms,
            "qed": self.qed,
            "sa_score": self.sa_score,
            "lipinski_violations": self.lipinski_violations,
        }


def properties(smiles: str) -> Properties:
    """Compute drug-likeness descriptors for one molecule."""
    parsed = mol(smiles)
    return Properties(
        smiles=Chem.MolToSmiles(parsed),
        molecular_weight=float(Descriptors.MolWt(parsed)),
        logp=float(Crippen.MolLogP(parsed)),
        tpsa=float(Descriptors.TPSA(parsed)),
        h_bond_donors=int(Lipinski.NumHDonors(parsed)),
        h_bond_acceptors=int(Lipinski.NumHAcceptors(parsed)),
        rotatable_bonds=int(Lipinski.NumRotatableBonds(parsed)),
        rings=int(parsed.GetRingInfo().NumRings()),
        heavy_atoms=int(parsed.GetNumHeavyAtoms()),
        qed=float(QED.qed(parsed)),
        sa_score=float(_SASCORER.calculateScore(parsed)) if _SASCORER else None,
    )


# -- fingerprints -------------------------------------------------------


def _generator(radius: int, n_bits: int) -> Any:
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def _to_array(fp: Any) -> np.ndarray:
    """Convert an RDKit bit vector to a dense 0/1 uint8 row."""
    out = np.zeros((fp.GetNumBits(),), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, out)
    return out


def fingerprint(
    smiles: str, *, radius: int = DEFAULT_RADIUS, n_bits: int = DEFAULT_N_BITS
) -> np.ndarray:
    """Return an ECFP fingerprint as a 0/1 uint8 vector.

    ``radius=2`` with 2048 bits is ECFP4, the standard featurisation the
    reference BBBP and ESOL baselines use.
    """
    fp = _generator(radius, n_bits).GetFingerprint(mol(smiles))
    return _to_array(fp)


def fingerprint_matrix(
    smiles: Sequence[str], *, radius: int = DEFAULT_RADIUS, n_bits: int = DEFAULT_N_BITS
) -> tuple[np.ndarray, list[int]]:
    """Featurise a whole dataset at once.

    Returns:
        ``(matrix, kept_indices)`` where ``matrix`` has one row per *parsable*
        molecule and ``kept_indices`` says which input rows those are — so the
        caller can subset its labels the same way instead of assuming alignment.
    """
    generator = _generator(radius, n_bits)
    rows: list[np.ndarray] = []
    kept: list[int] = []
    for index, text in enumerate(smiles):
        parsed = Chem.MolFromSmiles(str(text).strip())
        if parsed is None:
            continue
        rows.append(_to_array(generator.GetFingerprint(parsed)))
        kept.append(index)
    if not rows:
        return np.zeros((0, n_bits), dtype=np.uint8), []
    return np.vstack(rows), kept


def tanimoto(left: str, right: str, *, radius: int = DEFAULT_RADIUS) -> float:
    """Tanimoto similarity between two molecules' ECFP fingerprints."""
    generator = _generator(radius, DEFAULT_N_BITS)
    a = generator.GetFingerprint(mol(left))
    b = generator.GetFingerprint(mol(right))
    return float(DataStructs.TanimotoSimilarity(a, b))


# -- scaffolds ----------------------------------------------------------


def scaffold(smiles: str, *, include_chirality: bool = False) -> str:
    """Return the Bemis-Murcko scaffold SMILES.

    An acyclic molecule has an empty scaffold; that empty string is a real
    group, not a failure, and must stay in its own bucket.
    """
    return str(
        MurckoScaffold.MurckoScaffoldSmiles(mol=mol(smiles), includeChirality=include_chirality)
    )


def scaffold_groups(smiles: Sequence[str]) -> dict[str, list[int]]:
    """Group dataset indices by Bemis-Murcko scaffold."""
    groups: dict[str, list[int]] = {}
    for index, text in enumerate(smiles):
        parsed = Chem.MolFromSmiles(str(text).strip())
        if parsed is None:
            continue
        try:
            key = MurckoScaffold.MurckoScaffoldSmiles(mol=parsed, includeChirality=False)
        except ValueError:  # pragma: no cover - rare RDKit sanitisation edge
            key = ""
        groups.setdefault(key, []).append(index)
    return groups


@dataclass(frozen=True)
class Split:
    """Train/validation/test index sets from one scaffold split."""

    train: tuple[int, ...]
    validation: tuple[int, ...]
    test: tuple[int, ...]

    def __repr__(self) -> str:
        return (
            f"Split(train={len(self.train)}, validation={len(self.validation)}, "
            f"test={len(self.test)})"
        )


def scaffold_split(
    smiles: Sequence[str],
    *,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
) -> Split:
    """Split a dataset by Bemis-Murcko scaffold, largest group first.

    No molecule's scaffold appears on two sides of the split, so a test score
    measures generalisation to unseen chemotypes rather than memorisation of
    analogues. The procedure is deterministic — there is no seed, because
    reporting a scaffold-split metric that moves with a random seed is
    reporting noise.

    Args:
        train_fraction: Share of molecules targeted for training.
        validation_fraction: Share targeted for validation; the remainder is
            test. Pass 0.0 for a plain train/test split.

    Raises:
        ValueError: when the fractions do not leave a test set.
    """
    if train_fraction <= 0 or validation_fraction < 0:
        raise ValueError("train_fraction must be positive and validation_fraction non-negative")
    if train_fraction + validation_fraction >= 1.0:
        raise ValueError(
            "train_fraction + validation_fraction must leave room for a test set "
            f"(got {train_fraction} + {validation_fraction})"
        )

    groups = scaffold_groups(smiles)
    total = sum(len(members) for members in groups.values())
    if total == 0:
        return Split(train=(), validation=(), test=())

    # Largest scaffolds to train, so the rarest chemotypes end up held out —
    # the harder and more honest direction.
    ordered = sorted(groups.values(), key=lambda members: (-len(members), members[0]))

    train_cap = train_fraction * total
    validation_cap = (train_fraction + validation_fraction) * total
    train: list[int] = []
    validation: list[int] = []
    test: list[int] = []
    for members in ordered:
        if len(train) + len(members) <= train_cap:
            train.extend(members)
        elif len(train) + len(validation) + len(members) <= validation_cap:
            validation.extend(members)
        else:
            test.extend(members)

    return Split(
        train=tuple(sorted(train)), validation=tuple(sorted(validation)), test=tuple(sorted(test))
    )


# -- embedding ----------------------------------------------------------


def tsne(features: np.ndarray, *, perplexity: float | None = None, seed: int = 0) -> np.ndarray:
    """Embed a feature matrix into two dimensions.

    Args:
        perplexity: Defaults to a value that is valid for the sample count.
            scikit-learn raises when perplexity >= n_samples, and the previous
            tool passed a hardcoded 30, so every chemical-space plot over fewer
            than 31 molecules died inside the tool call.
    """
    from sklearn.manifold import TSNE

    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"expected a 2-D feature matrix, got shape {matrix.shape}")
    samples = matrix.shape[0]
    if samples < 3:
        raise ValueError(f"t-SNE needs at least 3 samples, got {samples}")

    chosen = perplexity if perplexity is not None else min(30.0, max(2.0, (samples - 1) / 3.0))
    chosen = min(chosen, samples - 1.0)
    model = TSNE(n_components=2, perplexity=chosen, random_state=seed, init="pca")
    return np.asarray(model.fit_transform(matrix))


# -- generation ---------------------------------------------------------


def brics_generate(
    seeds: Sequence[str], *, count: int = 20, seed: int = 0, max_heavy_atoms: int = 50
) -> list[str]:
    """Build new molecules by recombining BRICS fragments of *seeds*.

    Ligand-based generation: fragments come from molecules already known to
    bind, so the output stays in a plausible chemical neighbourhood.

    Returns:
        Up to *count* canonical SMILES, none of them a seed molecule.
    """
    from rdkit.Chem import BRICS

    molecules, _ = parse_many(seeds)
    if not molecules:
        raise ValueError("brics_generate needs at least one parsable seed molecule")

    fragments: set[str] = set()
    for parsed in molecules:
        fragments.update(BRICS.BRICSDecompose(parsed))
    if not fragments:
        raise ValueError("no BRICS fragments could be cut from the seed molecules")

    known = {Chem.MolToSmiles(parsed) for parsed in molecules}
    # BRICSBuild scrambles reagents with the stdlib RNG and takes no seed of
    # its own, so seeding here is the only way to make a generated set
    # reproducible between runs.
    random.seed(seed)
    builder = BRICS.BRICSBuild(
        [Chem.MolFromSmiles(f) for f in sorted(fragments)],
        scrambleReagents=True,
    )

    out: list[str] = []
    seen: set[str] = set()
    # BRICSBuild is an unbounded generator; cap the work, not just the output.
    for attempt, candidate in enumerate(builder):
        if len(out) >= count or attempt >= count * 100:
            break
        try:
            candidate.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(candidate)
        except (ValueError, RuntimeError):
            continue
        if candidate.GetNumHeavyAtoms() > max_heavy_atoms:
            continue
        text = Chem.MolToSmiles(candidate)
        if text in known or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def diverse_subset(smiles: Sequence[str], *, count: int, seed: int = 0) -> list[int]:
    """Pick *count* maximally dissimilar molecules (MaxMin over ECFP4).

    Task 5 asked for a representative selection; taking the first N of a
    ChEMBL dump instead returns a cluster of near-identical analogues.
    """
    from rdkit.SimDivFilters import rdSimDivPickers

    generator = _generator(DEFAULT_RADIUS, DEFAULT_N_BITS)
    fingerprints = []
    kept: list[int] = []
    for index, text in enumerate(smiles):
        parsed = Chem.MolFromSmiles(str(text).strip())
        if parsed is None:
            continue
        fingerprints.append(generator.GetFingerprint(parsed))
        kept.append(index)

    if count <= 0:
        raise ValueError("count must be positive")
    if len(kept) <= count:
        return kept

    picker = rdSimDivPickers.MaxMinPicker()
    picked = picker.LazyBitVectorPick(fingerprints, len(fingerprints), count, seed=seed)
    return sorted(kept[i] for i in picked)


def enrichment_factor(labels: Sequence[int], scores: Sequence[float], *, fraction: float) -> float:
    """Enrichment factor at the top *fraction* of a ranked list."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    ranked = sorted(zip(scores, labels, strict=True), key=lambda pair: -pair[0])
    total = len(ranked)
    actives = sum(1 for _, label in ranked if label)
    if total == 0 or actives == 0:
        raise ValueError("enrichment_factor needs at least one active")
    top_n = max(1, math.ceil(total * fraction))
    hits = sum(1 for _, label in ranked[:top_n] if label)
    return (hits / top_n) / (actives / total)
