"""Homology by alignment, with no queue in the way.

Benchmark task 3 asks which monkeypox protein is most conserved across
orthopoxviruses. Twice it spent its entire hour inside an NCBI BLAST queue
-- 2,580s under v1, 3,216s under v2 -- and returned nothing either time.

The queue was the wrong tool for the question. "How conserved is this
protein across these organisms" names its own subjects: a few dozen
sequences the caller can fetch from UniProt in seconds. Aligning against
them directly needs no third party, cannot be queued behind anyone else's
job, and answers exactly what was asked. BLAST remains the right tool for
searching all of nr, which is a different question.

The aligner is biopython's, with BLASTP's own scoring scheme, so the
identities here and the identities NCBI reports mean the same thing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)

#: Below this, "identity" is two random sequences agreeing by chance.
DEFAULT_MIN_IDENTITY = 0.0

#: Percent of the query an alignment must span to count as a match. A local
#: aligner will always find some short window: two deliberately unrelated
#: sequences in the tests align over 7 residues at 43% identity, which reads
#: as homology and is noise. Coverage is what tells them apart.
DEFAULT_MIN_COVERAGE = 50.0

#: Alignments longer than this are refused rather than run: the aligner is
#: quadratic, and a caller who means to search a whole genome wants BLAST.
MAX_LENGTH = 20_000


@lru_cache(maxsize=1)
def _aligner():  # type: ignore[no-untyped-def]
    """BLASTP's scoring, so these identities mean what NCBI's mean."""
    from Bio import Align

    aligner = Align.PairwiseAligner(scoring="blastp")
    aligner.mode = "local"
    return aligner


@dataclass(frozen=True)
class Alignment:
    """One query aligned against one subject.

    Attributes:
        subject: The subject's name, so a number can be traced back.
        identity: Percent of aligned columns that match.
        coverage: Percent of the *query* the alignment spans. Identity
            without coverage is how a twenty-residue fragment passes for a
            homologue of a whole protein.
        length: Aligned length in residues.
    """

    subject: str
    identity: float
    coverage: float
    length: int


@dataclass(frozen=True)
class Conserved:
    """How well one protein is conserved across a set of organisms.

    Attributes:
        name: The query protein.
        per_organism: The best alignment found in each organism that has one.
        organisms_found: How many organisms had any match at all.
        organisms_searched: How many were looked in.
        mean_identity: Mean identity over the organisms that had a match.
    """

    name: str
    per_organism: dict[str, Alignment] = field(default_factory=dict)
    organisms_found: int = 0
    organisms_searched: int = 0
    mean_identity: float = 0.0

    @property
    def score(self) -> float:
        """Identity weighted by how many organisms carry the protein.

        A protein present in every organism at 80% is more conserved than
        one present in half of them at 95%; ranking on identity alone says
        the opposite, which is the mistake this exists to prevent.
        """
        if not self.organisms_searched:
            return 0.0
        return self.mean_identity * (self.organisms_found / self.organisms_searched)


def _check(sequence: str, label: str) -> str:
    clean = "".join(sequence.split()).upper()
    if not clean:
        raise ValueError(f"the {label} sequence is empty")
    if len(clean) > MAX_LENGTH:
        raise ValueError(
            f"the {label} sequence is {len(clean)} residues; alignment here is "
            f"quadratic. Use biokit.data.blast for anything over {MAX_LENGTH}."
        )
    return clean


def identity(query: str, subject: str) -> float:
    """Percent identity of the best local alignment between two sequences."""
    return align(query, subject, name="subject").identity


def align(query: str, subject: str, *, name: str = "subject") -> Alignment:
    """Align *query* against *subject* and describe the best alignment."""
    left, right = _check(query, "query"), _check(subject, "subject")
    best = _aligner().align(left, right)[0]
    matches = sum(a == b for a, b in zip(*best, strict=False))
    length = len(best[0])
    return Alignment(
        subject=name,
        identity=100.0 * matches / length if length else 0.0,
        coverage=100.0 * length / len(left),
        length=length,
    )


def search(
    query: str,
    subjects: Mapping[str, str],
    *,
    min_identity: float = DEFAULT_MIN_IDENTITY,
    min_coverage: float = 0.0,
) -> list[Alignment]:
    """Align *query* against every subject, best first.

    Args:
        query: The sequence to look for.
        subjects: Name to sequence. Fetch these from UniProt, a proteome
            download, or anywhere else; this function does no I/O.
        min_identity: Drop anything below this percent identity.
        min_coverage: Drop anything spanning less than this percent of the
            query. Identity over a short window is the standard way to
            mistake noise for homology.

    Returns:
        Alignments sorted by identity, highest first.
    """
    hits = [align(query, sequence, name=name) for name, sequence in subjects.items()]
    kept = [hit for hit in hits if hit.identity >= min_identity and hit.coverage >= min_coverage]
    return sorted(kept, key=lambda hit: (-hit.identity, hit.subject))


def conservation(
    proteins: Mapping[str, str],
    proteomes: Mapping[str, Mapping[str, str]],
    *,
    min_identity: float = 30.0,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
) -> dict[str, Conserved]:
    """Rank *proteins* by how well each is conserved across *proteomes*.

    Args:
        proteins: The query proteins, name to sequence.
        proteomes: Organism name to that organism's proteins.
        min_identity: Below this, a match does not count as the protein
            being present.
        min_coverage: And it must span at least this much of the query, or
            a seven-residue coincidence counts as the protein being there.

    Returns:
        One :class:`Conserved` per query protein, keyed by its name. Each
        carries the alignment it used for every organism, so any number in
        the ranking can be traced back to the sequences behind it.
    """
    results: dict[str, Conserved] = {}
    for name, sequence in proteins.items():
        found: dict[str, Alignment] = {}
        for organism, their_proteins in proteomes.items():
            hits = search(
                sequence,
                their_proteins,
                min_identity=min_identity,
                min_coverage=min_coverage,
            )
            if hits:
                found[organism] = hits[0]
        identities = [hit.identity for hit in found.values()]
        results[name] = Conserved(
            name=name,
            per_organism=found,
            organisms_found=len(found),
            organisms_searched=len(proteomes),
            mean_identity=sum(identities) / len(identities) if identities else 0.0,
        )
    return results


__all__ = [
    "DEFAULT_MIN_COVERAGE",
    "DEFAULT_MIN_IDENTITY",
    "MAX_LENGTH",
    "Alignment",
    "Conserved",
    "align",
    "conservation",
    "identity",
    "search",
]
