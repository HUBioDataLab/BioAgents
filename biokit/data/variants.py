"""Known mutations: ClinVar through NCBI E-utilities.

A declared role with no tool behind it is a hole, and ``mutation_db`` was
one. Asked whether five substitutions it had just predicted were already
reported, the benchmark's agent wrote eleven cells of its own HTTP — probing
cBioPortal's study list, guessing at COSMIC, reading ClinVar's esummary
layout a field at a time — and spent 382 seconds on a question this module
answers in one call. That was not the model being careless. There was
nothing here to call.

What ClinVar gives that the rest of biokit does not is **clinical** status:
whether a substitution has been submitted, what significance was assigned,
and how well reviewed that assignment is. :mod:`biokit.data.uniprot` carries
curated mutagenesis and natural-variant annotations, which is a different
record of a different thing; a complete answer usually wants both.

The matching is on **protein change**, not on coordinates. ClinVar reports a
variant against every transcript it affects, so one record carries several
positions for the same substitution — ``R214Q, R154Q, R180Q`` — and a lookup
keyed on a single numbering silently misses the other two. Every one is
indexed, and :func:`reported` says which record matched.

Identification and rate limits follow :mod:`biokit.data.pubmed`: a generic
``tool=biokit``, never an email or any other personal detail, and
``NCBI_API_KEY`` from the environment when it is set.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING, Any

from biokit._http import HttpClient

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from biokit._http import Page

logger = logging.getLogger(__name__)

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
HOST = "eutils.ncbi.nlm.nih.gov"

#: Generic client identifier sent as ``tool``. Never a person, never a mailbox.
TOOL_NAME = "biokit"

RATE_LIMIT_ANONYMOUS = 0.34
RATE_LIMIT_WITH_KEY = 0.11

#: Variation ids per esummary request. One request per batch, never one per
#: variant: a gene with 400 records should cost two requests, not 400.
BATCH_SIZE = 200

DEFAULT_MAX_RECORDS = 500
DEFAULT_PAGE_SIZE = 200
MAX_PAGE_SIZE = 500
DEFAULT_MAX_PAGES = 10

#: ClinVar is revised on a scale of weeks, so a day-old answer is current and
#: a re-run costs nothing.
CACHE_TTL = 86_400.0

#: Three-letter to one-letter, plus the stop and frameshift spellings HGVS
#: uses, so ``p.Arg214Gln`` and ``R214Q`` are recognised as the same change.
THREE_TO_ONE: dict[str, str] = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    "Ter": "*", "Sec": "U", "Pyl": "O",
}  # fmt: skip

#: Clinical-significance filter names mapped to ClinVar Entrez ``[Properties]`` terms.
SIGNIFICANCE_FILTERS: dict[str, str] = {
    "pathogenic": "clinsig pathogenic",
    "likely pathogenic": "clinsig likely pathogenic",
    "uncertain significance": "clinsig vus",
    "vus": "clinsig vus",
    "likely benign": "clinsig likely benign",
    "benign": "clinsig benign",
    "conflicting": "clinsig has conflicts",
}

#: Molecular-consequence filter names mapped to ClinVar Entrez
#: ``[Molecular consequence]`` terms.
CONSEQUENCE_FILTERS: dict[str, str] = {
    "missense": "missense variant",
    "nonsense": "nonsense",
    "frameshift": "frameshift variant",
    "synonymous": "synonymous variant",
    "splice donor": "splice donor variant",
    "splice acceptor": "splice acceptor variant",
    "inframe indel": "inframe indel",
    "inframe deletion": "inframe deletion",
    "inframe insertion": "inframe insertion",
    "intron": "intron variant",
    "3 prime utr": "3 prime UTR variant",
    "5 prime utr": "5 prime UTR variant",
    "non coding transcript": "non-coding transcript variant",
}

_ONE_LETTER_RE = re.compile(r"^([A-Z*])(\d+)([A-Z*=])$")
_THREE_LETTER_RE = re.compile(r"^([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|=)$")


def normalise_change(text: str) -> str:
    """Return *text* as a one-letter protein change, or ``""``.

    ``p.Arg214Gln``, ``Arg214Gln`` and ``R214Q`` are one substitution written
    three ways, and an agent comparing its own predictions against ClinVar
    has them in the third form while ClinVar's titles use the second. A
    string this cannot read returns empty rather than guessing: a wrong
    match here reports a mutation as clinically known when it is not.
    """
    candidate = str(text or "").strip()
    if candidate.lower().startswith("p."):
        candidate = candidate[2:]
    candidate = candidate.strip("()")
    # "(p.Asp145Met)" arrives from ClinVar's own titles, so the prefix has to
    # be taken off after the brackets as well as before them.
    if candidate.lower().startswith("p."):
        candidate = candidate[2:]
    if not candidate:
        return ""

    one = _ONE_LETTER_RE.match(candidate.upper())
    if one:
        return f"{one.group(1)}{int(one.group(2))}{one.group(3)}"

    three = _THREE_LETTER_RE.match(candidate.capitalize() if candidate.isupper() else candidate)
    if not three:
        return ""
    wild = THREE_TO_ONE.get(three.group(1))
    mutant = "=" if three.group(3) == "=" else THREE_TO_ONE.get(three.group(3))
    if not wild or not mutant:
        return ""
    return f"{wild}{int(three.group(2))}{mutant}"


@dataclass(frozen=True)
class Variant:
    """One ClinVar record, reduced to what deciding about a mutation needs.

    Attributes:
        variation_id: ClinVar's numeric id, as a string.
        accession: Stable accession, e.g. ``VCV000012345``.
        title: ClinVar's own HGVS title.
        genes: Every gene symbol the record is filed under.
        protein_changes: One-letter substitutions, one per affected
            transcript. ``R214Q`` and ``R154Q`` in the same tuple are the
            same change counted from two reading frames, not two changes.
        significance: Germline classification, e.g. ``Pathogenic``. Empty
            when ClinVar has only an oncogenicity or clinical-impact call.
        review_status: How well attested the classification is — ``no
            assertion criteria provided`` and ``reviewed by expert panel``
            are both classifications and they are not comparable evidence.
        conditions: Trait names the classification was made against.
        variant_type: ``single nucleotide variant``, ``Deletion``, and so on.
        consequences: Sequence Ontology molecular consequences reported by
            ClinVar, e.g. ``("missense variant",)``.
    """

    variation_id: str
    accession: str = ""
    title: str = ""
    genes: tuple[str, ...] = ()
    protein_changes: tuple[str, ...] = ()
    significance: str = ""
    review_status: str = ""
    conditions: tuple[str, ...] = ()
    variant_type: str = ""
    consequences: tuple[str, ...] = ()

    @property
    def url(self) -> str:
        """Canonical ClinVar URL, derived rather than stored."""
        return f"https://www.ncbi.nlm.nih.gov/clinvar/variation/{self.variation_id}/"

    def render(self) -> str:
        """One line, for putting in front of a model or into a report."""
        changes = ", ".join(self.protein_changes) or self.variant_type or "—"
        verdict = self.significance or "not classified"
        status = f" ({self.review_status})" if self.review_status else ""
        return f"{self.accession or self.variation_id} {changes}: {verdict}{status}"


def _variant_from_summary(record: dict[str, Any]) -> Variant:
    germline = record.get("germline_classification") or {}
    oncogenicity = record.get("oncogenicity_classification") or {}
    # Germline first, then oncogenicity: a somatic-only record would
    # otherwise read as unclassified when ClinVar has in fact classified it.
    classification = germline if germline.get("description") else oncogenicity
    changes = [
        normalise_change(part) for part in str(record.get("protein_change") or "").split(",")
    ]
    return Variant(
        variation_id=str(record.get("uid") or ""),
        accession=str(record.get("accession") or ""),
        title=str(record.get("title") or ""),
        genes=tuple(
            str(gene.get("symbol"))
            for gene in record.get("genes") or []
            if isinstance(gene, dict) and gene.get("symbol")
        ),
        protein_changes=tuple(dict.fromkeys(change for change in changes if change)),
        significance=str(classification.get("description") or ""),
        review_status=str(classification.get("review_status") or ""),
        conditions=tuple(
            str(trait.get("trait_name"))
            for trait in classification.get("trait_set") or []
            if isinstance(trait, dict) and trait.get("trait_name")
        ),
        variant_type=str(record.get("obj_type") or ""),
        consequences=tuple(
            item
            for item in record.get("molecular_consequence_list") or []
            if isinstance(item, str) and item
        ),
    )


def reported(variants: Iterable[Variant], changes: Sequence[str]) -> dict[str, tuple[Variant, ...]]:
    """Which of *changes* appear in *variants*, and in which records.

    Returns an entry for **every** requested change, empty tuple included.
    An absent key would make "not reported" indistinguishable from "not
    asked about", and the whole point of the call is usually the absences.
    """
    index: dict[str, list[Variant]] = {}
    for variant in variants:
        for change in variant.protein_changes:
            index.setdefault(change, []).append(variant)
    return {str(change): tuple(index.get(normalise_change(change), ())) for change in changes}


def _clean_ids(ids: Sequence[str]) -> list[str]:
    seen = {str(value).strip() for value in ids}
    return sorted(value for value in seen if value.isdigit())


def _normalise_filter_key(value: str, *, strip_variant_suffix: bool = False) -> str:
    key = " ".join(str(value or "").strip().lower().replace("_", " ").replace("-", " ").split())
    if strip_variant_suffix and key.endswith(" variant"):
        return key.removesuffix(" variant")
    return key


def _filter_clause(
    values: str | Sequence[str],
    *,
    kind: str,
    field: str,
    mapping: dict[str, str],
    strip_variant_suffix: bool = False,
) -> str:
    items = [values] if isinstance(values, str) else list(values)
    if not items:
        raise ValueError(f"{kind} filter must not be empty")
    terms: list[str] = []
    for raw in items:
        key = _normalise_filter_key(raw, strip_variant_suffix=strip_variant_suffix)
        entrez = mapping.get(key)
        if entrez is None:
            valid = ", ".join(sorted(mapping))
            raise ValueError(f"unknown {kind} filter {raw!r}; expected one of: {valid}")
        terms.append(f'"{entrez}"[{field}]')
    unique = list(dict.fromkeys(terms))
    if len(unique) == 1:
        return unique[0]
    return "(" + " OR ".join(unique) + ")"


class ClinVar:
    """Client for ClinVar over NCBI E-utilities."""

    def __init__(self, cache_dir: Path | str | None = None, *, api_key: str | None = None) -> None:
        """
        Args:
            cache_dir: Where to cache responses. Every read here is
                idempotent, so a re-run is free.
            api_key: Overrides ``NCBI_API_KEY``. With one the request ceiling
                rises from 3/s to 10/s.
        """
        # os.getenv, never a literal. The value travels only as a query
        # parameter, which HttpClient keeps out of its logs and messages.
        self._api_key = api_key or os.getenv("NCBI_API_KEY") or None
        interval = RATE_LIMIT_WITH_KEY if self._api_key else RATE_LIMIT_ANONYMOUS
        self.http = HttpClient(
            allowed_hosts=[HOST], cache_dir=cache_dir, rate_limits={HOST: interval}
        )

    def _identified(self, params: dict[str, str]) -> dict[str, str]:
        params["tool"] = TOOL_NAME
        if self._api_key:
            params["api_key"] = self._api_key
        return params

    def search(
        self,
        query: str,
        *,
        max_records: int = DEFAULT_MAX_RECORDS,
        page_size: int = DEFAULT_PAGE_SIZE,
        max_pages: int = DEFAULT_MAX_PAGES,
    ) -> Page:
        """Search ClinVar and return a capped page of variation ids.

        Args:
            query: Entrez syntax, e.g. ``CDK2[gene]`` or
                ``CDK2[gene] AND "missense variant"[molecular consequence]``.

        Returns:
            A :class:`~biokit._http.Page` of id strings. ``truncated`` means
            narrow the query, not paginate further.

        Raises:
            ValueError: for an empty query or a non-positive cap.
        """
        term = str(query or "").strip()
        if not term:
            raise ValueError("search requires a non-empty query")
        if max_records <= 0:
            raise ValueError("max_records must be positive")
        size = max(1, min(int(page_size), MAX_PAGE_SIZE, int(max_records)))

        def fetch(page_index: int) -> tuple[list[Any], int | None, bool]:
            data = self.http.get_json(
                f"{EUTILS_BASE}/esearch.fcgi",
                self._identified(
                    {
                        "db": "clinvar",
                        "term": term,
                        "retmode": "json",
                        "retmax": str(size),
                        "retstart": str(page_index * size),
                    }
                ),
                cache_ttl=CACHE_TTL,
            )
            result = (data or {}).get("esearchresult") or {}
            ids = [str(value) for value in result.get("idlist") or []]
            try:
                total: int | None = int(str(result.get("count")))
            except (TypeError, ValueError):
                total = None
            fetched = page_index * size + len(ids)
            return ids, total, bool(ids) and total is not None and fetched < total

        return self.http.paginate(fetch, max_records=max_records, max_pages=max_pages)

    def records(self, ids: Sequence[str]) -> list[Variant]:
        """Fetch variant summaries for many variation ids, batched.

        One request per :data:`BATCH_SIZE` ids. Ids ClinVar does not know are
        simply absent from the result.
        """
        variants: list[Variant] = []
        cleaned = _clean_ids(ids)
        for chunk in batched(cleaned, BATCH_SIZE):
            data = self.http.get_json(
                f"{EUTILS_BASE}/esummary.fcgi",
                self._identified({"db": "clinvar", "id": ",".join(chunk), "retmode": "json"}),
                cache_ttl=CACHE_TTL,
            )
            result = (data or {}).get("result") or {}
            # "uids" preserves order; the rest of the object is a lookup
            # table that also holds the "uids" key itself.
            for uid in result.get("uids") or []:
                record = result.get(str(uid))
                if isinstance(record, dict):
                    variants.append(_variant_from_summary(record))
        return variants

    def gene(
        self,
        symbol: str,
        *,
        max_records: int = DEFAULT_MAX_RECORDS,
        significance: str | Sequence[str] | None = None,
        consequence: str | Sequence[str] | None = None,
    ) -> list[Variant]:
        """ClinVar records for *symbol*, optionally filtered server-side.

        The usual entry point: search and summaries in one call, because the
        two are never wanted apart and splitting them is a round trip an
        agent pays for with a whole model turn.

        Large genes such as ``BRCA1`` or ``TP53`` carry tens of thousands of
        ClinVar entries, so an unfiltered call hits ``max_records`` before
        reaching rarer classes such as pathogenic missense variants. Passing
        *significance* and/or *consequence* narrows the Entrez query on the
        server before paging.

        Args:
            symbol: HGNC gene symbol, e.g. ``"BRCA1"``.
            max_records: Cap on variation ids fetched.
            significance: One or more clinical-significance filters from
                :data:`SIGNIFICANCE_FILTERS`, e.g. ``"pathogenic"`` or
                ``("pathogenic", "likely_pathogenic")``.
            consequence: One or more molecular-consequence filters from
                :data:`CONSEQUENCE_FILTERS`, e.g. ``"missense"`` or
                ``("splice_donor", "splice_acceptor")``.

        Raises:
            ValueError: for an empty gene symbol, an empty filter sequence, or
                an unrecognised filter value.
        """
        name = str(symbol or "").strip()
        if not name:
            raise ValueError("gene requires a symbol, e.g. 'CDK2'")
        clauses = [f"{name}[gene]"]
        if significance is not None:
            clauses.append(
                _filter_clause(
                    significance,
                    kind="significance",
                    field="Properties",
                    mapping=SIGNIFICANCE_FILTERS,
                )
            )
        if consequence is not None:
            clauses.append(
                _filter_clause(
                    consequence,
                    kind="consequence",
                    field="Molecular consequence",
                    mapping=CONSEQUENCE_FILTERS,
                    strip_variant_suffix=True,
                )
            )
        query = " AND ".join(clauses)
        page = self.search(query, max_records=max_records)
        if page.truncated:
            logger.info("ClinVar %s: %s", name, page.summary())
        return self.records([str(value) for value in page.records])


__all__ = [
    "BATCH_SIZE",
    "CACHE_TTL",
    "CONSEQUENCE_FILTERS",
    "DEFAULT_MAX_RECORDS",
    "HOST",
    "MAX_PAGE_SIZE",
    "RATE_LIMIT_ANONYMOUS",
    "RATE_LIMIT_WITH_KEY",
    "SIGNIFICANCE_FILTERS",
    "THREE_TO_ONE",
    "ClinVar",
    "Variant",
    "normalise_change",
    "reported",
]
