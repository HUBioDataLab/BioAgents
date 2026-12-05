"""UniProt access: sequences, features and the residues that bind a ligand.

The salvaged tools this replaces passed *file paths* to one another — one tool
wrote a features JSON, the next read it back to find binding sites. That shape
exists only because each step had to be a separate LLM tool call. Here they are
plain functions over plain data, so an agent composes them in one cell.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from biokit._http import HttpClient, Page

if TYPE_CHECKING:
    from pathlib import Path

BASE_URL = "https://rest.uniprot.org"
HOST = "rest.uniprot.org"

#: Feature types that mark a residue as part of a ligand-binding pocket.
#: Task 4 needed exactly this set to pick residues for saturation mutagenesis.
BINDING_FEATURE_TYPES = frozenset({"Binding site", "Active site", "Site"})

#: UniProt refuses a page larger than this.
MAX_PAGE_SIZE = 500


class UniProt:
    """Client for the UniProt REST API."""

    def __init__(self, cache_dir: Path | str | None = None) -> None:
        self.http = HttpClient(allowed_hosts=[HOST], cache_dir=cache_dir, rate_limits={HOST: 0.1})

    def get_entry(self, accession: str) -> dict[str, Any]:
        """Return the full UniProtKB entry for *accession* (e.g. ``P24941``)."""
        data = self.http.get_json(
            f"{BASE_URL}/uniprotkb/{accession.strip().upper()}.json", cache_ttl=604_800
        )
        if not isinstance(data, dict):
            raise TypeError(f"Unexpected UniProt response for {accession}")
        return data

    def get_sequence(self, accession: str) -> str:
        """Return the amino-acid sequence as a plain string."""
        entry = self.get_entry(accession)
        sequence = (entry.get("sequence") or {}).get("value")
        if not sequence:
            raise ValueError(f"UniProt entry {accession} carries no sequence")
        return str(sequence)

    def get_fasta(self, accession: str) -> str:
        """Return the entry in FASTA format."""
        return self.http.get_text(
            f"{BASE_URL}/uniprotkb/{accession.strip().upper()}.fasta", cache_ttl=604_800
        )

    def get_features(
        self, accession: str, *, types: frozenset[str] | None = None
    ) -> list[dict[str, Any]]:
        """Return sequence features, optionally filtered to *types*.

        Each feature is flattened to ``{type, description, start, end, ligand}``
        so callers need not walk UniProt's nested location objects.
        """
        entry = self.get_entry(accession)
        out: list[dict[str, Any]] = []
        for feature in entry.get("features") or []:
            kind = feature.get("type")
            if types is not None and kind not in types:
                continue
            location = feature.get("location") or {}
            start = (location.get("start") or {}).get("value")
            end = (location.get("end") or {}).get("value")
            out.append(
                {
                    "type": kind,
                    "description": feature.get("description") or "",
                    "start": start,
                    "end": end,
                    "ligand": (feature.get("ligand") or {}).get("name"),
                }
            )
        return out

    def binding_positions(self, accession: str) -> list[int]:
        """Return the sorted 1-based residue positions of the binding pocket.

        Covers both single-residue features and ranges.

        Raises:
            ValueError: when the entry declares no binding-site features, so a
                caller cannot silently mutate an arbitrary set of residues.
        """
        positions: set[int] = set()
        for feature in self.get_features(accession, types=BINDING_FEATURE_TYPES):
            start, end = feature["start"], feature["end"]
            if start is None:
                continue
            last = end if end is not None else start
            positions.update(range(int(start), int(last) + 1))
        if not positions:
            raise ValueError(
                f"UniProt {accession} declares no binding-site, active-site or site "
                "features. Pick residues from a structure instead."
            )
        return sorted(positions)

    def search(
        self,
        query: str,
        *,
        reviewed: bool = True,
        organism: str | None = None,
        fields: str | None = None,
        max_records: int = 100,
    ) -> Page:
        """Search UniProtKB, capped at a single page.

        UniProt paginates by an opaque cursor carried in a ``Link`` header, not
        by offset. Rather than pretend to follow it, this reads exactly one page
        and reports ``truncated`` when the page came back full — the caller is
        then told to narrow the query, which is the right move anyway: task 3
        needed *the* reviewed monkeypox proteome, not a walk of all of UniProt.

        Args:
            query: UniProt query syntax, e.g. ``monkeypox AND virus``.
            reviewed: Restrict to Swiss-Prot. Task 3 required this filter.
            organism: Optional organism name added to the query.
            fields: Optional comma-separated column list to narrow the payload.
            max_records: Hard cap on records returned (UniProt allows 500).

        Returns:
            A :class:`Page` whose ``total`` is None — UniProt reports it in a
            header this reader does not surface.
        """
        if max_records <= 0:
            raise ValueError("max_records must be positive")
        size = min(int(max_records), MAX_PAGE_SIZE)

        terms = [query]
        if reviewed:
            terms.append("reviewed:true")
        if organism:
            terms.append(f'organism_name:"{organism}"')
        full_query = " AND ".join(f"({t})" for t in terms)

        params: dict[str, Any] = {"query": full_query, "format": "json", "size": size}
        if fields:
            params["fields"] = fields

        data = self.http.get_json(f"{BASE_URL}/uniprotkb/search", params, cache_ttl=86_400)
        results = list((data or {}).get("results") or [])
        full = len(results) >= size
        return Page(
            records=results,
            total=None,
            truncated=full,
            pages_fetched=1,
            cap_reason=f"max_records={size}" if full else None,
        )
