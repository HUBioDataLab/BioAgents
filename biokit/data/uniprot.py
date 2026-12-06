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

#: The stream endpoint returns a whole result set in one response, with no
#: cursor to follow and no queue to wait in. Every reviewed orthopoxvirus
#: protein -- the subject set task 3 spent 2,746s failing to get out of
#: NCBI BLAST -- is 1,213 sequences and 489 KB through it.
STREAM_URL = f"{BASE_URL}/uniprotkb/stream"


def _parse_fasta(text: str) -> dict[str, str]:
    """Accession to sequence, from UniProt's ``sp|ACC|NAME`` headers."""
    sequences: dict[str, str] = {}
    accession = ""
    residues: list[str] = []

    def keep() -> None:
        joined = "".join(residues)
        if accession and joined:
            sequences[accession] = joined

    for line in text.splitlines():
        if line.startswith(">"):
            keep()
            parts = line[1:].split("|")
            # `sp|P01136|VGF_VACCW ...`, and anything else is its first word.
            accession = parts[1].strip() if len(parts) >= 3 else line[1:].split()[0]
            residues = []
            continue
        residues.append(line.strip())
    keep()
    return sequences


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

    def sequences(self, query: str, *, reviewed: bool = True) -> dict[str, str]:
        """Every sequence matching *query*, as accession to residues.

        The subject set for a homology search, in one request. `search`
        reads a single page by design, which is right for "show me some
        entries" and useless for "align against all of them"; this streams
        the lot instead, and the result drops straight into
        :func:`biokit.homology.search`.

        Args:
            query: UniProt query syntax, e.g. ``taxonomy_id:10242`` for the
                orthopoxviruses or ``organism_id:9606 AND keyword:KW-0418``.
            reviewed: Restrict to Swiss-Prot. Off returns TrEMBL too, which
                for a large taxon can be hundreds of megabytes.

        Returns:
            Accession to sequence. A header whose residues did not come
            through is left out rather than returned empty.
        """
        wanted = str(query).strip()
        if not wanted:
            raise ValueError("sequences() needs a query; pass UniProt query syntax")
        if reviewed:
            wanted = f"({wanted}) AND (reviewed:true)"
        text = self.http.get_text(
            STREAM_URL, {"query": wanted, "format": "fasta"}, cache_ttl=86_400
        )
        return _parse_fasta(text)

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
