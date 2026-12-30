"""Knowledge-graph entity cards for the run view.

The browser shows CROssBAR CURIEs as chips. Clicking one asks this router for
a card: the node's name, synonyms and key properties from CROssBAR, and a short
description from the entity's own source database (UniProt function, NCBI Gene
summary, GO / MONDO / HPO definition from OLS).

The CROssBAR key stays on the host, as it does for the sandbox proxy, and every
upstream call goes through biokit's ``HttpClient`` with an explicit host
allowlist. Cards are cached in memory, so reopening one costs nothing.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import threading
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from biokit._http import HttpClient, HttpError
from biokit.data.crossbar import DEFAULT_BASE_URL, Crossbar

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

logger = logging.getLogger(__name__)

#: CURIE prefix -> the CROssBAR label ``get_node`` needs for it.
PREFIX_LABELS = {
    "uniprot": "Protein",
    "ncbigene": "Gene",
    "drugbank": "Drug",
    "chembl": "SmallMolecule",
    "mondo": "Disease",
    "reactome": "Pathway",
    "kegg.pathway": "Pathway",
    "go": "GOTerm",
    "hp": "Phenotype",
    "meddra": "SideEffect",
    "eccode": "EcNumber",
    "interpro": "ProteinDomain",
    "ncbitaxon": "OrganismTaxon",
}
#: The same local-ID rule render.js applies before it links anything.
LOCAL_ID = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9-])?$")

NAME_KEYS = ("name", "primary_protein_name", "gene_symbol", "organism_name")
SYNONYM_KEYS = ("protein_names", "gene_names", "synonyms")
#: Shown first when present; the rest follow alphabetically.
PRIORITY_FACTS = ("groups", "atc_codes", "organism", "organism_id", "length", "mass", "type")
#: Too long or too internal to be worth a line on a card.
HIDDEN_FACTS = frozenset(
    {"id", "sequence", "inchi", "smiles", "xref_proteomes", "general_references"}
    | {"child_list", "parent_list", "ensembl_transcript_ids"}
)
MAX_SYNONYMS = 8
MAX_FACTS = 10
MAX_LIST_ITEMS = 6
MAX_FACT_CHARS = 160
MAX_DESCRIPTION_CHARS = 1200
CACHE_SIZE = 512
DESCRIPTION_TTL = 7 * 86_400.0

UNIPROT_HOST = "rest.uniprot.org"
NCBI_HOST = "eutils.ncbi.nlm.nih.gov"
OLS_HOST = "www.ebi.ac.uk"
UNIPROT_URL = f"https://{UNIPROT_HOST}/uniprotkb/{{accession}}.json"
NCBI_SUMMARY_URL = f"https://{NCBI_HOST}/entrez/eutils/esummary.fcgi"
OLS_TERMS_URL = f"https://{OLS_HOST}/ols4/api/ontologies/{{ontology}}/terms"
#: CURIE prefix -> (OLS ontology, OBO id prefix).
OLS_ONTOLOGIES = {"go": ("go", "GO"), "mondo": ("mondo", "MONDO"), "hp": ("hp", "HP")}


def parse_curie(raw: str) -> tuple[str, str] | None:
    """``(prefix, local)`` for a CURIE CROssBAR can look up, else ``None``."""
    prefix, sep, local = raw.strip().partition(":")
    prefix = prefix.lower()
    if not sep or prefix not in PREFIX_LABELS or not LOCAL_ID.match(local):
        return None
    return prefix, local


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _fact_value(value: Any) -> str | None:
    """A property as one short line, or ``None`` when it has nothing to show."""
    if isinstance(value, bool | int | float):
        return str(value)
    if isinstance(value, str):
        return _clip(value.strip(), MAX_FACT_CHARS) or None
    if isinstance(value, list):
        items = [str(item) for item in value if isinstance(item, str | int | float)]
        if not items:
            return None
        shown = ", ".join(items[:MAX_LIST_ITEMS])
        extra = f" (+{len(items) - MAX_LIST_ITEMS})" if len(items) > MAX_LIST_ITEMS else ""
        return _clip(shown + extra, MAX_FACT_CHARS)
    return None


def _name(props: Mapping[str, Any]) -> str:
    for key in NAME_KEYS:
        value = props.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _synonyms(props: Mapping[str, Any], name: str) -> list[str]:
    seen: list[str] = []
    for key in SYNONYM_KEYS:
        values = props.get(key)
        for value in values if isinstance(values, list) else []:
            text = str(value).strip()
            if text and text != name and text not in seen:
                seen.append(text)
    return seen[:MAX_SYNONYMS]


def _facts(props: Mapping[str, Any]) -> list[list[str]]:
    skip = HIDDEN_FACTS | set(NAME_KEYS) | set(SYNONYM_KEYS)
    ordered = [k for k in PRIORITY_FACTS if k in props]
    ordered += sorted(k for k in props if k not in ordered and k not in skip)
    facts = [[key, shown] for key in ordered if (shown := _fact_value(props[key])) is not None]
    return facts[:MAX_FACTS]


def build_card(curie: str, node: Mapping[str, Any]) -> dict[str, Any]:
    """The card for one CROssBAR node: name, labels, synonyms and key facts."""
    props = node.get("properties") or {}
    name = _name(props)
    return {
        "id": curie,
        "labels": [str(label) for label in node.get("labels") or []],
        "name": name,
        "synonyms": _synonyms(props, name),
        "facts": _facts(props),
        "description": None,
        "description_source": None,
    }


def _uniprot_function(http: HttpClient, accession: str) -> str | None:
    data = http.get_json(
        UNIPROT_URL.format(accession=accession),
        params={"fields": "cc_function"},
        cache_ttl=DESCRIPTION_TTL,
    )
    comments = data.get("comments") if isinstance(data, dict) else None
    for comment in comments or []:
        texts = comment.get("texts") or []
        if comment.get("commentType") == "FUNCTION" and texts:
            return str(texts[0].get("value") or "") or None
    return None


def _ncbi_gene_summary(http: HttpClient, gene_id: str) -> str | None:
    data = http.get_json(
        NCBI_SUMMARY_URL,
        params={"db": "gene", "id": gene_id, "retmode": "json"},
        cache_ttl=DESCRIPTION_TTL,
    )
    result = data.get("result") if isinstance(data, dict) else None
    entry = result.get(gene_id) if isinstance(result, dict) else None
    summary = entry.get("summary") if isinstance(entry, dict) else None
    return (str(summary).strip() or None) if summary else None


def _ols_definition(http: HttpClient, prefix: str, local: str) -> str | None:
    ontology, obo = OLS_ONTOLOGIES[prefix]
    data = http.get_json(
        OLS_TERMS_URL.format(ontology=ontology),
        params={"obo_id": f"{obo}:{local}"},
        cache_ttl=DESCRIPTION_TTL,
    )
    embedded = data.get("_embedded") if isinstance(data, dict) else None
    terms = embedded.get("terms") if isinstance(embedded, dict) else None
    description = terms[0].get("description") if terms else None
    if isinstance(description, list):
        description = description[0] if description else None
    return (str(description).strip() or None) if description else None


#: prefix -> (source shown on the card, fetcher).
DESCRIBERS: dict[str, tuple[str, Callable[[HttpClient, str, str], str | None]]] = {
    "uniprot": ("UniProt", lambda http, _p, local: _uniprot_function(http, local)),
    "ncbigene": ("NCBI Gene", lambda http, _p, local: _ncbi_gene_summary(http, local)),
    "go": ("Gene Ontology", _ols_definition),
    "mondo": ("MONDO", _ols_definition),
    "hp": ("HPO", _ols_definition),
}


class EntityCards:
    """Builds and caches entity cards; safe to call from worker threads."""

    def __init__(self, crossbar: Crossbar | None, http: HttpClient) -> None:
        self.crossbar = crossbar
        self.http = http
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> EntityCards:
        """Cards backed by ``CROSSBAR_API_KEY``; without it every lookup says so."""
        key = (os.getenv("CROSSBAR_API_KEY") or "").strip()
        base_url = (os.getenv("CROSSBAR_BASE_URL") or "").strip() or DEFAULT_BASE_URL
        crossbar = Crossbar(api_key=key, base_url=base_url) if key else None
        http = HttpClient(allowed_hosts=[UNIPROT_HOST, NCBI_HOST, OLS_HOST])
        return cls(crossbar, http)

    def card(self, raw: str) -> tuple[int, dict[str, Any]]:
        """``(status, payload)`` for the CURIE *raw*."""
        parsed = parse_curie(raw)
        if parsed is None:
            return 400, {"error": "not a CROssBAR id"}
        curie = f"{parsed[0]}:{parsed[1]}"
        with self._lock:
            if curie in self._cache:
                self._cache.move_to_end(curie)
                return 200, self._cache[curie]
        if self.crossbar is None:
            return 503, {"error": "CROssBAR is not configured on this server"}
        try:
            node = self.crossbar.get_node(PREFIX_LABELS[parsed[0]], curie)
        except HttpError as exc:
            logger.warning("CROssBAR lookup for %s failed: status=%s", curie, exc.status)
            return 502, {"error": "CROssBAR lookup failed"}
        if node is None:
            return 404, {"error": "not in CROssBAR"}
        payload = build_card(curie, node)
        payload.update(self._describe(*parsed))
        self._remember(curie, payload)
        return 200, payload

    def _describe(self, prefix: str, local: str) -> dict[str, str | None]:
        """The source database's own description, or nothing when it has none or fails."""
        describer = DESCRIBERS.get(prefix)
        if describer is None:
            return {}
        source, fetch = describer
        try:
            text = fetch(self.http, prefix, local)
        except (HttpError, TypeError, ValueError, AttributeError) as exc:
            # A card without a description is still a card; the node data
            # came from CROssBAR and is shown either way.
            logger.warning("description for %s:%s unavailable: %s", prefix, local, exc)
            return {}
        if not text:
            return {}
        return {
            "description": _clip(text, MAX_DESCRIPTION_CHARS),
            "description_source": source,
        }

    def _remember(self, curie: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._cache[curie] = payload
            self._cache.move_to_end(curie)
            while len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)


def build_kg_router(cards: EntityCards | None = None) -> APIRouter:
    """``GET /api/kg/entity?id=<curie>``; cards come from the environment unless given."""
    router = APIRouter()
    holder: list[EntityCards] = [cards] if cards is not None else []

    def source() -> EntityCards:
        # Built on first use, not at import: the server loads .env first.
        if not holder:
            holder.append(EntityCards.from_env())
        return holder[0]

    @router.get("/api/kg/entity")
    async def kg_entity(curie: str = Query(alias="id", max_length=200)) -> JSONResponse:
        status, payload = await asyncio.to_thread(source().card, curie)
        return JSONResponse(payload, status_code=status)

    return router


__all__ = ["DESCRIBERS", "PREFIX_LABELS", "EntityCards", "build_card", "build_kg_router"]
