"""Offline unit and concurrency tests for the CROssBAR v2 knowledge graph client."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any

import pytest

from biokit._http import HttpError
from biokit.data.crossbar import (
    _GATE,
    DEFAULT_BASE_URL,
    DEFAULT_CYPHER_LIMIT,
    DEFAULT_HOST,
    DEFAULT_NEIGHBORS_LIMIT,
    DEFAULT_SEARCH_LIMIT,
    MAX_CONCURRENT_REQUESTS,
    MAX_ROWS,
    READ_CACHE_TTL,
    SCHEMA_CACHE_TTL,
    SEARCH_LABEL_ALIASES,
    Crossbar,
    CypherResult,
    _error_detail,
    _format_label_detail,
    _format_schema_summary,
    _validate_base_url,
    _validate_curie,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path


class FakeHttp:
    """Scripted stand-in for ``HttpClient`` recording every call without touching sockets."""

    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def _next(self, entry: dict[str, Any]) -> Any:
        self.calls.append(entry)
        if not self.responses:
            raise AssertionError(f"Unscripted HTTP call: {entry}")
        item = self.responses.pop(0)
        if callable(item):
            return item(entry)
        if isinstance(item, Exception):
            raise item
        return item

    def get_json(
        self,
        url: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float = 60.0,
        budget: float = 180.0,
        cache_ttl: float | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        return self._next(
            {
                "method": "GET",
                "url": url,
                "params": dict(params) if params is not None else None,
                "timeout": timeout,
                "budget": budget,
                "cache_ttl": cache_ttl,
                "headers": dict(headers) if headers is not None else None,
            }
        )

    def post_json(
        self,
        url: str,
        json_body: Any = None,
        *,
        timeout: float = 60.0,
        budget: float = 180.0,
        headers: Mapping[str, str] | None = None,
        idempotent: bool = False,
    ) -> Any:
        return self._next(
            {
                "method": "POST",
                "url": url,
                "json_body": json_body,
                "timeout": timeout,
                "budget": budget,
                "headers": dict(headers) if headers is not None else None,
                "idempotent": idempotent,
            }
        )


@pytest.fixture(autouse=True)
def reset_gate(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    """Keep shared limiters isolated and instant across tests."""
    _GATE.reset()
    waits: list[int] = []
    monkeypatch.setattr(_GATE.limiter, "wait", lambda: waits.append(1))
    yield waits
    _GATE.reset()


def _client(
    *responses: Any, api_key: str | None = "cb_test_secret_key"
) -> tuple[Crossbar, FakeHttp]:
    http = FakeHttp(*responses)
    cb = Crossbar(api_key=api_key, http=http)  # type: ignore[arg-type]  # test double
    return cb, http


# -- constructor, URL policy & repr -----------------------------------------


def test_constructor_reads_env_defaults_and_hides_secret_in_repr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CROSSBAR_API_KEY", "  cb_env_secret  ")
    monkeypatch.setenv("CROSSBAR_BASE_URL", "https://api.hubiodatalab.com/v1/kg/")

    cb = Crossbar(tmp_path)

    assert cb.base_url == "https://api.hubiodatalab.com/v1/kg"
    assert cb.http.allowed_hosts == frozenset({"api.hubiodatalab.com"})
    assert cb.http.cache_dir == tmp_path
    assert "cb_env_secret" not in repr(cb)
    assert "authenticated=True" in repr(cb)
    assert cb.base_url in repr(cb)


def test_constructor_uses_default_base_url_and_handles_missing_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CROSSBAR_API_KEY", raising=False)
    monkeypatch.delenv("CROSSBAR_BASE_URL", raising=False)

    cb = Crossbar()

    assert cb.base_url == DEFAULT_BASE_URL
    assert cb.http.allowed_hosts == frozenset({DEFAULT_HOST})
    assert "authenticated=False" in repr(cb)


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://crossbarv2.hubiodatalab.com/v1/kg",
        "https://crossbarv2.hubiodatalab.com:8443/v1/kg",
        "https://user:pass@crossbarv2.hubiodatalab.com/v1/kg",
        "https://evil.example.com/v1/kg",
        "https://not-hubiodatalab.com/v1/kg",
        "not-a-url",
    ],
)
def test_validate_base_url_rejects_unapproved_targets(bad_url: str) -> None:
    with pytest.raises(ValueError, match="Refusing CROssBAR base_url"):
        _validate_base_url(bad_url)


def test_validate_base_url_accepts_approved_subdomain_and_strips_slash() -> None:
    cleaned, host = _validate_base_url("  https://crossbar.hubiodatalab.com/api/v1/kg/  ")
    assert cleaned == "https://crossbar.hubiodatalab.com/api/v1/kg"
    assert host == "crossbar.hubiodatalab.com"
    cleaned_443, host_443 = _validate_base_url("https://crossbarv2.hubiodatalab.com:443/v1/kg")
    assert cleaned_443 == "https://crossbarv2.hubiodatalab.com:443/v1/kg"
    assert host_443 == DEFAULT_HOST
    with pytest.raises(ValueError, match="Refusing CROssBAR base_url"):
        _validate_base_url("   ")


# -- info, auth & error redaction -------------------------------------------


def test_info_works_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CROSSBAR_API_KEY", raising=False)
    cb, http = _client({"enabled": True, "max_rows": 500}, api_key=None)

    result = cb.info()

    assert result == {"enabled": True, "max_rows": 500}
    assert http.calls == [
        {
            "method": "GET",
            "url": f"{DEFAULT_BASE_URL}/info",
            "params": None,
            "timeout": 60.0,
            "budget": 180.0,
            "cache_ttl": None,
            "headers": None,
        }
    ]


def test_authenticated_calls_fail_loudly_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CROSSBAR_API_KEY", raising=False)
    cb, http = _client(api_key=None)

    with pytest.raises(ValueError, match="CROSSBAR_API_KEY is not set"):
        cb.schema()
    with pytest.raises(ValueError, match="CROSSBAR_API_KEY is not set"):
        cb.search_entities("imatinib")
    with pytest.raises(ValueError, match="CROSSBAR_API_KEY is not set"):
        cb.get_node("Protein", "uniprot:P00519")
    with pytest.raises(ValueError, match="CROSSBAR_API_KEY is not set"):
        cb.neighbors("Protein", "uniprot:P00519")
    with pytest.raises(ValueError, match="CROSSBAR_API_KEY is not set"):
        cb.cypher("MATCH (n) RETURN n.id")

    assert http.calls == []


def test_401_and_generic_http_errors_redact_api_key() -> None:
    secret = "cb_super_secret_token_123"
    cb, _ = _client(
        HttpError(f"401 from url: echoed {secret}", status=401, transient=False),
        HttpError(f"500 from url: echoed {secret}", status=500, transient=True),
        api_key=secret,
    )

    with pytest.raises(HttpError, match="401 Unauthorized") as exc_401:
        cb.schema()
    assert exc_401.value.status == 401
    assert exc_401.value.transient is False
    assert secret not in str(exc_401.value)
    assert "[REDACTED]" in str(exc_401.value)

    with pytest.raises(HttpError, match=r"\[REDACTED\]") as exc_500:
        cb.schema()
    assert exc_500.value.status == 500
    assert exc_500.value.transient is True
    assert secret not in str(exc_500.value)


def test_unexpected_non_dict_response_raises_type_error() -> None:
    cb, _ = _client(["not", "a", "dict"])
    with pytest.raises(TypeError, match="Unexpected CROssBAR /info response"):
        cb.info()


# -- schema & schema_summary ------------------------------------------------


SAMPLE_SCHEMA: dict[str, Any] = {
    "node_types": [
        {
            "label": "Protein",
            "search_property": "primary_protein_name",
            "properties": [
                {"name": "id", "type": "STRING"},
                {"name": "primary_protein_name", "type": "STRING"},
                {"name": "esm2_embedding", "type": "LIST"},
                {"name": ""},
            ],
        },
        {
            "label": "Drug",
            "search_property": None,
            "properties": [{"name": f"d{i}", "type": "STRING"} for i in range(8)],
        },
        {"label": "SmallMolecule", "search_property": "name", "properties": []},
        {"label": "Reaction", "properties": [{"name": "id"}]},
        {"label": "   ", "properties": []},
    ],
    "relationships": [
        {"source": "Drug", "type": "Drug_targets_protein", "target": "Protein"},
        {"source": "SmallMolecule", "type": "Drug_targets_protein", "target": "Protein"},
        {"source": "Protein", "type": "Protein_interacts_with_protein", "target": "Protein"},
        {"source": "Drug", "type": "", "target": "Protein"},
        {"source": "Gene", "type": "Gene_encodes_protein", "target": "Protein"},
    ],
    "relationship_types": [
        {"type": "Drug_targets_protein", "properties": [{"name": "pchembl", "type": "FLOAT"}]},
        {"type": "Gene_encodes_protein", "properties": []},
    ],
    "vector_indexes": [
        {
            "index_name": "Esm2Embeddings",
            "label": "Protein",
            "property": "esm2_embedding",
            "dimensions": 1280,
        }
    ],
    "notes": ["Use CURIEs like uniprot:P00519."],
}


def test_schema_summary_lists_every_property_and_relationship_type() -> None:
    cb, http = _client(SAMPLE_SCHEMA)

    text = cb.schema_summary()

    assert http.calls[0]["url"] == f"{DEFAULT_BASE_URL}/schema"
    assert http.calls[0]["cache_ttl"] == SCHEMA_CACHE_TTL
    assert http.calls[0]["headers"] == {
        "Authorization": "Bearer cb_test_secret_key",
        "Accept": "application/json",
    }
    assert text == (
        "Node labels (every node has a CURIE `id`; * = findable with search_entities):\n"
        "  Protein *: primary_protein_name\n"
        "  Drug *(via SmallMolecule): d0, d1, d2, d3, d4, d5, d6, d7\n"
        "  SmallMolecule *: (id only)\n"
        "  Reaction: (id only)\n\n"
        "Relationship types (3):\n"
        "  Drug_targets_protein, Gene_encodes_protein, Protein_interacts_with_protein\n\n"
        "Notes:\n"
        "  - Use CURIEs like uniprot:P00519.\n\n"
        "schema_summary('<Label>') shows one label's property types, its relationships "
        "with endpoints and edge properties, and its vector indexes."
    )


def test_schema_summary_wraps_relationship_names_without_splitting_them() -> None:
    rels = [{"source": "A", "type": f"Type_{i:02d}_" + "x" * 30, "target": "B"} for i in range(5)]

    text = _format_schema_summary({"relationships": rels})

    lines = text.splitlines()
    assert lines[0] == "Relationship types (5):"
    assert all(len(line) <= 100 for line in lines[1:-2])
    assert lines[1].startswith("  Type_00_")
    assert lines[2].startswith("  Type_02_")
    assert "Type_04_" + "x" * 30 in text


def test_schema_summary_label_detail_shows_types_edges_and_vectors() -> None:
    cb, _ = _client(SAMPLE_SCHEMA)

    text = cb.schema_summary(" Protein ")

    assert text == (
        "Protein (search_entities(label='Protein') matches on primary_protein_name)\n"
        "Properties: id: STRING, primary_protein_name: STRING, esm2_embedding: LIST\n"
        "Relationships {edge properties}:\n"
        "  (:Drug)-[:Drug_targets_protein]->(:Protein)  {pchembl: FLOAT}\n"
        "  (:SmallMolecule)-[:Drug_targets_protein]->(:Protein)  {pchembl: FLOAT}\n"
        "  (:Protein)-[:Protein_interacts_with_protein]->(:Protein)\n"
        "  (:Gene)-[:Gene_encodes_protein]->(:Protein)\n"
        "Vector index: Esm2Embeddings (esm2_embedding, 1280d)"
    )


def test_schema_summary_label_detail_explains_alias_and_unsearchable_labels() -> None:
    drug = _format_label_detail(SAMPLE_SCHEMA, "Drug")
    reaction = _format_label_detail(SAMPLE_SCHEMA, "Reaction")

    assert drug.splitlines()[0] == (
        "Drug (search_entities(label='Drug') searches the SmallMolecule index)"
    )
    assert "  (:Drug)-[:Drug_targets_protein]->(:Protein)  {pchembl: FLOAT}" in drug
    assert reaction == (
        "Reaction (not full-text searchable; reach it through relationships or Cypher)\n"
        "Properties: id: ?\n"
        "Relationships: none"
    )


def test_schema_summary_label_detail_rejects_unknown_or_blank_labels() -> None:
    cb, _ = _client(SAMPLE_SCHEMA, SAMPLE_SCHEMA)

    with pytest.raises(ValueError, match=r"Unknown CROssBAR label 'Dug'; known labels: *, Drug"):
        cb.schema_summary("Dug")
    with pytest.raises(ValueError, match="label must not be empty"):
        cb.schema_summary("  ")


def test_label_detail_tolerates_missing_relationship_type_table() -> None:
    schema = {**SAMPLE_SCHEMA, "relationship_types": None}

    text = _format_label_detail(schema, "Drug")

    assert "  (:Drug)-[:Drug_targets_protein]->(:Protein)\n" in text + "\n"
    assert "pchembl" not in text


def test_format_schema_summary_handles_empty_or_invalid_sections() -> None:
    assert _format_schema_summary({}) == ""
    assert (
        _format_schema_summary(
            {"node_types": "bad", "relationships": [], "vector_indexes": None, "notes": []}
        )
        == ""
    )


def test_schema_rejects_non_dict_response() -> None:
    cb, _ = _client(["not-a-dict"])
    with pytest.raises(TypeError, match="Unexpected CROssBAR /schema response"):
        cb.schema()


# -- search_entities --------------------------------------------------------


def test_search_entities_returns_page_and_detects_truncation() -> None:
    hits = [
        {"id": "drugbank:DB00619", "label": "SmallMolecule", "name": "Imatinib", "score": 5.9},
        {"id": "chembl:CHEMBL941", "label": "SmallMolecule", "name": "Imatinib", "score": 5.1},
    ]
    cb, http = _client(
        {"query": "imatinib", "hits": hits},
        {"query": "imatinib", "hits": hits[:1]},
    )

    page_full = cb.search_entities("  imatinib  ", label="SmallMolecule", limit=2)
    page_partial = cb.search_entities("imatinib")

    assert list(page_full) == hits
    assert page_full.truncated is True
    assert page_full.cap_reason == "limit=2"
    assert page_full.pages_fetched == 1
    assert http.calls[0]["url"] == f"{DEFAULT_BASE_URL}/entities/search"
    assert http.calls[0]["params"] == {"q": "imatinib", "limit": 2, "label": "SmallMolecule"}
    assert http.calls[0]["cache_ttl"] == READ_CACHE_TTL
    assert http.calls[0]["headers"] == {
        "Authorization": "Bearer cb_test_secret_key",
        "Accept": "application/json",
    }

    assert len(page_partial) == 1
    assert page_partial.truncated is False
    assert page_partial.cap_reason is None
    assert http.calls[1]["params"] == {"q": "imatinib", "limit": DEFAULT_SEARCH_LIMIT}


def test_cypher_default_limit_is_the_server_maximum() -> None:
    assert DEFAULT_CYPHER_LIMIT == MAX_ROWS == 500


def test_search_label_aliases_route_unindexed_labels_to_small_molecule() -> None:
    assert SEARCH_LABEL_ALIASES == {"Drug": "SmallMolecule", "Compound": "SmallMolecule"}


def test_search_entities_drug_label_searches_small_molecule_and_filters_hits() -> None:
    drug = {"id": "drugbank:DB00619", "labels": ["Drug", "SmallMolecule"], "name": "Imatinib"}
    compound = {"id": "chembl:CHEMBL941", "labels": ["Compound", "SmallMolecule"], "name": "x"}
    unlabeled = {"id": "chembl:CHEMBL1", "name": "y"}
    cb, http = _client({"hits": [compound, drug, unlabeled]})

    page = cb.search_entities("imatinib", label=" Drug ", limit=3)

    assert http.calls[0]["params"] == {"q": "imatinib", "limit": 15, "label": "SmallMolecule"}
    assert page.records == [drug]
    assert page.truncated is False
    assert page.cap_reason is None


def test_search_entities_alias_trims_to_limit_and_flags_truncation() -> None:
    drugs = [{"id": f"drugbank:DB{i:05d}", "labels": ["Drug"]} for i in range(3)]
    cb, http = _client({"hits": drugs}, {"hits": drugs[:2]})

    trimmed = cb.search_entities("kinase", label="Drug", limit=2)
    exact = cb.search_entities("kinase", label="Drug", limit=2)

    assert http.calls[0]["params"]["limit"] == 10
    assert trimmed.records == drugs[:2]
    assert trimmed.truncated is True
    assert trimmed.cap_reason == "limit=2"
    assert exact.records == drugs[:2]
    assert exact.truncated is False


def test_search_entities_alias_flags_truncation_when_server_page_is_full() -> None:
    compounds = [{"id": f"chembl:C{i}", "labels": ["Compound"]} for i in range(5)]
    cb, http = _client({"hits": compounds})

    page = cb.search_entities("x", label="Drug", limit=1)

    assert http.calls[0]["params"]["limit"] == 5
    assert page.records == []
    assert page.truncated is True


def test_search_entities_alias_overfetch_is_capped_at_max_rows() -> None:
    cb, http = _client({"hits": []})

    cb.search_entities("x", label="Compound", limit=MAX_ROWS)

    assert http.calls[0]["params"]["limit"] == MAX_ROWS


def test_search_entities_limit_boundaries_and_non_dict() -> None:
    cb, http = _client({"hits": None}, {"hits": []}, ["bad"])
    assert list(cb.search_entities("tp53", limit=1)) == []
    assert http.calls[0]["params"]["limit"] == 1
    assert list(cb.search_entities("tp53", limit=MAX_ROWS)) == []
    assert http.calls[1]["params"]["limit"] == MAX_ROWS
    with pytest.raises(TypeError, match="Unexpected CROssBAR /entities/search response"):
        cb.search_entities("tp53")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"query": "   "}, "query must not be empty"),
        ({"query": "tp53", "label": "  "}, "label must not be empty"),
        ({"query": "tp53", "limit": 0}, f"limit must be between 1 and {MAX_ROWS}"),
        ({"query": "tp53", "limit": MAX_ROWS + 1}, f"limit must be between 1 and {MAX_ROWS}"),
        ({"query": "tp53", "limit": True}, f"limit must be between 1 and {MAX_ROWS}"),
    ],
)
def test_search_entities_validates_inputs(kwargs: dict[str, Any], match: str) -> None:
    cb, http = _client()
    with pytest.raises(ValueError, match=match):
        cb.search_entities(**kwargs)
    assert http.calls == []


# -- get_node & CURIE validation --------------------------------------------


def test_get_node_returns_node_or_none_on_404_and_propagates_other_errors() -> None:
    node = {"id": "uniprot:P00519", "labels": ["Protein"], "properties": {"length": 1130}}
    cb, http = _client(
        node,
        HttpError("404 not found", status=404, transient=False),
        HttpError("502 bad gateway", status=502, transient=True),
    )

    assert cb.get_node("Protein", "uniprot:P00519") == node
    assert http.calls[0]["url"] == f"{DEFAULT_BASE_URL}/node"
    assert http.calls[0]["params"] == {"label": "Protein", "id": "uniprot:P00519"}
    assert http.calls[0]["cache_ttl"] == READ_CACHE_TTL
    assert http.calls[0]["headers"] == {
        "Authorization": "Bearer cb_test_secret_key",
        "Accept": "application/json",
    }

    assert cb.get_node("Protein", "uniprot:MISSING") is None

    with pytest.raises(HttpError, match="502 bad gateway"):
        cb.get_node("Protein", "uniprot:P00519")


def test_get_node_validates_inputs_and_response_type() -> None:
    cb, http = _client(["not-a-dict"])
    with pytest.raises(ValueError, match="label must not be empty"):
        cb.get_node("  ", "uniprot:P00519")
    with pytest.raises(ValueError, match="Expected a CURIE"):
        cb.get_node("Protein", "P00519")
    assert http.calls == []
    with pytest.raises(TypeError, match="Unexpected CROssBAR /node response"):
        cb.get_node("Protein", "uniprot:P00519")


@pytest.mark.parametrize("bad_id", ["P00519", ":P00519", "uniprot:", "uniprot:  ", " :P00519"])
def test_validate_curie_rejects_bare_or_malformed_ids(bad_id: str) -> None:
    with pytest.raises(ValueError, match="Expected a CURIE"):
        _validate_curie(bad_id)


# -- neighbors --------------------------------------------------------------


def test_neighbors_forwards_filters_and_reports_truncation() -> None:
    item = {
        "relationship": "Drug_targets_protein",
        "direction": "in",
        "node": {"id": "drugbank:DB1"},
    }
    cb, http = _client(
        {"node": {"id": "uniprot:P00519"}, "neighbors": [item], "truncated": True},
        {"node": {"id": "uniprot:P00519"}, "neighbors": [], "truncated": False},
    )

    page = cb.neighbors(
        "Protein",
        "uniprot:P00519",
        relationship_type="Drug_targets_protein",
        neighbor_label="Drug",
        direction="IN",
        limit=10,
    )
    empty = cb.neighbors("Protein", "uniprot:P00519")

    assert list(page) == [item]
    assert page.truncated is True
    assert page.pages_fetched == 1
    assert page.cap_reason == "limit=10"
    assert http.calls[0]["url"] == f"{DEFAULT_BASE_URL}/neighbors"
    assert http.calls[0]["params"] == {
        "label": "Protein",
        "id": "uniprot:P00519",
        "direction": "in",
        "limit": 10,
        "relationship_type": "Drug_targets_protein",
        "neighbor_label": "Drug",
    }
    assert http.calls[0]["cache_ttl"] == READ_CACHE_TTL
    assert http.calls[0]["headers"] == {
        "Authorization": "Bearer cb_test_secret_key",
        "Accept": "application/json",
    }

    assert list(empty) == []
    assert empty.truncated is False
    assert empty.pages_fetched == 1
    assert empty.cap_reason is None
    assert http.calls[1]["params"] == {
        "label": "Protein",
        "id": "uniprot:P00519",
        "direction": "both",
        "limit": DEFAULT_NEIGHBORS_LIMIT,
    }


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"label": "  ", "node_id": "uniprot:P00519"}, "label must not be empty"),
        ({"label": "Protein", "node_id": "P00519"}, "Expected a CURIE"),
        (
            {"label": "Protein", "node_id": "uniprot:P00519", "direction": "sideways"},
            "direction must be one of",
        ),
        (
            {"label": "Protein", "node_id": "uniprot:P00519", "limit": 0},
            f"limit must be between 1 and {MAX_ROWS}",
        ),
        (
            {"label": "Protein", "node_id": "uniprot:P00519", "relationship_type": "  "},
            "relationship_type must not be empty",
        ),
        (
            {"label": "Protein", "node_id": "uniprot:P00519", "neighbor_label": "  "},
            "neighbor_label must not be empty",
        ),
    ],
)
def test_neighbors_validates_inputs(kwargs: dict[str, Any], match: str) -> None:
    cb, http = _client()
    with pytest.raises(ValueError, match=match):
        cb.neighbors(**kwargs)
    assert http.calls == []


def test_neighbors_normalizes_direction_and_checks_response_type() -> None:
    cb, http = _client({"neighbors": None, "truncated": False}, ["bad"])
    assert list(cb.neighbors("Protein", "uniprot:P00519", direction="  Out  ")) == []
    assert http.calls[0]["params"]["direction"] == "out"
    with pytest.raises(TypeError, match="Unexpected CROssBAR /neighbors response"):
        cb.neighbors("Protein", "uniprot:P00519")


# -- cypher & CypherResult --------------------------------------------------


def test_cypher_posts_idempotent_json_and_builds_result() -> None:
    cb, http = _client(
        {
            "columns": ["id", "name"],
            "rows": [{"id": "drugbank:DB00619", "name": "Imatinib"}],
            "truncated": True,
        }
    )

    result = cb.cypher(
        "MATCH (d:Drug)-[:Drug_targets_protein]->(p:Protein {id: $id}) RETURN d.id AS id, d.name AS name",
        parameters={"id": "uniprot:P00519"},
        limit=25,
        timeout=45.0,
    )

    assert isinstance(result, CypherResult)
    assert result.columns == ("id", "name")
    assert len(result) == 1
    assert result.truncated is True
    assert result.summary() == (
        "1 rows (id, name) — TRUNCATED at the row limit; these rows are NOT the full answer. "
        "Page through it in one query: add ORDER BY and SKIP $skip LIMIT 500, "
        "and repeat with skip += 500 until a page is short."
    )
    assert http.calls[0]["method"] == "POST"
    assert http.calls[0]["url"] == f"{DEFAULT_BASE_URL}/cypher"
    assert http.calls[0]["idempotent"] is True
    assert http.calls[0]["timeout"] == 45.0
    assert http.calls[0]["headers"] == {
        "Authorization": "Bearer cb_test_secret_key",
        "Accept": "application/json",
    }
    assert http.calls[0]["json_body"] == {
        "query": "MATCH (d:Drug)-[:Drug_targets_protein]->(p:Protein {id: $id}) RETURN d.id AS id, d.name AS name",
        "parameters": {"id": "uniprot:P00519"},
        "limit": 25,
    }


def test_cypher_defaults_validation_and_non_dict() -> None:
    cb, http = _client({"columns": [], "rows": [], "truncated": False}, ["bad"])

    result = cb.cypher("MATCH (n) RETURN n.id")

    assert http.calls[0]["json_body"]["limit"] == DEFAULT_CYPHER_LIMIT
    assert http.calls[0]["json_body"]["parameters"] == {}
    assert http.calls[0]["timeout"] == 60.0
    assert "TRUNCATED" not in result.summary()
    assert result.summary().startswith("0 rows ((no columns)) — if you expected matches")

    with pytest.raises(ValueError, match="query must not be empty"):
        cb.cypher("   ")
    with pytest.raises(ValueError, match=f"limit must be between 1 and {MAX_ROWS}"):
        cb.cypher("MATCH (n) RETURN n.id", limit=0)
    with pytest.raises(TypeError, match="Unexpected CROssBAR /cypher response"):
        cb.cypher("MATCH (n) RETURN n.id")


# -- process-wide concurrency & rate-limit gate -----------------------------


def test_shared_gate_bounds_concurrent_requests_across_instances(
    reset_gate: list[int],
) -> None:
    """Multiple Crossbar instances in parallel threads must share max_concurrent=2."""
    active = 0
    peak = 0
    lock = threading.Lock()

    def slow_response(_entry: dict[str, Any]) -> dict[str, Any]:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return {"enabled": True}

    clients = [_client(slow_response)[0] for _ in range(4)]
    threads = [threading.Thread(target=cb.info) for cb in clients]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert peak <= MAX_CONCURRENT_REQUESTS
    assert len(reset_gate) == 4


# -- Unix domain socket proxy transport -------------------------------------


def test_socket_mode_skips_client_rate_limiter_but_keeps_semaphore(
    reset_gate: list[int], tmp_path: Path
) -> None:
    cb = Crossbar(socket_path=tmp_path / "proxy.sock")
    cb.http = FakeHttp({"enabled": True})

    assert cb.info() == {"enabled": True}
    assert reset_gate == []


def test_direct_mode_waits_on_client_rate_limiter(reset_gate: list[int]) -> None:
    cb, _ = _client({"enabled": True})

    cb.info()

    assert reset_gate == [1]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ('{"detail": "No full-text index for Drug."}', "No full-text index for Drug."),
        ('{"detail": {"loc": 1}}', '{"detail": {"loc": 1}}'),
        ('["detail"]', '["detail"]'),
        ("plain text", "plain text"),
    ],
)
def test_error_detail_unwraps_only_string_detail(body: str, expected: str) -> None:
    assert _error_detail(body) == expected


def test_crossbar_uses_crossbar_socket_env_and_handles_proxy_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing_sock = tmp_path / "missing.sock"
    monkeypatch.setenv("CROSSBAR_SOCKET", str(missing_sock))
    monkeypatch.delenv("CROSSBAR_API_KEY", raising=False)

    cb = Crossbar()

    assert f"socket_path={str(missing_sock)!r}" in repr(cb)
    assert "authenticated=True" in repr(cb)
    assert cb._auth_headers() == {"Accept": "application/json"}
    with pytest.raises(HttpError, match="CROssBAR proxy error") as exc_info:
        cb.info()
    assert exc_info.value.transient is True


def test_crossbar_unix_socket_reports_unparseable_body(tmp_path: Path) -> None:
    import socket as _socket

    sock_path = tmp_path / "bad.sock"
    srv = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(1)

    def serve_once() -> None:
        conn, _ = srv.accept()
        with conn:
            conn.recv(1024)
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\n{{{")
        srv.close()

    t = threading.Thread(target=serve_once, daemon=True)
    t.start()
    cb = Crossbar(socket_path=sock_path)
    with pytest.raises(HttpError, match="Unparseable body from proxy") as exc_info:
        cb.info()
    t.join(timeout=2.0)
    assert exc_info.value.transient is True


def test_crossbar_unix_socket_handles_get_post_and_http_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import http.server
    import json as _json
    import socket as _socket

    received: list[dict[str, Any]] = []
    responses: list[tuple[int, str]] = [
        (200, _json.dumps({"query": "imatinib", "hits": [{"id": "drugbank:DB00619"}]})),
        (
            200,
            _json.dumps(
                {"columns": ["id"], "rows": [{"id": "drugbank:DB00619"}], "truncated": False}
            ),
        ),
        (404, _json.dumps({"detail": "missing"})),
        (503, _json.dumps({"detail": "overloaded"})),
        (400, _json.dumps({"detail": "bad query"})),
    ]

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            del fmt, args

        def _reply(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8") if length else ""
            received.append(
                {
                    "method": method,
                    "path": self.path,
                    "accept": self.headers.get("Accept"),
                    "content_type": self.headers.get("Content-Type"),
                    "body": body,
                }
            )
            status, text = responses.pop(0)
            raw = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            self._reply("GET")

        def do_POST(self) -> None:
            self._reply("POST")

    class _UnixSrv(http.server.HTTPServer):
        address_family = _socket.AF_UNIX

    sock_path = tmp_path / "mini.sock"
    srv = _UnixSrv(str(sock_path), _Handler)  # type: ignore[arg-type]  # AF_UNIX binds str
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        cb = Crossbar(socket_path=sock_path)
        assert cb.http.socket_path == str(sock_path)
        assert cb.http.allowed_hosts == frozenset()

        hits = cb.search_entities("imatinib", label="SmallMolecule", limit=2)
        assert hits.records == [{"id": "drugbank:DB00619"}]

        cypher_res = cb.cypher(
            "MATCH (n) RETURN n.id", parameters={"id": "uniprot:P00519"}, limit=5
        )
        assert cypher_res.columns == ("id",)
        assert cypher_res.rows == [{"id": "drugbank:DB00619"}]

        assert cb.get_node("Protein", "uniprot:MISSING") is None

        with pytest.raises(HttpError, match="503 from CROssBAR proxy /info") as exc_503:
            cb.info()
        assert exc_503.value.status == 503
        assert exc_503.value.transient is True

        with pytest.raises(HttpError, match="400 from CROssBAR proxy /info") as exc_400:
            cb.info()
        assert exc_400.value.status == 400
        assert exc_400.value.transient is False
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)

    assert received[0]["method"] == "GET"
    assert received[0]["path"] == "/entities/search?q=imatinib&limit=2&label=SmallMolecule"
    assert received[0]["accept"] == "application/json"
    assert received[1]["method"] == "POST"
    assert received[1]["path"] == "/cypher"
    assert received[1]["content_type"] == "application/json"
    assert _json.loads(received[1]["body"]) == {
        "query": "MATCH (n) RETURN n.id",
        "parameters": {"id": "uniprot:P00519"},
        "limit": 5,
    }

    # Explicit api_key or base_url bypasses CROSSBAR_SOCKET env var.
    monkeypatch.setenv("CROSSBAR_SOCKET", str(sock_path))
    direct = Crossbar(api_key="cb_direct")
    assert direct.base_url == DEFAULT_BASE_URL
    assert "socket_path=" not in repr(direct)
    direct_url = Crossbar(base_url="https://crossbar.hubiodatalab.com/v1/kg")
    assert direct_url.base_url == "https://crossbar.hubiodatalab.com/v1/kg"
    assert "socket_path=" not in repr(direct_url)
    monkeypatch.setenv("CROSSBAR_SOCKET", "   ")
    monkeypatch.delenv("CROSSBAR_API_KEY", raising=False)
    monkeypatch.delenv("CROSSBAR_BASE_URL", raising=False)
    blank_sock = Crossbar()
    assert blank_sock.base_url == DEFAULT_BASE_URL


def test_unix_socket_http_timeout_doseq_truncation_and_utf8(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import http.server
    import json as _json
    import socket as _socket

    from biokit.data.crossbar import _UnixHTTPConnection

    received: list[dict[str, Any]] = []
    raw_responses: list[tuple[int, bytes]] = [
        (200, _json.dumps({"hits": []}).encode("utf-8")),
        (400, b"x" * 350),
        (400, b"bad \xff byte"),
    ]

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            del fmt, args

        def do_GET(self) -> None:
            received.append(
                {
                    "path": self.path,
                    "content_type": self.headers.get("Content-Type"),
                }
            )
            status, raw = raw_responses.pop(0)
            self.send_response(status)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    class _UnixSrv(http.server.HTTPServer):
        address_family = _socket.AF_UNIX

    sock_path = tmp_path / "edge.sock"
    srv = _UnixSrv(str(sock_path), _Handler)  # type: ignore[arg-type]  # AF_UNIX binds str
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        cb = Crossbar(socket_path=sock_path)
        assert cb.base_url == ""
        assert cb._host == ""
        assert cb._api_key is None

        # Multi-value params use doseq=True and GET carries no Content-Type.
        assert cb.http.get_json("/entities/search", params={"label": ["Gene", "Protein"]}) == {
            "hits": []
        }
        assert received[0]["path"] == "/entities/search?label=Gene&label=Protein"
        assert received[0]["content_type"] is None

        # Error body is sliced to exactly 300 chars.
        with pytest.raises(HttpError) as exc_long:
            cb.info()
        assert "x" * 300 in str(exc_long.value)
        assert "x" * 301 not in str(exc_long.value)

        # Invalid UTF-8 bytes are decoded with errors="replace".
        with pytest.raises(HttpError) as exc_utf8:
            cb.info()
        assert "\ufffd" in str(exc_utf8.value)

        # _UnixHTTPConnection sets host="localhost" and applies timeout on the socket.
        conn = _UnixHTTPConnection(str(sock_path), timeout=12.5)
        try:
            assert conn.host == "localhost"
            assert conn.timeout == 12.5
            conn.connect()
            assert conn.sock is not None
            assert conn.sock.gettimeout() == 12.5
        finally:
            conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)

    # Spy on _UnixHTTPConnection to verify timeout forwarding and close() on error.
    spy_calls: list[dict[str, Any]] = []

    class _SpyConn:
        def __init__(self, path: str, timeout: float) -> None:
            self.entry: dict[str, Any] = {"path": path, "timeout": timeout, "closed": False}
            spy_calls.append(self.entry)

        def request(
            self,
            method: str,
            target: str,
            body: bytes | None = None,
            headers: dict[str, str] | None = None,
        ) -> None:
            self.entry["method"] = method
            self.entry["target"] = target
            self.entry["body"] = body
            self.entry["headers"] = headers
            if target == "/boom":
                raise OSError("boom")

        def getresponse(self) -> Any:
            class _Resp:
                status = 200

                def read(self) -> bytes:
                    return b'{"ok": true}'

            return _Resp()

        def close(self) -> None:
            self.entry["closed"] = True

    monkeypatch.setattr("biokit.data.crossbar._UnixHTTPConnection", _SpyConn)
    cb_spy = Crossbar(socket_path=sock_path)
    assert cb_spy.http.get_json("/info") == {"ok": True}
    assert cb_spy.http.get_json("/info", timeout=12.5) == {"ok": True}
    assert cb_spy.http.post_json("/cypher", {"q": 1}) == {"ok": True}
    assert cb_spy.http.post_json("/cypher", {"q": 1}, timeout=15.0) == {"ok": True}
    with pytest.raises(HttpError, match="CROssBAR proxy error on GET /boom: boom"):
        cb_spy.http.get_json("/boom")

    assert [c["timeout"] for c in spy_calls] == [60.0, 12.5, 60.0, 15.0, 60.0]
    assert all(c["closed"] is True for c in spy_calls)


def test_cypher_summary_of_complete_rows_is_just_the_count() -> None:
    result = CypherResult(columns=("id",), rows=[{"id": "uniprot:P00519"}] * 1200)

    assert result.summary() == "1,200 rows (id)"


def test_cypher_summary_of_no_rows_points_at_the_schema() -> None:
    # A misspelled property such as `d.approved` matches nothing without an error.
    result = CypherResult(columns=("id",), rows=[], truncated=True)

    assert result.summary() == (
        "0 rows (id) — if you expected matches, check every label, relationship type "
        "and property against schema_summary(label): Cypher matches nothing, "
        "without an error, for names the graph does not have."
    )
