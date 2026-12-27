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
    Crossbar,
    CypherResult,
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


def test_schema_and_schema_summary_format_all_sections() -> None:
    sample_schema = {
        "node_types": [
            {
                "label": "Protein",
                "search_property": "primary_protein_name",
                "properties": [{"name": f"p{i}"} for i in range(8)],
            },
            {
                "label": "Gene",
                "search_property": None,
                "properties": [{"name": f"g{i}"} for i in range(6)],
            },
            {"label": "   ", "properties": []},
        ],
        "relationships": [
            {"source": "Drug", "type": "Z_rel", "target": "Protein"},
            {"source": "Drug", "type": "Z_rel", "target": "Protein"},
            {"source": "SmallMolecule", "type": "Z_rel", "target": "Protein"},
            {"source": "A", "type": "A_rel", "target": "T1"},
            {"source": "A", "type": "A_rel", "target": "T2"},
            {"source": "A", "type": "A_rel", "target": "T3"},
            {"source": "A", "type": "A_rel", "target": "T4"},
            {"source": "A", "type": "A_rel", "target": "T5"},
            {"source": "", "type": "Broken", "target": "Protein"},
            {"source": "A", "type": "", "target": "Protein"},
            {"source": "A", "type": "Broken", "target": ""},
        ],
        "vector_indexes": [
            {
                "index_name": "SelformerEmbeddings",
                "label": "SmallMolecule",
                "property": "selformer_embedding",
                "dimensions": 768,
            }
        ],
        "notes": ["Use CURIEs like uniprot:P00519."],
    }
    cb, http = _client(sample_schema)

    text = cb.schema_summary()

    assert http.calls[0]["url"] == f"{DEFAULT_BASE_URL}/schema"
    assert http.calls[0]["cache_ttl"] == SCHEMA_CACHE_TTL
    assert http.calls[0]["headers"] == {
        "Authorization": "Bearer cb_test_secret_key",
        "Accept": "application/json",
    }
    expected = (
        "Node labels:\n"
        "  Protein [search: primary_protein_name]: p0, p1, p2, p3, p4, p5, +2\n"
        "  Gene: g0, g1, g2, g3, g4, g5\n\n"
        "Relationship types (2):\n"
        "  A_rel: A->T1, A->T2, A->T3, A->T4, +1\n"
        "  Z_rel: Drug->Protein, SmallMolecule->Protein\n\n"
        "Vector indexes:\n"
        "  SelformerEmbeddings (SmallMolecule.selformer_embedding, 768d)\n\n"
        "Notes:\n"
        "  - Use CURIEs like uniprot:P00519."
    )
    assert text == expected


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
        "1 rows (id, name) — TRUNCATED at server limit. "
        "Narrow the Cypher query (add filters or lower limit)."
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
    assert result.summary() == "0 rows ((no columns))"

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
