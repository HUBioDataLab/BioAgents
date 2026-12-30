"""Entity cards behind the run view's CROssBAR chips (`bioagents/server/kg.py`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from fastapi.testclient import TestClient

from bioagents.server import kg
from bioagents.server.app import create_app
from bioagents.server.kg import (
    CACHE_SIZE,
    DESCRIBERS,
    MAX_DESCRIPTION_CHARS,
    MAX_FACTS,
    NCBI_HOST,
    OLS_HOST,
    PREFIX_LABELS,
    UNIPROT_HOST,
    EntityCards,
    build_card,
    build_kg_router,
    parse_curie,
)
from biokit._http import HttpError

if TYPE_CHECKING:
    from collections.abc import Mapping


class FakeHttp:
    """Scripted ``HttpClient.get_json``: one response (or exception) per call."""

    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def get_json(
        self,
        url: str,
        params: Mapping[str, Any] | None = None,
        *,
        cache_ttl: float | None = None,
    ) -> Any:
        self.calls.append({"url": url, "params": dict(params or {}), "cache_ttl": cache_ttl})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeCrossbar:
    """Records get_node calls and answers from a script."""

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[str, str]] = []

    def get_node(self, label: str, node_id: str) -> Any:
        self.calls.append((label, node_id))
        item = self.answers.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _cards(crossbar: FakeCrossbar | None, http: FakeHttp | None = None) -> EntityCards:
    return EntityCards(crossbar, http or FakeHttp())  # type: ignore[arg-type]  # test doubles


ABL1 = {
    "id": "uniprot:P00519",
    "labels": ["Protein"],
    "properties": {
        "id": "uniprot:P00519",
        "primary_protein_name": "Tyrosine-protein kinase ABL1",
        "protein_names": ["Tyrosine-protein kinase ABL1", "Proto-oncogene c-Abl", "p150"],
        "sequence": "M" * 1130,
        "length": 1130,
        "organism_id": 9606,
    },
}
UNIPROT_FUNCTION = {
    "comments": [
        {"commentType": "SUBCELLULAR LOCATION", "texts": [{"value": "Nucleus"}]},
        {"commentType": "FUNCTION", "texts": [{"value": "Non-receptor tyrosine kinase."}]},
    ]
}


# -- parse_curie ----------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("uniprot:P00519", ("uniprot", "P00519")),
        ("  UniProt:P00519 ", ("uniprot", "P00519")),
        ("kegg.pathway:hsa05220", ("kegg.pathway", "hsa05220")),
        ("eccode:1.-.-.-", ("eccode", "1.-.-.-")),
        ("go:0005515", ("go", "0005515")),
    ],
)
def test_parse_curie_accepts_crossbar_prefixes(raw: str, expected: tuple[str, str]) -> None:
    assert parse_curie(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "P00519",
        "uniprot:",
        ":P00519",
        "pubmed:123",
        "uniprot:P0/../x",
        "uniprot:.P0",
        "uniprot:P0.",
    ],
)
def test_parse_curie_rejects_unknown_prefixes_and_unsafe_ids(raw: str) -> None:
    assert parse_curie(raw) is None


def test_every_prefix_maps_to_a_crossbar_label() -> None:
    assert PREFIX_LABELS["uniprot"] == "Protein"
    assert PREFIX_LABELS["chembl"] == "SmallMolecule"
    assert PREFIX_LABELS["drugbank"] == "Drug"
    assert len(PREFIX_LABELS) == 13


# -- build_card -----------------------------------------------------------


def test_build_card_takes_name_synonyms_and_facts_from_properties() -> None:
    card = build_card("uniprot:P00519", ABL1)

    assert card == {
        "id": "uniprot:P00519",
        "labels": ["Protein"],
        "name": "Tyrosine-protein kinase ABL1",
        "synonyms": ["Proto-oncogene c-Abl", "p150"],
        "facts": [["organism_id", "9606"], ["length", "1130"]],
        "description": None,
        "description_source": None,
    }


def test_build_card_orders_priority_facts_first_then_alphabetically() -> None:
    node = {
        "labels": ["Drug"],
        "properties": {
            "zinc": "ZINC1",
            "name": "Imatinib",
            "groups": ["approved", "investigational"],
            "chembl": "CHEMBL941",
            "smiles": "C" * 50,
            "flag": True,
            "ratio": 0.5,
            "nested": {"a": 1},
            "empty": [],
            "blank": "  ",
        },
    }

    card = build_card("drugbank:DB00619", node)

    assert card["name"] == "Imatinib"
    assert card["facts"] == [
        ["groups", "approved, investigational"],
        ["chembl", "CHEMBL941"],
        ["flag", "True"],
        ["ratio", "0.5"],
        ["zinc", "ZINC1"],
    ]


def test_build_card_caps_lists_long_text_and_fact_count() -> None:
    props: dict[str, Any] = {f"k{i:02d}": i for i in range(MAX_FACTS + 3)}
    props["atc_codes"] = [f"L0{i}" for i in range(9)]
    props["type"] = "x" * 200

    facts = build_card("chembl:CHEMBL1", {"properties": props})["facts"]

    assert len(facts) == MAX_FACTS
    assert facts[0] == ["atc_codes", "L00, L01, L02, L03, L04, L05 (+3)"]
    assert facts[1] == ["type", "x" * 159 + "…"]
    assert facts[2] == ["k00", "0"]


def test_build_card_exactly_six_list_items_need_no_count() -> None:
    facts = build_card("chembl:C", {"properties": {"groups": list("abcdef")}})["facts"]

    assert facts == [["groups", "a, b, c, d, e, f"]]


def test_build_card_without_properties_or_labels_is_still_a_card() -> None:
    card = build_card("hp:0000001", {})

    assert card["name"] == ""
    assert card["labels"] == []
    assert card["synonyms"] == []
    assert card["facts"] == []


def test_build_card_name_falls_back_through_name_keys_and_dedupes_synonyms() -> None:
    node = {
        "properties": {
            "name": " ",
            "gene_symbol": "ABL1",
            "gene_names": ["ABL", "JTK7", "ABL", "", "ABL1"],
            "synonyms": [f"s{i}" for i in range(10)],
        }
    }

    card = build_card("ncbigene:25", node)

    assert card["name"] == "ABL1"
    assert card["synonyms"] == ["ABL", "JTK7", "s0", "s1", "s2", "s3", "s4", "s5"]


# -- descriptions ---------------------------------------------------------


def test_uniprot_description_is_the_function_comment() -> None:
    http = FakeHttp(UNIPROT_FUNCTION)

    text = DESCRIBERS["uniprot"][1](http, "uniprot", "P00519")  # type: ignore[arg-type]  # test double

    assert text == "Non-receptor tyrosine kinase."
    assert http.calls == [
        {
            "url": f"https://{UNIPROT_HOST}/uniprotkb/P00519.json",
            "params": {"fields": "cc_function"},
            "cache_ttl": 7 * 86_400.0,
        }
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {"comments": [{"commentType": "FUNCTION", "texts": []}]},
        {"comments": [{"commentType": "FUNCTION", "texts": [{"value": ""}]}]},
        {"comments": [{"commentType": "PTM", "texts": [{"value": "x"}]}]},
        {},
        ["not", "a", "dict"],
    ],
)
def test_uniprot_description_is_none_without_a_function_text(payload: Any) -> None:
    assert DESCRIBERS["uniprot"][1](FakeHttp(payload), "uniprot", "P1") is None  # type: ignore[arg-type]  # test double


def test_ncbi_gene_description_is_the_summary() -> None:
    http = FakeHttp({"result": {"25": {"summary": " Proto-oncogene. "}}})

    text = DESCRIBERS["ncbigene"][1](http, "ncbigene", "25")  # type: ignore[arg-type]  # test double

    assert text == "Proto-oncogene."
    assert http.calls[0]["url"] == f"https://{NCBI_HOST}/entrez/eutils/esummary.fcgi"
    assert http.calls[0]["params"] == {"db": "gene", "id": "25", "retmode": "json"}


@pytest.mark.parametrize(
    "payload",
    [
        {"result": {"25": {"summary": ""}}},
        {"result": {"25": {"summary": "   "}}},
        {"result": {"26": {"summary": "x"}}},
        {"result": {"25": "x"}},
        {"result": []},
        [],
    ],
)
def test_ncbi_gene_description_is_none_when_missing(payload: Any) -> None:
    assert DESCRIBERS["ncbigene"][1](FakeHttp(payload), "ncbigene", "25") is None  # type: ignore[arg-type]  # test double


@pytest.mark.parametrize(
    ("prefix", "ontology", "obo_id", "source"),
    [
        ("go", "go", "GO:0004715", "Gene Ontology"),
        ("mondo", "mondo", "MONDO:0004715", "MONDO"),
        ("hp", "hp", "HP:0004715", "HPO"),
    ],
)
def test_ols_description_uses_the_right_ontology(
    prefix: str, ontology: str, obo_id: str, source: str
) -> None:
    http = FakeHttp({"_embedded": {"terms": [{"description": ["A definition. "]}]}})

    label, fetch = DESCRIBERS[prefix]
    text = fetch(http, prefix, "0004715")  # type: ignore[arg-type]  # test double

    assert label == source
    assert text == "A definition."
    assert http.calls[0]["url"] == f"https://{OLS_HOST}/ols4/api/ontologies/{ontology}/terms"
    assert http.calls[0]["params"] == {"obo_id": obo_id}


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"_embedded": {"terms": [{"description": "Plain string."}]}}, "Plain string."),
        ({"_embedded": {"terms": [{"description": []}]}}, None),
        ({"_embedded": {"terms": [{"description": ["  "]}]}}, None),
        ({"_embedded": {"terms": [{}]}}, None),
        ({"_embedded": {"terms": []}}, None),
        ({"_embedded": []}, None),
        ([], None),
    ],
)
def test_ols_description_tolerates_every_shape(payload: Any, expected: str | None) -> None:
    assert DESCRIBERS["go"][1](FakeHttp(payload), "go", "1") == expected  # type: ignore[arg-type]  # test double


def test_only_documented_sources_have_describers() -> None:
    assert sorted(DESCRIBERS) == ["go", "hp", "mondo", "ncbigene", "uniprot"]
    assert DESCRIBERS["uniprot"][0] == "UniProt"
    assert DESCRIBERS["ncbigene"][0] == "NCBI Gene"


# -- EntityCards.card ------------------------------------------------------


def test_card_combines_crossbar_node_and_source_description() -> None:
    crossbar = FakeCrossbar(ABL1)
    cards = _cards(crossbar, FakeHttp(UNIPROT_FUNCTION))

    status, payload = cards.card(" UniProt:P00519 ")

    assert status == 200
    assert crossbar.calls == [("Protein", "uniprot:P00519")]
    assert payload["id"] == "uniprot:P00519"
    assert payload["description"] == "Non-receptor tyrosine kinase."
    assert payload["description_source"] == "UniProt"


def test_card_is_cached_after_the_first_lookup() -> None:
    crossbar = FakeCrossbar(ABL1)
    http = FakeHttp(UNIPROT_FUNCTION)
    cards = _cards(crossbar, http)

    first = cards.card("uniprot:P00519")
    second = cards.card("uniprot:P00519")

    assert first == second
    assert len(crossbar.calls) == 1
    assert len(http.calls) == 1


def test_cache_evicts_the_least_recently_used_card(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kg, "CACHE_SIZE", 2)
    node = {"properties": {"name": "x"}}
    crossbar = FakeCrossbar(node, node, node, node)
    cards = _cards(crossbar)

    cards.card("reactome:R-1")
    cards.card("reactome:R-2")
    cards.card("reactome:R-1")
    cards.card("reactome:R-3")
    cards.card("reactome:R-1")
    cards.card("reactome:R-2")

    assert [call[1] for call in crossbar.calls] == [
        "reactome:R-1",
        "reactome:R-2",
        "reactome:R-3",
        "reactome:R-2",
    ]
    assert CACHE_SIZE == 512


def test_card_rejects_ids_it_cannot_look_up() -> None:
    crossbar = FakeCrossbar()

    assert _cards(crossbar).card("javascript:alert(1)") == (400, {"error": "not a CROssBAR id"})
    assert crossbar.calls == []


def test_card_without_a_key_says_crossbar_is_not_configured() -> None:
    assert _cards(None).card("uniprot:P00519") == (
        503,
        {"error": "CROssBAR is not configured on this server"},
    )


def test_card_reports_missing_nodes_and_upstream_failures() -> None:
    crossbar = FakeCrossbar(None, HttpError("boom secret", status=500))
    cards = _cards(crossbar)

    assert cards.card("mondo:0000001") == (404, {"error": "not in CROssBAR"})
    assert cards.card("mondo:0000002") == (502, {"error": "CROssBAR lookup failed"})


def test_failed_lookups_are_not_cached() -> None:
    crossbar = FakeCrossbar(None, {"properties": {"name": "late"}})
    cards = _cards(crossbar, FakeHttp({}))

    assert cards.card("go:1")[0] == 404
    status, payload = cards.card("go:1")

    assert status == 200
    assert payload["name"] == "late"


@pytest.mark.parametrize(
    "failure",
    [HttpError("down", status=503), TypeError("bad"), ValueError("bad"), AttributeError("bad")],
)
def test_a_failed_description_still_returns_the_card(failure: Exception) -> None:
    cards = _cards(FakeCrossbar(ABL1), FakeHttp(failure))

    status, payload = cards.card("uniprot:P00519")

    assert status == 200
    assert payload["name"] == "Tyrosine-protein kinase ABL1"
    assert payload["description"] is None
    assert payload["description_source"] is None


def test_prefixes_without_a_describer_make_no_extra_request() -> None:
    http = FakeHttp()
    cards = _cards(FakeCrossbar({"properties": {"name": "Imatinib"}}), http)

    status, payload = cards.card("drugbank:DB00619")

    assert status == 200
    assert payload["description"] is None
    assert http.calls == []


def test_an_empty_description_is_left_out() -> None:
    cards = _cards(FakeCrossbar(ABL1), FakeHttp({"comments": []}))

    assert cards.card("uniprot:P00519")[1]["description_source"] is None


def test_long_descriptions_are_clipped() -> None:
    text = "y" * (MAX_DESCRIPTION_CHARS + 10)
    long_function = {"comments": [{"commentType": "FUNCTION", "texts": [{"value": text}]}]}
    cards = _cards(FakeCrossbar(ABL1), FakeHttp(long_function))

    description = cards.card("uniprot:P00519")[1]["description"]

    assert description == "y" * (MAX_DESCRIPTION_CHARS - 1) + "…"


def test_a_description_at_the_limit_is_kept_whole() -> None:
    text = "y" * MAX_DESCRIPTION_CHARS
    exact = {"comments": [{"commentType": "FUNCTION", "texts": [{"value": text}]}]}
    cards = _cards(FakeCrossbar(ABL1), FakeHttp(exact))

    assert cards.card("uniprot:P00519")[1]["description"] == text


# -- from_env ---------------------------------------------------------------


def test_from_env_without_a_key_has_no_crossbar(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CROSSBAR_API_KEY", "   ")

    cards = EntityCards.from_env()

    assert cards.crossbar is None
    assert cards.http.allowed_hosts == frozenset({UNIPROT_HOST, NCBI_HOST, OLS_HOST})


def test_from_env_with_a_key_talks_to_crossbar_directly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CROSSBAR_API_KEY", " host-key ")
    monkeypatch.setenv("CROSSBAR_SOCKET", "/tmp/should-not-be-used.sock")
    monkeypatch.setenv("CROSSBAR_BASE_URL", "https://staging.hubiodatalab.com/kg/")

    cards = EntityCards.from_env()

    assert cards.crossbar is not None
    assert cards.crossbar.base_url == "https://staging.hubiodatalab.com/kg"
    assert "authenticated=True" in repr(cards.crossbar)
    assert "host-key" not in repr(cards.crossbar)


def test_from_env_uses_the_default_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CROSSBAR_API_KEY", "k")
    monkeypatch.setenv("CROSSBAR_BASE_URL", "  ")

    cards = EntityCards.from_env()

    assert cards.crossbar is not None
    assert cards.crossbar.base_url.endswith("/llm-staging/api/v1/kg")


# -- HTTP route -------------------------------------------------------------


def test_route_returns_the_card_and_its_status() -> None:
    cards = _cards(FakeCrossbar(ABL1, None), FakeHttp(UNIPROT_FUNCTION))
    client = TestClient(create_app(kg_cards=cards))

    ok = client.get("/api/kg/entity", params={"id": "uniprot:P00519"})
    missing = client.get("/api/kg/entity", params={"id": "uniprot:Q99999"})
    bad = client.get("/api/kg/entity", params={"id": "nope"})

    assert ok.status_code == 200
    assert ok.json()["name"] == "Tyrosine-protein kinase ABL1"
    assert missing.status_code == 404
    assert missing.json() == {"error": "not in CROssBAR"}
    assert bad.status_code == 400


def test_route_validates_the_query_parameter() -> None:
    client = TestClient(create_app(kg_cards=_cards(FakeCrossbar())))

    assert client.get("/api/kg/entity").status_code == 422
    assert client.get("/api/kg/entity", params={"id": "go:" + "1" * 200}).status_code == 422


def test_route_builds_cards_from_the_environment_once(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[int] = []

    def from_env() -> EntityCards:
        built.append(1)
        return _cards(None)

    monkeypatch.setattr(EntityCards, "from_env", staticmethod(from_env))
    client = TestClient(create_app())

    assert built == []
    first = client.get("/api/kg/entity", params={"id": "uniprot:P00519"})
    client.get("/api/kg/entity", params={"id": "uniprot:P00519"})

    assert first.status_code == 503
    assert built == [1]


def test_router_can_be_mounted_on_its_own() -> None:
    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(build_kg_router(_cards(FakeCrossbar({"properties": {"name": "n"}}))))

    response = TestClient(app).get("/api/kg/entity", params={"id": "reactome:R-HSA-1"})

    assert response.status_code == 200
    assert response.json()["name"] == "n"
