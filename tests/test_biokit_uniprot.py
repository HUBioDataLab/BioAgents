"""Tests for biokit's UniProt access.

Offline: the transport is stubbed. What is under test is the shape of the data
handed back — flattened features, a pocket that refuses to be invented, and a
search that admits when it only read one page.
"""

from __future__ import annotations

from typing import Any

import pytest

from biokit.data.uniprot import BINDING_FEATURE_TYPES, MAX_PAGE_SIZE, UniProt

_ENTRY: dict[str, Any] = {
    "primaryAccession": "P24941",
    "sequence": {"value": "MENFQKVEKIGEGTYGVVYK"},
    "features": [
        {
            "type": "Binding site",
            "description": "ATP",
            "location": {"start": {"value": 18}, "end": {"value": 18}},
            "ligand": {"name": "ATP"},
        },
        {
            "type": "Active site",
            "description": "Proton acceptor",
            "location": {"start": {"value": 10}, "end": {"value": 12}},
        },
        {
            "type": "Domain",
            "description": "Protein kinase",
            "location": {"start": {"value": 4}, "end": {"value": 286}},
        },
    ],
}


class _Recorder:
    """Stands in for HttpClient, recording what was asked for."""

    def __init__(self, payloads: dict[str, Any] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.payloads = payloads or {}
        self.text = ""

    def get_json(self, url: str, params: Any = None, **_: Any) -> Any:
        self.calls.append((url, dict(params or {})))
        for suffix, payload in self.payloads.items():
            if url.endswith(suffix) or suffix in url:
                return payload
        return {}

    def get_text(self, url: str, params: Any = None, **_: Any) -> str:
        self.calls.append((url, dict(params or {})))
        return self.text


@pytest.fixture
def uniprot() -> UniProt:
    client = UniProt()
    client.http = _Recorder({"P24941.json": _ENTRY})  # type: ignore[assignment]  # test double
    return client


# -- entries ------------------------------------------------------------


def test_an_accession_is_normalised_before_the_request(uniprot: UniProt) -> None:
    # Act
    uniprot.get_entry("  p24941 ")

    # Assert
    url, _ = uniprot.http.calls[0]  # type: ignore[attr-defined]
    assert url.endswith("/uniprotkb/P24941.json")


def test_get_sequence_returns_a_plain_string(uniprot: UniProt) -> None:
    assert uniprot.get_sequence("P24941") == "MENFQKVEKIGEGTYGVVYK"


def test_an_entry_without_a_sequence_raises_rather_than_returning_empty() -> None:
    # Arrange — a silently empty sequence would be scored as a valid mutant.
    client = UniProt()
    client.http = _Recorder({"uniprotkb": {"primaryAccession": "X"}})  # type: ignore[assignment]  # test double

    # Act / Assert
    with pytest.raises(ValueError, match="no sequence"):
        client.get_sequence("X00000")


def test_a_non_dict_response_is_rejected() -> None:
    client = UniProt()
    client.http = _Recorder({"uniprotkb": ["not", "an", "entry"]})  # type: ignore[assignment]  # test double
    with pytest.raises(TypeError):
        client.get_entry("P24941")


# -- features -----------------------------------------------------------


def test_features_are_flattened_to_a_stable_shape(uniprot: UniProt) -> None:
    # Act
    features = uniprot.get_features("P24941")

    # Assert
    assert features[0] == {
        "type": "Binding site",
        "description": "ATP",
        "start": 18,
        "end": 18,
        "ligand": "ATP",
    }


def test_features_can_be_filtered_by_type(uniprot: UniProt) -> None:
    # Act
    features = uniprot.get_features("P24941", types=BINDING_FEATURE_TYPES)

    # Assert
    assert {f["type"] for f in features} == {"Binding site", "Active site"}


def test_a_feature_without_a_ligand_still_reports_the_key(uniprot: UniProt) -> None:
    features = uniprot.get_features("P24941")
    assert features[1]["ligand"] is None


# -- binding pocket -----------------------------------------------------


def test_binding_positions_expand_ranges_and_sort(uniprot: UniProt) -> None:
    # Act — a single site at 18 plus an active site spanning 10..12.
    assert uniprot.binding_positions("P24941") == [10, 11, 12, 18]


def test_an_entry_with_no_pocket_refuses_to_guess_one() -> None:
    # Arrange: mutating an arbitrary residue set would look like real science.
    client = UniProt()
    client.http = _Recorder({"uniprotkb": {"features": [{"type": "Domain"}]}})  # type: ignore[assignment]  # test double

    # Act / Assert
    with pytest.raises(ValueError, match="no binding-site"):
        client.binding_positions("P00000")


def test_a_feature_with_no_start_is_skipped_rather_than_crashing() -> None:
    # Arrange
    entry = {
        "features": [
            {"type": "Site", "location": {}},
            {"type": "Binding site", "location": {"start": {"value": 5}}},
        ]
    }
    client = UniProt()
    client.http = _Recorder({"uniprotkb": entry})  # type: ignore[assignment]  # test double

    # Act / Assert
    assert client.binding_positions("P00000") == [5]


# -- search -------------------------------------------------------------


def test_search_filters_to_swissprot_by_default(uniprot: UniProt) -> None:
    # Act
    uniprot.search("monkeypox")

    # Assert
    _, params = uniprot.http.calls[0]  # type: ignore[attr-defined]
    assert "reviewed:true" in params["query"]


def test_search_can_include_unreviewed_entries(uniprot: UniProt) -> None:
    uniprot.search("monkeypox", reviewed=False)
    _, params = uniprot.http.calls[0]  # type: ignore[attr-defined]  # test double
    assert "reviewed" not in params["query"]


def test_an_organism_filter_is_quoted_into_the_query(uniprot: UniProt) -> None:
    uniprot.search("polymerase", organism="Monkeypox virus")
    _, params = uniprot.http.calls[0]  # type: ignore[attr-defined]  # test double
    assert 'organism_name:"Monkeypox virus"' in params["query"]


def test_a_full_page_is_reported_as_truncated() -> None:
    # Arrange: exactly as many hits as asked for means there are probably more.
    client = UniProt()
    client.http = _Recorder(
        {"search": {"results": [{"primaryAccession": str(i)} for i in range(5)]}}
    )  # type: ignore[assignment]  # test double

    # Act
    page = client.search("virus", max_records=5)

    # Assert
    assert page.truncated is True
    assert "Narrow the query" in page.summary()


def test_a_short_page_is_complete() -> None:
    client = UniProt()
    client.http = _Recorder({"search": {"results": [{"primaryAccession": "A"}]}})  # type: ignore[assignment]  # test double
    page = client.search("virus", max_records=50)
    assert page.truncated is False
    assert len(page) == 1


def test_search_never_asks_for_more_than_uniprot_allows(uniprot: UniProt) -> None:
    # Act
    uniprot.search("virus", max_records=100_000)

    # Assert
    _, params = uniprot.http.calls[0]  # type: ignore[attr-defined]
    assert params["size"] == MAX_PAGE_SIZE


def test_search_rejects_a_nonsense_cap(uniprot: UniProt) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        uniprot.search("virus", max_records=0)


def test_requested_fields_are_passed_through(uniprot: UniProt) -> None:
    uniprot.search("virus", fields="accession,sequence")
    _, params = uniprot.http.calls[0]  # type: ignore[attr-defined]  # test double
    assert params["fields"] == "accession,sequence"


def test_fasta_is_fetched_from_the_fasta_endpoint(uniprot: UniProt) -> None:
    uniprot.http.text = ">sp|P24941|CDK2\nMENF\n"  # type: ignore[attr-defined]  # test double
    assert uniprot.get_fasta("p24941").startswith(">sp|P24941")
    url, _ = uniprot.http.calls[0]  # type: ignore[attr-defined]  # test double
    assert url.endswith("P24941.fasta")


# -- a subject set to align against -------------------------------------


_FASTA = """>sp|P01136|VGF_VACCW Pro-Viral epidermal growth factor OS=Vaccinia virus OX=10254
MSMKYLMLLFAAMIIRSFA
DSGNAIETTSPEITNATTD
>sp|Q76ZU2|A27_MONPZ Envelope protein OS=Monkeypox virus OX=10244
MDGTLFPGDDDLAIPATEF
>sp|P12345|EMPTY_TEST Nothing follows OS=Test OX=1
"""


class TestSequencesForAWholeQuery:
    """`search` reads one page; conservation work needs the whole set.

    Task 3 was asked which monkeypox protein is most conserved across other
    viruses, and spent 2,746 of its 3,407 seconds inside an NCBI BLAST
    queue before returning nothing. The subjects were a single request
    away: every reviewed orthopoxvirus protein is 1,213 sequences and
    489 KB from UniProt's stream endpoint, which does not paginate and
    does not queue. `biokit.homology` then answers the question locally.

    So this is the half that was missing -- homology could already align
    against subjects, and nothing could go and get them.
    """

    @staticmethod
    def _client() -> UniProt:
        client = UniProt()
        client.http = _Recorder()  # type: ignore[assignment]  # test double
        client.http.text = _FASTA  # type: ignore[attr-defined]  # test double
        return client

    def test_it_returns_accession_to_sequence(self) -> None:
        sequences = self._client().sequences("taxonomy_id:10242")

        assert sequences["P01136"] == "MSMKYLMLLFAAMIIRSFADSGNAIETTSPEITNATTD"
        assert sequences["Q76ZU2"] == "MDGTLFPGDDDLAIPATEF"

    def test_a_header_with_no_residues_is_left_out(self) -> None:
        """An entry whose sequence did not come through is not a sequence."""
        assert "P12345" not in self._client().sequences("taxonomy_id:10242")

    def test_it_streams_rather_than_paginating(self) -> None:
        client = self._client()

        client.sequences("taxonomy_id:10242")

        url, params = client.http.calls[0]  # type: ignore[attr-defined]  # test double
        assert url.endswith("/uniprotkb/stream")
        assert params["format"] == "fasta"
        assert "size" not in params
        assert "cursor" not in params

    def test_reviewed_is_the_default_and_is_in_the_query(self) -> None:
        client = self._client()

        client.sequences("taxonomy_id:10242")

        assert "reviewed:true" in client.http.calls[0][1]["query"]  # type: ignore[attr-defined]  # test double

    def test_reviewed_can_be_turned_off(self) -> None:
        client = self._client()

        client.sequences("taxonomy_id:10242", reviewed=False)

        assert "reviewed" not in client.http.calls[0][1]["query"]  # type: ignore[attr-defined]  # test double

    def test_an_empty_query_is_refused_before_any_request(self) -> None:
        client = self._client()

        with pytest.raises(ValueError, match="query"):
            client.sequences("   ")

        assert client.http.calls == []  # type: ignore[attr-defined]  # test double

    def test_the_result_feeds_homology_search_directly(self) -> None:
        """The two halves must fit without the caller reshaping anything."""
        from biokit.homology import search

        subjects = self._client().sequences("taxonomy_id:10242")

        hits = search("MDGTLFPGDDDLAIPATEF", subjects, min_coverage=50.0)

        assert hits[0].subject == "Q76ZU2"
        assert hits[0].identity == pytest.approx(100.0)
