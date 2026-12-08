"""Tests for biokit's ClinVar access.

Fully offline: the transport is a recorder, so the request *count* is
observable. That matters here because the failure this module replaces was
not a wrong answer, it was eleven round trips to reach one.

The summary payloads are the shapes ClinVar actually returns, including the
comma-separated multi-transcript ``protein_change`` that a lookup keyed on
one numbering silently misses.
"""

from __future__ import annotations

from typing import Any

import pytest

from biokit._http import HttpClient
from biokit.data.variants import (
    BATCH_SIZE,
    CONSEQUENCE_FILTERS,
    HOST,
    RATE_LIMIT_ANONYMOUS,
    RATE_LIMIT_WITH_KEY,
    SIGNIFICANCE_FILTERS,
    ClinVar,
    Variant,
    normalise_change,
    reported,
)


def _summary(
    uid: str,
    *,
    protein_change: str = "R214Q",
    gene: str = "CDK2",
    significance: str = "Uncertain significance",
    review: str = "criteria provided, single submitter",
    oncogenicity: str = "",
    consequences: list[Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "uid": uid,
        "accession": f"VCV{int(uid):09d}",
        "obj_type": "single nucleotide variant",
        "title": f"NM_001798.5({gene}):c.641G>A (p.Arg214Gln)",
        "protein_change": protein_change,
        "genes": [{"symbol": gene, "geneid": "1017"}],
        "germline_classification": {
            "description": significance,
            "review_status": review,
            "trait_set": [{"trait_name": "not provided"}],
        },
        "oncogenicity_classification": {
            "description": oncogenicity,
            "review_status": "no assertion criteria provided" if oncogenicity else "",
            "trait_set": [],
        },
    }
    if consequences is not None:
        payload["molecular_consequence_list"] = consequences
    return payload


def _esummary(*records: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {"uids": [r["uid"] for r in records]}
    for record in records:
        result[record["uid"]] = record
    return {"result": result}


def _esearch(ids: list[str], total: int | None = None) -> dict[str, Any]:
    return {
        "esearchresult": {
            "count": str(len(ids) if total is None else total),
            "idlist": ids,
        }
    }


class _Transport:
    """Stand-in for HttpClient that records requests and replays bodies."""

    def __init__(self, *, esearch: Any = None, esummary: Any = None) -> None:
        self.payloads = {"esearch": esearch, "esummary": esummary}
        self.calls: list[tuple[str, dict[str, str]]] = []

    def get_json(self, url: str, params: Any = None, **_: Any) -> Any:
        endpoint = url.rsplit("/", 1)[-1].split(".")[0]
        index = sum(1 for name, _ in self.calls if name == endpoint)
        self.calls.append((endpoint, dict(params or {})))
        payload = self.payloads[endpoint]
        if isinstance(payload, list):
            return payload[min(index, len(payload) - 1)]
        return payload

    def requests_to(self, endpoint: str) -> list[dict[str, str]]:
        return [params for name, params in self.calls if name == endpoint]

    paginate = HttpClient.paginate


def _clinvar(**transport: Any) -> tuple[ClinVar, _Transport]:
    client = ClinVar()
    recorder = _Transport(**transport)
    client.http = recorder  # type: ignore[assignment]  # test double
    return client, recorder


# -- reading a substitution however it is written -----------------------


class TestNormalisingAProteinChange:
    """One substitution, three spellings. An agent holds the one-letter form
    and ClinVar's titles carry the three-letter one, so a comparison that
    does not reconcile them reports every mutation as novel.
    """

    @pytest.mark.parametrize(
        ("written", "expected"),
        [
            ("p.Arg214Gln", "R214Q"),
            ("Arg214Gln", "R214Q"),
            ("R214Q", "R214Q"),
            ("r214q", "R214Q"),
            ("(p.Asp145Met)", "D145M"),
            ("p.Arg214Ter", "R214*"),
            ("R214*", "R214*"),
            ("p.Arg214=", "R214="),
        ],
    )
    def test_the_spellings_agree(self, written: str, expected: str) -> None:
        assert normalise_change(written) == expected

    @pytest.mark.parametrize(
        "written", ["", "   ", "c.641G>A", "Xaa214Gln", "214Q", "R214", "deletion"]
    )
    def test_what_cannot_be_read_is_not_guessed_at(self, written: str) -> None:
        """A wrong match calls a novel mutation clinically known."""
        assert normalise_change(written) == ""

    def test_a_leading_zero_in_the_position_does_not_make_a_second_change(self) -> None:
        assert normalise_change("R0214Q") == normalise_change("R214Q")


# -- turning a summary into a variant -----------------------------------


class TestReadingASummary:
    def test_every_transcripts_numbering_is_kept(self) -> None:
        """ClinVar reports one substitution once per transcript it hits.

        Keeping only the first means a search for D145M misses the record
        that calls it D115M, which is the same change in another frame.
        """
        client, _ = _clinvar(
            esummary=_esummary(_summary("1", protein_change="R214Q, R154Q, R180Q"))
        )

        variant = client.records(["1"])[0]

        assert variant.protein_changes == ("R214Q", "R154Q", "R180Q")

    def test_a_record_with_no_protein_change_is_still_a_record(self) -> None:
        """An inversion has no substitution, and dropping it loses a variant."""
        client, _ = _clinvar(esummary=_esummary(_summary("2", protein_change="")))

        variant = client.records(["2"])[0]

        assert variant.protein_changes == ()
        assert variant.variation_id == "2"

    def test_the_review_status_travels_with_the_classification(self) -> None:
        """ "Pathogenic, no assertion criteria" and "Pathogenic, expert panel"
        are not comparable evidence, and only one of them settles anything."""
        client, _ = _clinvar(
            esummary=_esummary(
                _summary("3", significance="Pathogenic", review="reviewed by expert panel")
            )
        )

        variant = client.records(["3"])[0]

        assert variant.significance == "Pathogenic"
        assert variant.review_status == "reviewed by expert panel"

    def test_a_somatic_only_record_is_not_reported_as_unclassified(self) -> None:
        client, _ = _clinvar(
            esummary=_esummary(
                _summary("4", significance="", review="", oncogenicity="Likely oncogenic")
            )
        )

        assert client.records(["4"])[0].significance == "Likely oncogenic"

    def test_the_url_is_derived_from_the_id(self) -> None:
        assert Variant(variation_id="12345").url.endswith("/clinvar/variation/12345/")

    def test_a_record_renders_as_one_readable_line(self) -> None:
        client, _ = _clinvar(esummary=_esummary(_summary("5", significance="Pathogenic")))

        line = client.records(["5"])[0].render()

        assert "R214Q" in line
        assert "Pathogenic" in line


# -- asking the question an agent actually has --------------------------


class TestWhichOfTheseAreKnown:
    def test_an_absent_change_still_gets_an_answer(self) -> None:
        """Absence is the usual result and the one being asked about.

        A missing key would make "not reported" indistinguishable from "not
        asked about", which is the difference the whole call exists for.
        """
        client, _ = _clinvar(esummary=_esummary(_summary("1", protein_change="R214Q")))
        variants = client.records(["1"])

        answer = reported(variants, ["R214Q", "D145M"])

        assert len(answer["R214Q"]) == 1
        assert answer["D145M"] == ()

    def test_the_question_may_be_asked_in_three_letter_form(self) -> None:
        client, _ = _clinvar(esummary=_esummary(_summary("1", protein_change="R214Q")))

        answer = reported(client.records(["1"]), ["p.Arg214Gln"])

        assert len(answer["p.Arg214Gln"]) == 1

    def test_the_keys_are_the_changes_as_asked_for(self) -> None:
        """So the caller can line the answer up with its own table."""
        answer = reported([], ["p.Arg214Gln", "D145M"])

        assert list(answer) == ["p.Arg214Gln", "D145M"]

    def test_two_records_of_one_change_are_both_returned(self) -> None:
        client, _ = _clinvar(
            esummary=_esummary(
                _summary("1", protein_change="R214Q"), _summary("2", protein_change="R214Q")
            )
        )

        assert len(reported(client.records(["1", "2"]), ["R214Q"])["R214Q"]) == 2

    def test_a_change_nobody_can_read_matches_nothing_rather_than_everything(self) -> None:
        client, _ = _clinvar(esummary=_esummary(_summary("1", protein_change="")))

        assert reported(client.records(["1"]), ["not a mutation"])["not a mutation"] == ()


# -- request economy ----------------------------------------------------


class TestItDoesNotSpendARequestPerVariant:
    def test_many_ids_cost_one_summary_request(self) -> None:
        ids = [str(n) for n in range(1, 51)]
        client, transport = _clinvar(esummary=_esummary(*(_summary(i) for i in ids)))

        client.records(ids)

        assert len(transport.requests_to("esummary")) == 1

    def test_more_than_a_batch_is_split_and_no_more(self) -> None:
        ids = [str(n) for n in range(1, BATCH_SIZE + 2)]
        client, transport = _clinvar(esummary=_esummary(_summary("1")))

        client.records(ids)

        assert len(transport.requests_to("esummary")) == 2

    def test_a_gene_lookup_is_a_search_and_a_summary_not_a_summary_each(self) -> None:
        client, transport = _clinvar(
            esearch=_esearch(["1", "2", "3"]),
            esummary=_esummary(_summary("1"), _summary("2"), _summary("3")),
        )

        variants = client.gene("CDK2")

        assert len(variants) == 3
        assert len(transport.calls) == 2

    def test_a_wide_search_is_capped_and_says_so(self) -> None:
        client, _ = _clinvar(esearch=_esearch([str(n) for n in range(200)], total=50_000))

        page = client.search("TP53[gene]", max_records=200, page_size=200)

        assert page.truncated is True
        assert page.total == 50_000


# -- what it refuses ----------------------------------------------------


class TestWhatItRefuses:
    def test_an_empty_query_is_an_error(self) -> None:
        client, _ = _clinvar()
        with pytest.raises(ValueError, match="non-empty query"):
            client.search("   ")

    def test_an_empty_gene_symbol_is_an_error(self) -> None:
        client, _ = _clinvar()
        with pytest.raises(ValueError, match="symbol"):
            client.gene("")

    def test_a_non_numeric_id_is_dropped_rather_than_sent(self) -> None:
        """Entrez answers a malformed id list with an error for the whole batch."""
        client, transport = _clinvar(esummary=_esummary(_summary("1")))

        client.records(["1", "VCV000000001", ""])

        assert transport.requests_to("esummary")[0]["id"] == "1"


# -- identification and limits ------------------------------------------


class TestHowItIdentifiesItself:
    def test_every_request_carries_the_generic_tool_name(self) -> None:
        client, transport = _clinvar(esearch=_esearch(["1"]), esummary=_esummary(_summary("1")))

        client.gene("CDK2")

        assert all(params.get("tool") == "biokit" for _, params in transport.calls)

    def test_no_request_ever_carries_a_mailbox(self) -> None:
        """NCBI asks for a contact address; it is not ours to give."""
        client, transport = _clinvar(esearch=_esearch(["1"]), esummary=_esummary(_summary("1")))

        client.gene("CDK2")

        assert not any("email" in key.lower() for _, params in transport.calls for key in params)
        assert not any(
            "@" in str(value) for _, params in transport.calls for value in params.values()
        )

    def test_a_key_is_read_from_the_environment_and_raises_the_ceiling(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("NCBI_API_KEY", "not-a-real-key")

        assert ClinVar().http._limiters[HOST].min_interval == RATE_LIMIT_WITH_KEY

    def test_without_a_key_the_slower_limit_applies(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("NCBI_API_KEY", raising=False)

        assert ClinVar().http._limiters[HOST].min_interval == RATE_LIMIT_ANONYMOUS

    def test_only_ncbi_is_reachable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("NCBI_API_KEY", raising=False)

        assert set(ClinVar().http.allowed_hosts) == {HOST}

    def test_api_key_is_attached_to_outbound_requests(self) -> None:
        """Supplying an explicit api_key must send it on every E-utilities request."""
        # Arrange
        client, transport = _clinvar(esearch=_esearch(["1"]), esummary=_esummary(_summary("1")))
        client._api_key = "secret-key"

        # Act
        client.gene("CDK2")

        # Assert
        assert all(params.get("api_key") == "secret-key" for _, params in transport.calls)


def test_search_rejects_non_positive_max_records() -> None:
    """Zero or negative max_records must fail before issuing any HTTP request."""
    client, transport = _clinvar()
    with pytest.raises(ValueError, match="max_records must be positive"):
        client.search("CDK2[gene]", max_records=0)
    assert transport.calls == []


def test_search_tolerates_unparseable_total_count() -> None:
    """If ClinVar omits or returns a non-numeric count, search returns the IDs
    with total=None instead of crashing on int()."""
    # Arrange
    client, _ = _clinvar(esearch={"esearchresult": {"count": "not-a-number", "idlist": ["1", "2"]}})

    # Act
    page = client.search("CDK2[gene]")

    # Assert
    assert page.records == ["1", "2"]
    assert page.total is None
    assert page.truncated is False


def test_records_skips_non_dict_summary_entries() -> None:
    """A malformed entry for one UID must not drop valid sibling variants."""
    # Arrange
    esummary = {
        "result": {
            "uids": ["1", "2"],
            "1": _summary("1"),
            "2": "corrupt",
        }
    }
    client, _ = _clinvar(esummary=esummary)

    # Act
    variants = client.records(["1", "2"])

    # Assert
    assert [v.variation_id for v in variants] == ["1"]


def test_gene_logs_truncation_notice_when_hit_cap_is_reached(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When a gene has more variants than max_records, gene() logs the
    truncation summary so callers can see the set is partial."""
    # Arrange
    client, _ = _clinvar(
        esearch=_esearch(["1", "2"], total=5000),
        esummary=_esummary(_summary("1"), _summary("2")),
    )

    # Act
    with caplog.at_level("INFO", logger="biokit.data.variants"):
        variants = client.gene("TP53", max_records=2)

    # Assert
    assert len(variants) == 2
    assert "ClinVar TP53:" in caplog.text


class TestServerSideGeneFilters:
    """Large genes exceed max_records unfiltered; server-side clauses narrow
    the Entrez search before paging so pathogenic missense variants are not
    crowded out by thousands of nonsense, frameshift, and VUS records.
    """

    def test_unfiltered_gene_query_keeps_plain_gene_term(self) -> None:
        client, transport = _clinvar(esearch=_esearch(["1"]), esummary=_esummary(_summary("1")))

        client.gene("CDK2")

        assert transport.requests_to("esearch")[0]["term"] == "CDK2[gene]"

    @pytest.mark.parametrize(("name", "entrez"), sorted(SIGNIFICANCE_FILTERS.items()))
    def test_every_significance_filter_maps_to_clinvar_properties(
        self, name: str, entrez: str
    ) -> None:
        client, transport = _clinvar(esearch=_esearch(["1"]), esummary=_esummary(_summary("1")))

        client.gene("BRCA1", significance=name)

        assert (
            transport.requests_to("esearch")[0]["term"] == f'BRCA1[gene] AND "{entrez}"[Properties]'
        )

    @pytest.mark.parametrize(("name", "entrez"), sorted(CONSEQUENCE_FILTERS.items()))
    def test_every_consequence_filter_maps_to_molecular_consequence(
        self, name: str, entrez: str
    ) -> None:
        client, transport = _clinvar(esearch=_esearch(["1"]), esummary=_esummary(_summary("1")))

        client.gene("BRCA1", consequence=name)

        assert (
            transport.requests_to("esearch")[0]["term"]
            == f'BRCA1[gene] AND "{entrez}"[Molecular consequence]'
        )

    def test_combined_multi_value_filters_normalise_punctuation_and_case(self) -> None:
        client, transport = _clinvar(esearch=_esearch(["1"]), esummary=_esummary(_summary("1")))

        client.gene(
            "BRCA1",
            significance=("Pathogenic", "  likely_pathogenic  "),
            consequence=("missense_variant", "Non-Coding Transcript Variant"),
        )

        assert transport.requests_to("esearch")[0]["term"] == (
            'BRCA1[gene] AND ("clinsig pathogenic"[Properties]'
            ' OR "clinsig likely pathogenic"[Properties])'
            ' AND ("missense variant"[Molecular consequence]'
            ' OR "non-coding transcript variant"[Molecular consequence])'
        )

    def test_duplicate_filter_values_and_aliases_collapse_to_a_single_term(self) -> None:
        client, transport = _clinvar(esearch=_esearch(["1"]), esummary=_esummary(_summary("1")))

        client.gene(
            "BRCA1",
            significance=["vus", "Uncertain-Significance"],
            consequence=["missense", "missense variant"],
        )

        assert transport.requests_to("esearch")[0]["term"] == (
            'BRCA1[gene] AND "clinsig vus"[Properties]'
            ' AND "missense variant"[Molecular consequence]'
        )

    def test_unknown_significance_raises_before_making_requests(self) -> None:
        client, transport = _clinvar()

        with pytest.raises(ValueError, match=r"unknown significance filter.*pathogenic"):
            client.gene("BRCA1", significance="pathogenic variant")

        assert transport.calls == []

    def test_unknown_consequence_raises_before_making_requests(self) -> None:
        client, transport = _clinvar()

        with pytest.raises(ValueError, match=r"unknown consequence filter.*missense"):
            client.gene("BRCA1", consequence="stop_gained")

        assert transport.calls == []

    @pytest.mark.parametrize("bad_value", [[], "", "   "])
    def test_empty_significance_filter_raises_before_making_requests(self, bad_value: Any) -> None:
        client, transport = _clinvar()

        with pytest.raises(ValueError, match="significance filter"):
            client.gene("BRCA1", significance=bad_value)

        assert transport.calls == []

    @pytest.mark.parametrize("bad_value", [[], "", "   ", "variant"])
    def test_empty_or_bare_consequence_filter_raises_before_making_requests(
        self, bad_value: Any
    ) -> None:
        client, transport = _clinvar()

        with pytest.raises(ValueError, match="consequence filter"):
            client.gene("BRCA1", consequence=bad_value)

        assert transport.calls == []

    def test_summary_molecular_consequences_are_exposed_on_variant(self) -> None:
        client, _ = _clinvar(
            esummary=_esummary(
                _summary(
                    "10",
                    consequences=["missense variant", "", 42, "non-coding transcript variant"],
                )
            )
        )

        variant = client.records(["10"])[0]

        assert variant.consequences == ("missense variant", "non-coding transcript variant")

    def test_missing_molecular_consequence_list_defaults_to_empty_tuple(self) -> None:
        client, _ = _clinvar(esummary=_esummary(_summary("11")))

        assert client.records(["11"])[0].consequences == ()
