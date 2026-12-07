"""Tests for biokit's PubMed (E-utilities) access.

Fully offline: the HTTP transport is a recorder, so the request *count* is
observable. That matters more than usual here — the two salvaged tools were
slow because they issued one request per article, and "the output looks right"
would not have caught it.

The parsing tests use real efetch XML shapes, because the salvaged text parser
produced plausible-looking empty results from a perfectly good response.
"""

from __future__ import annotations

from typing import Any

import pytest

from biokit._http import USER_AGENT, HttpClient, HttpError
from biokit.data.pubmed import (
    ESEARCH_MAX_OFFSET,
    HOST,
    RATE_LIMIT_ANONYMOUS,
    RATE_LIMIT_WITH_KEY,
    Article,
    PubMed,
    parse_articles,
)

# -- fixtures -----------------------------------------------------------


_ARTICLES = """<?xml version="1.0" ?>
<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January 2024//EN"
 "https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_240101.dtd">
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation Status="MEDLINE" Owner="NLM">
      <PMID Version="1">31915379</PMID>
      <Article PubModel="Print-Electronic">
        <Journal>
          <ISOAbbreviation>Nature</ISOAbbreviation>
          <Title>Nature</Title>
          <JournalIssue CitedMedium="Internet">
            <Volume>577</Volume>
            <PubDate><Year>2020</Year><Month>Jan</Month></PubDate>
          </JournalIssue>
        </Journal>
        <ArticleTitle>Tecovirimat resistance in <i>Monkeypox virus</i> isolates.</ArticleTitle>
        <ELocationID EIdType="doi" ValidYN="Y">10.1038/s41586-019-1923-7</ELocationID>
        <Abstract>
          <AbstractText Label="BACKGROUND" NlmCategory="BACKGROUND">F13 is the target of <i>tecovirimat</i>.</AbstractText>
          <AbstractText Label="RESULTS" NlmCategory="RESULTS">Resistance arose at residue 277.</AbstractText>
        </Abstract>
        <AuthorList CompleteYN="Y">
          <Author ValidYN="Y"><LastName>Smith</LastName><ForeName>Jane A</ForeName></Author>
          <Author ValidYN="Y"><CollectiveName>The Poxvirus Consortium</CollectiveName></Author>
        </AuthorList>
      </Article>
    </MedlineCitation>
    <PubmedData>
      <ArticleIdList>
        <ArticleId IdType="pubmed">31915379</ArticleId>
        <ArticleId IdType="doi">10.1038/s41586-019-1923-7</ArticleId>
      </ArticleIdList>
    </PubmedData>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation Status="MEDLINE" Owner="NLM">
      <PMID Version="1">30000001</PMID>
      <Article PubModel="Print">
        <Journal>
          <Title>Journal of Virological Methods</Title>
          <JournalIssue><PubDate><MedlineDate>2019 Nov-Dec</MedlineDate></PubDate></JournalIssue>
        </Journal>
        <ArticleTitle>A structural survey of poxvirus envelope proteins.</ArticleTitle>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
  <PubmedArticle>
    <PubmedData>
      <ArticleIdList><ArticleId IdType="pubmed">40000002</ArticleId></ArticleIdList>
    </PubmedData>
  </PubmedArticle>
  <PubmedBookArticle>
    <BookDocument><PMID Version="1">99999999</PMID></BookDocument>
  </PubmedBookArticle>
</PubmedArticleSet>
"""


def _ids(start: int, count: int) -> list[str]:
    return [str(30_000_000 + start + offset) for offset in range(count)]


def _esearch(pmids: list[str], *, total: int) -> dict[str, Any]:
    return {
        "esearchresult": {
            "count": str(total),
            "retmax": str(len(pmids)),
            "idlist": list(pmids),
        }
    }


def _esummary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """esummary's JSON: an ordered uid list plus a lookup table beside it."""
    result: dict[str, Any] = {"uids": [record["uid"] for record in records]}
    for record in records:
        result[record["uid"]] = record
    return {"result": result}


def _summary_record(pmid: str, **overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "uid": pmid,
        "title": "A structural survey of poxvirus envelope proteins.",
        "source": "J Virol Methods",
        "fulljournalname": "Journal of Virological Methods",
        "pubdate": "2019 Nov-Dec",
        "authors": [{"name": "Smith JA"}, {"name": "Doe A"}],
        "elocationid": "doi: 10.1016/j.jviromet.2019.113778",
        "articleids": [{"idtype": "pubmed", "value": pmid}],
    }
    record.update(overrides)
    return record


class _Transport:
    """Stand-in for HttpClient that records every request and replays bodies.

    Each endpoint's payload may be a single value or a list replayed in call
    order, which is how multi-page and multi-batch reads are set up.
    """

    def __init__(
        self,
        *,
        esearch: Any = None,
        esummary: Any = None,
        efetch: Any = None,
    ) -> None:
        self.payloads = {"esearch": esearch, "esummary": esummary, "efetch": efetch}
        self.calls: list[tuple[str, dict[str, str]]] = []

    def _record(self, url: str, params: Any) -> Any:
        endpoint = url.rsplit("/", 1)[-1].split(".")[0]
        index = sum(1 for name, _ in self.calls if name == endpoint)
        self.calls.append((endpoint, dict(params or {})))
        payload = self.payloads[endpoint]
        if isinstance(payload, list):
            return payload[min(index, len(payload) - 1)]
        return payload

    def get_json(self, url: str, params: Any = None, **_: Any) -> Any:
        return self._record(url, params)

    def get_text(self, url: str, params: Any = None, **_: Any) -> str:
        return str(self._record(url, params) or "")

    def requests_to(self, endpoint: str) -> list[dict[str, str]]:
        return [params for name, params in self.calls if name == endpoint]

    # The cap and the truncation flag are the behaviour under test, so the
    # recorder borrows the real paginator rather than imitating it.
    paginate = HttpClient.paginate


def _pubmed(**transport_kwargs: Any) -> tuple[PubMed, _Transport]:
    client = PubMed()
    transport = _Transport(**transport_kwargs)
    client.http = transport  # type: ignore[assignment]  # test double
    return client, transport


@pytest.fixture(autouse=True)
def _no_ambient_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's own NCBI key must not change what these tests observe."""
    monkeypatch.delenv("NCBI_API_KEY", raising=False)


# -- search is capped and says so ---------------------------------------


def test_a_wide_search_is_capped_and_reports_truncation_honestly() -> None:
    # Arrange: 50,000 matches, the shape that put an entire result set into an
    # agent transcript.
    pages = [_esearch(_ids(start, 100), total=50_000) for start in (0, 100, 200)]
    client, _ = _pubmed(esearch=pages)

    # Act
    page = client.search("monkeypox", max_records=150, page_size=100)

    # Assert
    assert len(page) == 150
    assert page.total == 50_000
    assert page.truncated is True
    assert "Narrow the query" in page.summary()


def test_a_search_that_fits_is_not_marked_truncated() -> None:
    # A false "truncated" would push an agent into narrowing a complete answer.
    client, _ = _pubmed(esearch=_esearch(_ids(0, 7), total=7))

    # Act
    page = client.search("f13 tecovirimat resistance", max_records=100)

    # Assert
    assert len(page) == 7
    assert page.truncated is False
    assert page.pages_fetched == 1


def test_each_page_of_a_search_asks_for_the_next_slice() -> None:
    # Arrange: a paginator that forgot retstart would re-read page one forever
    # and still look like it was making progress.
    pages = [_esearch(_ids(start, 100), total=5_000) for start in (0, 100, 200)]
    client, transport = _pubmed(esearch=pages)

    # Act
    client.search("monkeypox", max_records=300, page_size=100)

    # Assert
    assert [params["retstart"] for params in transport.requests_to("esearch")] == [
        "0",
        "100",
        "200",
    ]


def test_a_search_never_walks_past_the_ten_thousand_record_esearch_wall() -> None:
    # Arrange: beyond 10,000 UIDs esearch errors and the history server is
    # required; walking into that reads as "no more results".
    client, transport = _pubmed(esearch=_esearch(_ids(0, 200), total=500_000))

    # Act
    page = client.search("cancer", max_records=50_000, page_size=200, max_pages=200)

    # Assert
    assert page.truncated is True
    assert len(page) <= ESEARCH_MAX_OFFSET + 1
    retstarts = [int(params["retstart"]) for params in transport.requests_to("esearch")]
    assert max(retstarts) <= ESEARCH_MAX_OFFSET


def test_a_page_budget_also_caps_a_search() -> None:
    client, transport = _pubmed(esearch=_esearch(_ids(0, 100), total=50_000))

    # Act
    page = client.search("monkeypox", max_records=10_000, page_size=100, max_pages=3)

    # Assert
    assert len(transport.requests_to("esearch")) == 3
    assert page.truncated is True
    assert page.cap_reason == "max_pages=3"


def test_an_empty_query_is_refused_before_any_request() -> None:
    # The salvaged tool would happily have searched for whitespace.
    client, transport = _pubmed(esearch=_esearch([], total=0))
    with pytest.raises(ValueError, match="non-empty query"):
        client.search("   ")
    assert transport.calls == []


def test_an_unknown_sort_order_is_refused_before_any_request() -> None:
    client, transport = _pubmed(esearch=_esearch([], total=0))
    with pytest.raises(ValueError, match="sort must be one of"):
        client.search("monkeypox", sort="newest")
    assert transport.calls == []


def test_a_query_pubmed_rejects_is_surfaced_rather_than_read_as_no_results() -> None:
    # Arrange: a syntax error and a genuinely empty result set are different
    # answers, and only one of them means "try a different query".
    client, _ = _pubmed(
        esearch={"esearchresult": {"ERROR": "Invalid field tag: ti2", "idlist": []}}
    )

    # Act / Assert
    with pytest.raises(HttpError, match="rejected the query"):
        client.search("monkeypox[ti2]")


def test_an_empty_result_set_is_an_answer_not_an_error() -> None:
    client, _ = _pubmed(esearch=_esearch([], total=0))
    page = client.search("a query that matches nothing at all")
    assert list(page) == []
    assert page.truncated is False


def test_a_date_window_is_sent_with_the_datetype_pubmed_needs() -> None:
    # PubMed silently ignores mindate/maxdate unless datetype is named, so the
    # filter would look applied and do nothing.
    client, transport = _pubmed(esearch=_esearch(_ids(0, 3), total=3))

    # Act
    client.search("monkeypox", mindate="2022", maxdate="2024")

    # Assert
    sent = transport.requests_to("esearch")[0]
    assert sent["datetype"] == "pdat"
    assert (sent["mindate"], sent["maxdate"]) == ("2022", "2024")


# -- batching ------------------------------------------------------------


def test_summaries_of_two_hundred_and_fifty_pmids_cost_two_requests_not_two_fifty() -> None:
    # Arrange: this is the whole reason the module exists in this shape.
    pmids = _ids(0, 250)
    client, transport = _pubmed(
        esummary=[
            _esummary([_summary_record(pmid) for pmid in pmids[:200]]),
            _esummary([_summary_record(pmid) for pmid in pmids[200:]]),
        ]
    )

    # Act
    articles = client.summaries(pmids)

    # Assert
    assert len(transport.requests_to("esummary")) == 2
    assert len(articles) == 250


def test_a_batch_that_fits_is_a_single_request() -> None:
    pmids = _ids(0, 150)
    client, transport = _pubmed(esummary=_esummary([_summary_record(p) for p in pmids]))

    # Act
    client.summaries(pmids)

    # Assert
    assert len(transport.requests_to("esummary")) == 1


def test_abstracts_are_batched_the_same_way() -> None:
    client, transport = _pubmed(efetch=_ARTICLES)

    # Act
    client.abstracts(_ids(0, 250))

    # Assert
    assert len(transport.requests_to("efetch")) == 2


def test_no_pmids_means_no_request_at_all() -> None:
    # An empty id list sent to efetch is an error page, not an empty result.
    client, transport = _pubmed(esummary=_esummary([]), efetch=_ARTICLES)
    assert client.summaries([]) == []
    assert client.abstracts([]) == []
    assert transport.calls == []


def test_a_repeated_pmid_is_requested_once() -> None:
    # Arrange: a duplicate becomes a double-counted citation the moment an
    # agent summarises the list.
    client, transport = _pubmed(esummary=_esummary([_summary_record("31915379")]))

    # Act
    client.summaries(["31915379", "31915379", " 31915379 "])

    # Assert
    assert transport.requests_to("esummary")[0]["id"] == "31915379"


def test_junk_identifiers_are_dropped_before_they_reach_ncbi() -> None:
    # Arrange: a DOI or a title pasted in where a PMID belongs would otherwise
    # make the whole batch fail.
    client, transport = _pubmed(esummary=_esummary([_summary_record("31915379")]))

    # Act
    client.summaries(["31915379", "10.1038/nature", "", "PMID:1"])

    # Assert
    assert transport.requests_to("esummary")[0]["id"] == "31915379"


# -- summary parsing -----------------------------------------------------


def test_summaries_carry_the_fields_a_citation_needs() -> None:
    # Arrange / Act
    client, _ = _pubmed(esummary=_esummary([_summary_record("31915379")]))
    article = client.summaries(["31915379"])[0]

    # Assert
    assert article.pmid == "31915379"
    assert article.journal == "Journal of Virological Methods"
    assert article.year == 2019
    assert article.authors == ("Smith JA", "Doe A")
    assert article.doi == "10.1016/j.jviromet.2019.113778"
    assert article.url == "https://pubmed.ncbi.nlm.nih.gov/31915379/"


def test_summaries_keep_the_order_pubmed_returned() -> None:
    # Arrange: the JSON body is a dict, so iterating it instead of "uids"
    # would silently reorder a relevance-sorted result.
    pmids = ["31915379", "30000001", "29999999"]
    client, _ = _pubmed(esummary=_esummary([_summary_record(p) for p in pmids]))

    # Act
    articles = client.summaries(pmids)

    # Assert
    assert [article.pmid for article in articles] == pmids


def test_a_doi_is_recovered_from_the_article_id_list_when_elocationid_has_none() -> None:
    # Arrange: PubMed reports the DOI in either place depending on the record.
    record = _summary_record(
        "31915379",
        elocationid="pii: S0166-0934(19)30234-1",
        articleids=[{"idtype": "doi", "value": "10.1016/j.jviromet.2019.113778"}],
    )
    client, _ = _pubmed(esummary=_esummary([record]))

    # Act / Assert
    assert client.summaries(["31915379"])[0].doi == "10.1016/j.jviromet.2019.113778"


def test_a_record_with_no_doi_reports_an_empty_one_rather_than_a_fragment() -> None:
    # "pii: S0166..." is not a DOI, and a citation built from it is wrong.
    record = _summary_record("31915379", elocationid="pii: S0166-0934", articleids=[])
    client, _ = _pubmed(esummary=_esummary([record]))
    assert client.summaries(["31915379"])[0].doi == ""


def test_a_summary_without_a_parseable_date_reports_no_year() -> None:
    # Inventing a year would put a wrong date in a citation.
    record = _summary_record("31915379", pubdate="", epubdate="")
    client, _ = _pubmed(esummary=_esummary([record]))
    assert client.summaries(["31915379"])[0].year is None


# -- efetch parsing ------------------------------------------------------


def test_a_full_record_is_parsed_from_real_efetch_xml() -> None:
    # Act
    articles = parse_articles(_ARTICLES)

    # Assert
    first = articles[0]
    assert first.pmid == "31915379"
    assert first.journal == "Nature"
    assert first.year == 2020
    assert first.doi == "10.1038/s41586-019-1923-7"
    assert first.authors == ("Jane A Smith", "The Poxvirus Consortium")


def test_an_abstract_interrupted_by_markup_is_kept_whole() -> None:
    # Arrange: the salvaged parser read element.text, which stops at the first
    # nested <i>, so a structured abstract was truncated to its opening clause
    # and the truncation was invisible downstream.
    abstract = parse_articles(_ARTICLES)[0].abstract

    # Assert
    assert "tecovirimat" in abstract
    assert "Resistance arose at residue 277" in abstract


def test_structured_abstract_labels_are_preserved() -> None:
    # Without the labels, "Resistance arose" reads as a background claim.
    abstract = parse_articles(_ARTICLES)[0].abstract
    assert abstract.startswith("BACKGROUND:")
    assert "RESULTS:" in abstract


def test_a_title_containing_markup_is_flattened_to_plain_text() -> None:
    title = parse_articles(_ARTICLES)[0].title
    assert title == "Tecovirimat resistance in Monkeypox virus isolates."


def test_a_year_is_recovered_from_a_free_text_medline_date() -> None:
    # "2019 Nov-Dec" has no <Year> element at all.
    assert parse_articles(_ARTICLES)[1].year == 2019


def test_an_article_with_no_abstract_parses_with_an_empty_one() -> None:
    # Not every PubMed record has an abstract; that must not lose the citation.
    second = parse_articles(_ARTICLES)[1]
    assert second.abstract == ""
    assert second.title.startswith("A structural survey")


def test_a_record_without_a_medline_citation_is_skipped_not_fatal() -> None:
    # Arrange: deleted and book records come back inside the same set. One odd
    # record must not cost the other 199 in the batch.
    articles = parse_articles(_ARTICLES)

    # Assert
    assert [article.pmid for article in articles] == ["31915379", "30000001"]


def test_ncbis_doctype_declaration_does_not_stop_the_safe_parser() -> None:
    # defusedxml must allow the declared DTD while refusing to resolve anything
    # external; forbidding DTDs outright breaks every efetch response.
    assert "<!DOCTYPE PubmedArticleSet" in _ARTICLES
    assert parse_articles(_ARTICLES), "the real response shape must parse"


def test_an_empty_efetch_body_is_rejected_rather_than_read_as_no_articles() -> None:
    # Reporting "no literature" for a failed download is the worst answer to a
    # literature question.
    with pytest.raises(HttpError, match="empty efetch body"):
        parse_articles("  ")


def test_a_malformed_efetch_body_is_a_clear_error_not_a_traceback() -> None:
    with pytest.raises(HttpError, match="Could not parse"):
        parse_articles("<PubmedArticleSet><PubmedArticle>")


def test_an_article_url_is_derived_from_its_pmid() -> None:
    # Stored separately, a URL can drift away from the record it labels.
    assert Article(pmid="12345").url == "https://pubmed.ncbi.nlm.nih.gov/12345/"


# -- identification, secrets and rate limits -----------------------------


def test_no_request_ever_carries_an_email_or_other_personal_identifier() -> None:
    # Arrange: NCBI asks for tool and email; only the non-identifying half of
    # that request is honoured, deliberately.
    client, transport = _pubmed(
        esearch=_esearch(["31915379"], total=1),
        esummary=_esummary([_summary_record("31915379")]),
        efetch=_ARTICLES,
    )

    # Act — exercise every endpoint the module can reach.
    client.search("monkeypox")
    client.summaries(["31915379"])
    client.abstracts(["31915379"])

    # Assert
    assert transport.calls
    for _, sent in transport.calls:
        assert sent["tool"] == "biokit"
        assert not any(key.lower() == "email" for key in sent)
        assert not any("@" in str(value) for value in sent.values())
    assert "@" not in USER_AGENT, "the shared User-Agent must not carry a mailbox either"


def test_an_api_key_is_taken_from_the_environment_and_sent_as_a_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    monkeypatch.setenv("NCBI_API_KEY", "test-key-not-a-real-one")
    client, transport = _pubmed(esearch=_esearch(["31915379"], total=1))

    # Act
    client.search("monkeypox")

    # Assert
    assert transport.requests_to("esearch")[0]["api_key"] == "test-key-not-a-real-one"


def test_no_api_key_parameter_is_sent_when_the_environment_has_none() -> None:
    # An empty api_key is an error at NCBI, not a no-op.
    client, transport = _pubmed(esearch=_esearch(["31915379"], total=1))
    client.search("monkeypox")
    assert "api_key" not in transport.requests_to("esearch")[0]


def test_the_request_spacing_follows_ncbis_three_per_second_limit_without_a_key() -> None:
    # Arrange / Act
    limiter = PubMed().http._limiters[HOST]

    # Assert
    assert limiter.min_interval == RATE_LIMIT_ANONYMOUS
    assert limiter.min_interval >= 1 / 3


def test_an_api_key_raises_the_spacing_to_ncbis_ten_per_second_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange: paying the 3/s tax with a key in hand wastes two thirds of the
    # allowance on every literature sweep.
    monkeypatch.setenv("NCBI_API_KEY", "test-key-not-a-real-one")

    # Act
    limiter = PubMed().http._limiters[HOST]

    # Assert
    assert limiter.min_interval == RATE_LIMIT_WITH_KEY
    assert limiter.min_interval >= 1 / 10


# -- additional edge cases ----------------------------------------------


def test_search_rejects_non_positive_max_records() -> None:
    """A zero or negative record cap is a caller mistake and must fail fast."""
    client, _ = _pubmed()
    with pytest.raises(ValueError, match="max_records must be positive"):
        client.search("cancer", max_records=0)


def test_summaries_skips_non_dict_entries_in_result_table() -> None:
    """If NCBI's result dict omits or corrupts one UID entry, valid siblings
    still come back."""
    # Arrange
    payload = {
        "result": {
            "uids": ["31915379", "99999999"],
            "31915379": _summary_record("31915379"),
            "99999999": "not-a-record",
        }
    }
    client, _ = _pubmed(esummary=payload)

    # Act
    articles = client.summaries(["31915379", "99999999"])

    # Assert
    assert [a.pmid for a in articles] == ["31915379"]


def test_xml_parser_handles_missing_pmid_missing_article_elocation_doi_and_blank_fields() -> None:
    """Real PubMed XML includes stub citations, ELocationID DOIs, blank abstract
    sections, unnamed authors, and records without titles or dates."""
    # Arrange
    xml = """\
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>   </PMID>
    </MedlineCitation>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>1001</PMID>
    </MedlineCitation>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>1002</PMID>
      <Article>
        <Journal>
          <Title>Stub Journal</Title>
        </Journal>
        <Abstract>
          <AbstractText Label="EMPTY">   </AbstractText>
          <AbstractText>Kept text.</AbstractText>
        </Abstract>
        <AuthorList>
          <Author><ForeName>Orphan</ForeName></Author>
          <Author><LastName>Curie</LastName><ForeName>Marie</ForeName></Author>
        </AuthorList>
        <ELocationID EIdType="pii">S1234</ELocationID>
        <ELocationID EIdType="doi">10.5555/eloc.2026</ELocationID>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""

    # Act
    articles = parse_articles(xml)

    # Assert
    assert [a.pmid for a in articles] == ["1001", "1002"]
    assert articles[0] == Article(pmid="1001")
    second = articles[1]
    assert second.title == ""
    assert second.year is None
    assert second.abstract == "Kept text."
    assert second.authors == ("Marie Curie",)
    assert second.doi == "10.5555/eloc.2026"
