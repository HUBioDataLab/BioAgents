"""PubMed access through NCBI E-utilities: esearch, esummary, efetch.

Two salvaged tools covered this ground and neither survives contact with the
benchmark:

- ``bioagents/tools/literature_tools.py`` searched and then fetched *every*
  matching record's XML into the transcript, truncating each abstract to 500
  characters on the way out. Unbounded in, lossy out. Here :func:`PubMed.search`
  goes through :meth:`~biokit._http.HttpClient.paginate`, so a wide query comes
  back capped and honestly marked ``truncated`` instead of quietly looking
  complete, and abstracts are not trimmed — the caller decides.
- ``bioagents/tools/custom_tools/pubmed_search_abstracts.py`` parsed efetch's
  *plain-text* rendering with regexes, recovering the PMID from any line that
  was 6 to 9 bare digits. efetch's text format writes ``PMID: 31915379 [Indexed for
  MEDLINE]``, never a bare number, so that branch essentially never fires and
  the tool reports zero results beside a file full of abstracts. XML, parsed
  with ``defusedxml``, is used here instead.

Both reads are **batched**: one esummary or efetch request per 200 PMIDs, not
one per PMID. A 100-article search costs two requests.

Identification and rate limits follow the same rules as
:mod:`biokit.data.blast`: a generic ``tool=biokit`` and never an email or any
other personal detail; ``NCBI_API_KEY`` read from the environment when present,
which also raises the request ceiling from 3/s to 10/s.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING, Any

# defusedxml ships no type stubs.
from defusedxml import ElementTree as DefusedET  # type: ignore[import-untyped]

from biokit._http import HttpClient, HttpError, Page

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

logger = logging.getLogger(__name__)

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
HOST = "eutils.ncbi.nlm.nih.gov"

#: Generic client identifier sent as ``tool``. Never a person, never a mailbox.
TOOL_NAME = "biokit"

#: NCBI allows 3 requests/second without an API key and 10/second with one.
#: Spacing is a touch wider than the arithmetic minimum because the limit is
#: enforced server-side and a 429 costs more than the margin does.
RATE_LIMIT_ANONYMOUS = 0.34
RATE_LIMIT_WITH_KEY = 0.11

#: PMIDs per esummary/efetch request. NCBI's documented GET ceiling is 200;
#: past that the ids must be POSTed or stored on the history server.
BATCH_SIZE = 200

DEFAULT_MAX_RECORDS = 100
DEFAULT_PAGE_SIZE = 100
MAX_PAGE_SIZE = 200
DEFAULT_MAX_PAGES = 10

#: esearch can only walk the first 10,000 UIDs of a result set; beyond that it
#: errors and the history server is required. Stopping here keeps the failure
#: from looking like "no more results".
ESEARCH_MAX_OFFSET = 9_999

#: Literature is append-only on this timescale, so a day-old answer is fine and
#: a re-run of a benchmark task costs nothing.
CACHE_TTL = 86_400.0

VALID_SORTS = frozenset({"relevance", "pub_date", "Author", "JournalName"})

_PMID_RE = re.compile(r"^\d+$")
_YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2})\b")
_DOI_PREFIX_RE = re.compile(r"^\s*doi:\s*", re.IGNORECASE)


@dataclass(frozen=True)
class Article:
    """One PubMed record, flattened to the fields a citation needs.

    Attributes:
        pmid: PubMed identifier, as a string — leading zeros never appear but
            PMIDs are identifiers, not quantities.
        title: Article title, with any inline markup flattened to text.
        abstract: Full abstract, section labels included, or ``""``.
        journal: Full journal title when PubMed gives one.
        year: Publication year, or ``None`` when the record carries only a
            non-numeric date.
        authors: Author names, in order.
        doi: Digital object identifier, or ``""``.
    """

    pmid: str
    title: str = ""
    abstract: str = ""
    journal: str = ""
    year: int | None = None
    authors: tuple[str, ...] = ()
    doi: str = ""

    @property
    def url(self) -> str:
        """Canonical PubMed URL.

        Derived rather than stored: a URL field can drift away from its own
        PMID when records are merged, and a wrong citation link is worse than
        no link.
        """
        return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"


class PubMed:
    """Client for NCBI E-utilities over PubMed."""

    def __init__(self, cache_dir: Path | str | None = None, *, api_key: str | None = None) -> None:
        """
        Args:
            cache_dir: Where to cache responses. Unlike BLAST status polls,
                every read here is idempotent, so caching is safe and makes a
                re-run free.
            api_key: Overrides ``NCBI_API_KEY`` from the environment. Supplying
                one raises the request ceiling from 3/s to 10/s.
        """
        # os.getenv, never a literal. The value only ever travels as a query
        # parameter, which HttpClient keeps out of its log lines and messages.
        self._api_key = api_key or os.getenv("NCBI_API_KEY") or None
        interval = RATE_LIMIT_WITH_KEY if self._api_key else RATE_LIMIT_ANONYMOUS
        self.http = HttpClient(
            allowed_hosts=[HOST], cache_dir=cache_dir, rate_limits={HOST: interval}
        )

    # -- search ---------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        max_records: int = DEFAULT_MAX_RECORDS,
        sort: str = "relevance",
        page_size: int = DEFAULT_PAGE_SIZE,
        max_pages: int = DEFAULT_MAX_PAGES,
        mindate: str | None = None,
        maxdate: str | None = None,
    ) -> Page:
        """Search PubMed and return a capped page of PMIDs.

        Args:
            query: PubMed query syntax, e.g. ``monkeypox AND (vaccine[ti])``.
            sort: One of :data:`VALID_SORTS`.
            max_records: Hard cap on PMIDs returned. The result says whether it
                was hit, so a caller that wants more narrows the query rather
                than paginating into a 10M-token transcript.
            page_size: PMIDs per request, at most :data:`MAX_PAGE_SIZE`.
            max_pages: Hard cap on requests issued.
            mindate: Optional lower bound, ``YYYY`` or ``YYYY/MM/DD``.
            maxdate: Optional upper bound, same format.

        Returns:
            A :class:`~biokit._http.Page` of PMID strings whose ``total`` is the
            full match count PubMed reports.

        Raises:
            ValueError: for an empty query or an unknown sort order.
            HttpError: when PubMed reports a problem with the query itself.
        """
        term = str(query or "").strip()
        if not term:
            raise ValueError("search requires a non-empty query")
        if sort not in VALID_SORTS:
            raise ValueError(f"sort must be one of {sorted(VALID_SORTS)}, not {sort!r}")
        if max_records <= 0:
            raise ValueError("max_records must be positive")
        # Capped at the esearch wall rather than walked into it: stopping
        # because the server refused is reported by Page as truncation, which
        # is the honest answer, instead of looking like the end of the results.
        wanted = min(int(max_records), ESEARCH_MAX_OFFSET + 1)
        size = max(1, min(int(page_size), MAX_PAGE_SIZE, wanted))

        def fetch(page_index: int) -> tuple[list[Any], int | None, bool]:
            start = page_index * size
            params = {
                "db": "pubmed",
                "term": term,
                "retmode": "json",
                "retmax": str(size),
                "retstart": str(start),
                "sort": sort,
            }
            if mindate or maxdate:
                # PubMed ignores mindate/maxdate unless datetype is named.
                params["datetype"] = "pdat"
                params["mindate"] = mindate or "1800"
                params["maxdate"] = maxdate or "3000"

            data = self.http.get_json(
                f"{EUTILS_BASE}/esearch.fcgi", self._identified(params), cache_ttl=CACHE_TTL
            )
            result = (data or {}).get("esearchresult") or {}
            problem = result.get("ERROR") or (result.get("errorlist") or {}).get("phrasesnotfound")
            if problem and not result.get("idlist"):
                raise HttpError(f"PubMed rejected the query {term!r}: {problem}")

            pmids = [str(value) for value in result.get("idlist") or []]
            total = _as_int(result.get("count"))
            next_start = start + len(pmids)
            has_more = (
                bool(pmids)
                and next_start <= ESEARCH_MAX_OFFSET
                and (total is None or next_start < total)
            )
            return list(pmids), total, has_more

        return self.http.paginate(fetch, max_records=wanted, max_pages=max_pages)

    # -- records --------------------------------------------------------

    def summaries(self, pmids: Sequence[str]) -> list[Article]:
        """Fetch citation metadata for many PMIDs, batched.

        One request per :data:`BATCH_SIZE` identifiers. No abstracts: esummary
        does not carry them, and asking for them per article is what made the
        salvaged tools slow. Use :meth:`abstracts` when the text is needed.

        Returns:
            Articles in the order PubMed returns them, which follows the ids as
            given. Identifiers PubMed does not know are simply absent.
        """
        articles: list[Article] = []
        for chunk in _chunks(_clean_pmids(pmids)):
            data = self.http.get_json(
                f"{EUTILS_BASE}/esummary.fcgi",
                self._identified({"db": "pubmed", "id": ",".join(chunk), "retmode": "json"}),
                cache_ttl=CACHE_TTL,
            )
            result = (data or {}).get("result") or {}
            # "uids" preserves order; the rest of the object is a lookup table
            # that also holds the "uids" key itself.
            for pmid in result.get("uids") or []:
                record = result.get(str(pmid))
                if isinstance(record, dict):
                    articles.append(_article_from_summary(record))
        return articles

    def abstracts(self, pmids: Sequence[str]) -> list[Article]:
        """Fetch full records, abstracts included, for many PMIDs, batched.

        One efetch request per :data:`BATCH_SIZE` identifiers, parsed from XML
        rather than from the text rendering — see the module docstring for what
        the text parser actually did.
        """
        articles: list[Article] = []
        for chunk in _chunks(_clean_pmids(pmids)):
            xml_text = self.http.get_text(
                f"{EUTILS_BASE}/efetch.fcgi",
                self._identified(
                    {
                        "db": "pubmed",
                        "id": ",".join(chunk),
                        "retmode": "xml",
                        "rettype": "abstract",
                    }
                ),
                cache_ttl=CACHE_TTL,
            )
            articles.extend(parse_articles(xml_text))
        return articles

    # -- internals ------------------------------------------------------

    def _identified(self, params: dict[str, str]) -> dict[str, str]:
        """Attach the generic client identifier, and a key only if we have one."""
        out = {**params, "tool": TOOL_NAME}
        if self._api_key:
            out["api_key"] = self._api_key
        return out


# -- parsing ------------------------------------------------------------


def parse_articles(xml_text: str) -> list[Article]:
    """Parse an efetch PubMed XML document into :class:`Article` records.

    Raises:
        HttpError: when the body is empty or is not a PubMed article set.
    """
    if not xml_text.strip():
        raise HttpError("NCBI returned an empty efetch body")

    root = _parse_xml(xml_text)
    articles: list[Article] = []
    for element in root.iter("PubmedArticle"):
        article = _article_from_xml(element)
        if article is not None:
            articles.append(article)
    return articles


def _article_from_xml(element: Any) -> Article | None:
    """Build an :class:`Article` from one ``<PubmedArticle>``, or None."""
    citation = element.find("MedlineCitation")
    if citation is None:
        # PubmedBookArticle and deleted records have no MedlineCitation. Skip
        # rather than raise: one odd record must not lose the other 199.
        return None
    pmid = (citation.findtext("PMID") or "").strip()
    if not pmid:
        return None

    article = citation.find("Article")
    if article is None:
        return Article(pmid=pmid)

    journal = article.findtext("Journal/Title") or article.findtext("Journal/ISOAbbreviation")
    return Article(
        pmid=pmid,
        title=_flatten(article.find("ArticleTitle")),
        abstract=_abstract_text(article.find("Abstract")),
        journal=(journal or "").strip(),
        year=_publication_year(article.find("Journal/JournalIssue/PubDate")),
        authors=_authors(article),
        doi=_doi_from_xml(element, article),
    )


def _article_from_summary(record: dict[str, Any]) -> Article:
    """Build an :class:`Article` from one esummary JSON record."""
    journal = record.get("fulljournalname") or record.get("source") or ""
    authors = tuple(
        str(author.get("name")).strip()
        for author in record.get("authors") or []
        if isinstance(author, dict) and author.get("name")
    )
    return Article(
        pmid=str(record.get("uid") or "").strip(),
        title=" ".join(str(record.get("title") or "").split()),
        journal=str(journal).strip(),
        year=_year_in(str(record.get("pubdate") or record.get("epubdate") or "")),
        authors=authors,
        doi=_doi_from_summary(record),
    )


def _doi_from_summary(record: dict[str, Any]) -> str:
    """DOI from esummary, which reports it in either of two places."""
    for entry in record.get("articleids") or []:
        if isinstance(entry, dict) and str(entry.get("idtype")).lower() == "doi":
            return str(entry.get("value") or "").strip()
    # elocationid looks like "doi: 10.1038/s41586-019-1923-7".
    elocation = str(record.get("elocationid") or "")
    if "10." in elocation:
        return _DOI_PREFIX_RE.sub("", elocation).strip()
    return ""


def _doi_from_xml(element: Any, article: Any) -> str:
    """DOI from efetch XML, preferring the structured ArticleIdList."""
    for identifier in element.findall(".//ArticleId"):
        if (identifier.get("IdType") or "").lower() == "doi":
            return (identifier.text or "").strip()
    for elocation in article.findall("ELocationID"):
        if (elocation.get("EIdType") or "").lower() == "doi":
            return (elocation.text or "").strip()
    return ""


def _authors(article: Any) -> tuple[str, ...]:
    """Author names as ``Forename Lastname``, falling back to CollectiveName."""
    names: list[str] = []
    for author in article.findall("AuthorList/Author"):
        last = (author.findtext("LastName") or "").strip()
        fore = (author.findtext("ForeName") or "").strip()
        collective = (author.findtext("CollectiveName") or "").strip()
        if last:
            names.append(f"{fore} {last}".strip())
        elif collective:
            names.append(collective)
    return tuple(names)


def _abstract_text(abstract: Any) -> str:
    """Join an abstract's sections, keeping their labels.

    Each ``<AbstractText>`` is flattened with ``itertext``. The salvaged tool
    read ``element.text``, which stops at the first nested ``<i>`` or ``<sup>``
    and silently returned the leading fragment of the abstract as the whole of
    it.
    """
    if abstract is None:
        return ""
    parts: list[str] = []
    for node in abstract.findall("AbstractText"):
        text = _flatten(node)
        if not text:
            continue
        label = (node.get("Label") or "").strip()
        parts.append(f"{label}: {text}" if label else text)
    return " ".join(parts)


def _publication_year(pub_date: Any) -> int | None:
    """Year from a ``<PubDate>``, which is ``<Year>`` or a free-text MedlineDate."""
    if pub_date is None:
        return None
    year = _as_int(pub_date.findtext("Year"))
    if year is not None:
        return year
    # MedlineDate holds things like "2019 Nov-Dec" or "1998 Winter".
    return _year_in(pub_date.findtext("MedlineDate") or "")


def _flatten(element: Any) -> str:
    """All text under *element*, markup removed and whitespace collapsed."""
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())


def _year_in(text: str) -> int | None:
    """First four-digit year in *text*, if it has one."""
    match = _YEAR_RE.search(text)
    return int(match.group(1)) if match else None


def _clean_pmids(pmids: Sequence[str]) -> list[str]:
    """Normalise identifiers, drop non-numeric ones, de-duplicate in order.

    A repeated PMID would otherwise be fetched and returned twice, which turns
    into a double-counted citation the moment an agent summarises the list.
    """
    out: list[str] = []
    seen: set[str] = set()
    for value in pmids or []:
        pmid = str(value).strip()
        if not _PMID_RE.match(pmid) or pmid in seen:
            continue
        seen.add(pmid)
        out.append(pmid)
    return out


def _chunks(pmids: list[str]) -> Iterable[tuple[str, ...]]:
    """Split identifiers into batched requests; nothing in, nothing requested."""
    return batched(pmids, BATCH_SIZE) if pmids else ()


def _parse_xml(xml_text: str) -> Any:
    """Parse untrusted XML with external entity resolution disabled.

    ``xml.etree`` is banned here: efetch declares the PubMed DTD, and an
    entity-expansion payload in a spoofed or corrupted response would be
    expanded by the stdlib parser without complaint.
    """
    try:
        return DefusedET.fromstring(
            xml_text, forbid_dtd=False, forbid_entities=True, forbid_external=True
        )
    except Exception as exc:  # defusedxml raises several unrelated types
        raise HttpError(
            f"Could not parse the PubMed efetch response: {exc}. The body was "
            "probably an error page rather than XML."
        ) from exc


def _as_int(value: Any) -> int | None:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None
