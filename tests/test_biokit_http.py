"""Tests for the shared biokit HTTP core.

The pagination-cap tests are the ones that matter: an uncapped paginated read
is what turned one benchmark task into 1,925 requests and a 10.5M-token request
against a 1M-token model, and another into 16,000 records for a task needing
100 molecules.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

import pytest

from biokit._http import CACHE_FOREVER, HttpClient, HttpError, Page


@pytest.fixture
def client(tmp_path: Path) -> HttpClient:
    return HttpClient(allowed_hosts=["www.ebi.ac.uk"], cache_dir=tmp_path)


def _pager(total: int, page_size: int, calls: list[int] | None = None) -> Any:
    """Build a fetch_page callable over a synthetic result set of *total* rows."""

    def fetch(page: int) -> tuple[list[int], int | None, bool]:
        if calls is not None:
            calls.append(page)
        start = page * page_size
        rows = list(range(start, min(start + page_size, total)))
        return rows, total, start + page_size < total

    return fetch


# -- pagination caps ----------------------------------------------------


def test_a_complete_result_set_is_not_marked_truncated(client: HttpClient) -> None:
    # Arrange: 25 rows over pages of 10 — finishes well inside both caps.
    # Act
    page = client.paginate(_pager(total=25, page_size=10), max_records=1000, max_pages=20)

    # Assert
    assert len(page) == 25
    assert page.truncated is False
    assert page.cap_reason is None


def test_max_records_stops_the_read_and_reports_truncation(client: HttpClient) -> None:
    # Arrange: the shape of the ChEMBL walk that killed task 2.
    calls: list[int] = []

    # Act
    page = client.paginate(
        _pager(total=4_000_000, page_size=100, calls=calls), max_records=250, max_pages=100
    )

    # Assert
    assert len(page) == 250
    assert page.truncated is True
    assert "max_records=250" in (page.cap_reason or "")
    assert len(calls) == 3, "must stop fetching as soon as the cap is reached"


def test_max_pages_stops_the_read_and_reports_truncation(client: HttpClient) -> None:
    # Act
    page = client.paginate(_pager(total=10_000, page_size=10), max_records=10_000, max_pages=4)

    # Assert
    assert page.pages_fetched == 4
    assert page.truncated is True
    assert "max_pages=4" in (page.cap_reason or "")


def test_truncated_summary_tells_the_caller_to_narrow_the_query(client: HttpClient) -> None:
    # Act
    page = client.paginate(_pager(total=16_000, page_size=1000), max_records=100, max_pages=20)
    summary = page.summary()

    # Assert — this string is what a model sees, so it must say what to do.
    assert "TRUNCATED" in summary
    assert "16,000" in summary
    assert "Narrow the query" in summary


def test_untruncated_summary_does_not_cry_wolf(client: HttpClient) -> None:
    # Act
    summary = client.paginate(_pager(total=5, page_size=10)).summary()

    # Assert
    assert "TRUNCATED" not in summary
    assert "5 records" in summary


def test_exactly_filling_the_cap_without_more_data_is_not_truncation(
    client: HttpClient,
) -> None:
    # Arrange: 100 rows, cap of 100 — complete, not cut short.
    # Act
    page = client.paginate(_pager(total=100, page_size=50), max_records=100)

    # Assert
    assert len(page) == 100
    assert page.truncated is False


def test_paginate_rejects_nonsense_caps(client: HttpClient) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        client.paginate(_pager(total=1, page_size=1), max_records=0)
    with pytest.raises(ValueError, match="must be positive"):
        client.paginate(_pager(total=1, page_size=1), max_pages=0)


def test_page_is_iterable_and_sized(client: HttpClient) -> None:
    # Act
    page = client.paginate(_pager(total=3, page_size=5))

    # Assert
    assert list(page) == [0, 1, 2]
    assert len(page) == 3


def test_page_without_a_reported_total_still_summarises(client: HttpClient) -> None:
    # Arrange: some endpoints do not report a total.
    def fetch(page: int) -> tuple[list[int], None, bool]:
        return [1, 2], None, False

    # Act
    page = client.paginate(fetch)

    # Assert
    assert page.total is None
    assert "unknown" in page.summary()


# -- URL policy ---------------------------------------------------------


def test_plain_http_is_refused(client: HttpClient) -> None:
    with pytest.raises(HttpError, match="HTTPS"):
        client.get_json("http://www.ebi.ac.uk/chembl")


def test_a_host_outside_the_allowlist_is_refused(client: HttpClient) -> None:
    with pytest.raises(HttpError, match="allowed hosts"):
        client.get_json("https://evil.example.com/steal")


def test_credentials_in_the_url_are_refused(client: HttpClient) -> None:
    with pytest.raises(HttpError):
        client.get_json("https://user:pw@www.ebi.ac.uk/chembl")


def test_a_nonstandard_port_is_refused(client: HttpClient) -> None:
    with pytest.raises(HttpError):
        client.get_json("https://www.ebi.ac.uk:8443/chembl")


def test_the_error_names_the_allowed_hosts(client: HttpClient) -> None:
    # A rejection an agent can act on must say what *is* allowed.
    with pytest.raises(HttpError, match=re.escape("www.ebi.ac.uk")):
        client.get_json("https://nope.example.com/x")


# -- retry policy -------------------------------------------------------


def test_retry_after_header_is_preferred_over_backoff(monkeypatch: Any) -> None:
    # Arrange
    slept: list[float] = []
    monkeypatch.setattr("biokit._http.time.sleep", slept.append)

    # Act
    HttpClient._sleep_before_retry(attempt=1, retry_after="7", deadline=float("inf"))

    # Assert
    assert slept == [7.0]


def test_a_malformed_retry_after_falls_back_to_backoff(monkeypatch: Any) -> None:
    # Arrange
    slept: list[float] = []
    monkeypatch.setattr("biokit._http.time.sleep", slept.append)

    # Act
    HttpClient._sleep_before_retry(attempt=1, retry_after="soon", deadline=float("inf"))

    # Assert
    assert slept
    assert 0 < slept[0] <= 30


def test_backoff_never_sleeps_past_the_deadline(monkeypatch: Any) -> None:
    # Arrange
    slept: list[float] = []
    monkeypatch.setattr("biokit._http.time.sleep", slept.append)

    # Act — a 60s Retry-After with only ~1s of budget left.
    HttpClient._sleep_before_retry(
        attempt=1, retry_after="60", deadline=__import__("time").monotonic() + 1.0
    )

    # Assert
    assert slept
    assert slept[0] <= 1.0


def test_an_expired_deadline_sleeps_not_at_all(monkeypatch: Any) -> None:
    # Arrange
    slept: list[float] = []
    monkeypatch.setattr("biokit._http.time.sleep", slept.append)

    # Act
    HttpClient._sleep_before_retry(attempt=1, retry_after="60", deadline=0.0)

    # Assert
    assert slept == []


# -- caching ------------------------------------------------------------


def test_cache_round_trips_a_payload(tmp_path: Path) -> None:
    # Arrange
    client = HttpClient(allowed_hosts=["www.ebi.ac.uk"], cache_dir=tmp_path)
    path = client._cache_path("GET", "https://www.ebi.ac.uk/x", {"a": 1})
    assert path is not None

    # Act
    client._cache_write(path, {"hello": "world"})

    # Assert
    assert client._cache_read(path, ttl=3600) == {"hello": "world"}
    assert client._cache_read(path, ttl=CACHE_FOREVER) == {"hello": "world"}


def test_cache_entries_expire(tmp_path: Path) -> None:
    # Arrange
    client = HttpClient(allowed_hosts=["www.ebi.ac.uk"], cache_dir=tmp_path)
    path = client._cache_path("GET", "https://www.ebi.ac.uk/x", None)
    assert path is not None
    client._cache_write(path, {"v": 1})

    # Act / Assert — a zero TTL means anything already written is stale.
    assert client._cache_read(path, ttl=0.0) is None


def test_differing_params_get_distinct_cache_keys(tmp_path: Path) -> None:
    # Arrange
    client = HttpClient(allowed_hosts=["www.ebi.ac.uk"], cache_dir=tmp_path)

    # Act
    first = client._cache_path("GET", "https://www.ebi.ac.uk/x", {"page": 1})
    second = client._cache_path("GET", "https://www.ebi.ac.uk/x", {"page": 2})

    # Assert
    assert first != second


def test_caching_is_off_without_a_cache_dir() -> None:
    # Arrange
    client = HttpClient(allowed_hosts=["www.ebi.ac.uk"])

    # Act / Assert
    assert client._cache_path("GET", "https://www.ebi.ac.uk/x", None) is None


def test_a_corrupt_cache_entry_is_ignored_rather_than_raising(tmp_path: Path) -> None:
    # Arrange
    client = HttpClient(allowed_hosts=["www.ebi.ac.uk"], cache_dir=tmp_path)
    path = client._cache_path("GET", "https://www.ebi.ac.uk/x", None)
    assert path is not None
    path.write_text("{not json", encoding="utf-8")

    # Act / Assert
    assert client._cache_read(path, ttl=CACHE_FOREVER) is None


def test_caching_is_opt_in_per_request(tmp_path: Path) -> None:
    # Arrange: a cached status poll replayed after the job finished is how a
    # long-running BLAST search would never be seen to complete.
    client = HttpClient(allowed_hosts=["www.ebi.ac.uk"], cache_dir=tmp_path)
    path = client._cache_path("GET", "https://www.ebi.ac.uk/x", None)
    assert path is not None
    client._cache_write(path, {"status": "WAITING"})

    # Act / Assert — no TTL means no hit, even though the entry is on disk.
    assert client._cache_read(path, ttl=None) is None


def test_page_rows_is_the_same_list_as_records() -> None:
    records = [{"id": 1}, {"id": 2}]

    page = Page(records=records)

    assert page.rows is records


def test_page_defaults_are_an_empty_untruncated_result() -> None:
    # Act
    page = Page(records=[])

    # Assert
    assert len(page) == 0
    assert not page.truncated
