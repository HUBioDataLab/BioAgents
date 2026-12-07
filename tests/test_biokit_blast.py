"""Tests for biokit's NCBI BLAST access.

Fully offline: the HTTP transport is a recorder and the clock only moves when
the code under test sleeps, so a ten-minute poll budget runs instantly and
deterministically.

The first section carries the weight. Benchmark task 3 burned 2,580 seconds on
three BLAST submissions that were each abandoned mid-poll, taking the RID with
them. Everything here that asserts "the job comes back" is guarding that.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import pytest

from biokit._http import USER_AGENT, HttpError
from biokit.data import blast
from biokit.data.blast import (
    MIN_POLL_INTERVAL,
    Blast,
    BlastJob,
    Hit,
    best_per_organism,
    clean_sequence,
    parse_hits,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


# -- fixtures -----------------------------------------------------------


def _submission(rid: str = "1PPVAAPJ016", rtoe: int = 27) -> str:
    """A real CMD=Put response: the useful part lives in an HTML comment."""
    return (
        "<html><head><title>NCBI Blast</title></head><body>\n"
        "<!--QBlastInfoBegin\n"
        f"    RID = {rid}\n"
        f"    RTOE = {rtoe}\n"
        "QBlastInfoEnd\n-->\n"
        "<p>Your request is queued.</p></body></html>"
    )


def _status(status: str, *, hits: bool = True) -> str:
    """A real CMD=Get&FORMAT_OBJECT=SearchInfo response."""
    return (
        "<html><body><!--QBlastInfoBegin\n"
        f"      Status={status}\n"
        f"      ThereAreHits={'yes' if hits else 'no'}\n"
        "QBlastInfoEnd\n--></body></html>"
    )


_REPORT = """<?xml version="1.0"?>
<!DOCTYPE BlastOutput PUBLIC "-//NCBI//NCBI BlastOutput/EN"
 "http://www.ncbi.nlm.nih.gov/dtd/NCBI_BlastOutput.dtd">
<BlastOutput>
  <BlastOutput_program>blastp</BlastOutput_program>
  <BlastOutput_db>nr</BlastOutput_db>
  <BlastOutput_query-len>372</BlastOutput_query-len>
  <BlastOutput_iterations>
    <Iteration>
      <Iteration_query-len>372</Iteration_query-len>
      <Iteration_hits>
        <Hit>
          <Hit_num>1</Hit_num>
          <Hit_id>gb|QNP12875|</Hit_id>
          <Hit_def>palmitoylated EEV membrane protein [Monkeypox virus] &gt;ref|YP_010377218| F13 homolog [Variola virus]</Hit_def>
          <Hit_accession>QNP12875</Hit_accession>
          <Hit_hsps>
            <Hsp>
              <Hsp_bit-score>120.5</Hsp_bit-score>
              <Hsp_evalue>3e-30</Hsp_evalue>
              <Hsp_query-from>1</Hsp_query-from>
              <Hsp_query-to>186</Hsp_query-to>
              <Hsp_identity>90</Hsp_identity>
              <Hsp_align-len>186</Hsp_align-len>
              <Hsp_hseq>MWPFASVPAG</Hsp_hseq>
            </Hsp>
            <Hsp>
              <Hsp_bit-score>722.6</Hsp_bit-score>
              <Hsp_evalue>0.0</Hsp_evalue>
              <Hsp_query-from>1</Hsp_query-from>
              <Hsp_query-to>372</Hsp_query-to>
              <Hsp_identity>372</Hsp_identity>
              <Hsp_align-len>372</Hsp_align-len>
              <Hsp_hseq>MWPFASVPAGAKCRL</Hsp_hseq>
            </Hsp>
          </Hit_hsps>
        </Hit>
        <Hit>
          <Hit_num>2</Hit_num>
          <Hit_id>ref|NP_123456|</Hit_id>
          <Hit_def>hypothetical protein</Hit_def>
          <Hit_accession>NP_123456</Hit_accession>
          <Hit_hsps>
            <Hsp>
              <Hsp_bit-score>58.2</Hsp_bit-score>
              <Hsp_evalue>2e-08</Hsp_evalue>
              <Hsp_query-from>10</Hsp_query-from>
              <Hsp_query-to>102</Hsp_query-to>
              <Hsp_identity>40</Hsp_identity>
              <Hsp_align-len>93</Hsp_align-len>
            </Hsp>
          </Hit_hsps>
        </Hit>
      </Iteration_hits>
    </Iteration>
  </BlastOutput_iterations>
</BlastOutput>
"""

_EMPTY_REPORT = """<?xml version="1.0"?>
<BlastOutput>
  <BlastOutput_query-len>120</BlastOutput_query-len>
  <BlastOutput_iterations>
    <Iteration><Iteration_message>No hits found</Iteration_message></Iteration>
  </BlastOutput_iterations>
</BlastOutput>
"""


class _Transport:
    """Stand-in for HttpClient that records every request and replays bodies."""

    def __init__(
        self,
        *,
        submission: str = "",
        statuses: Sequence[str] = (),
        report: str = "",
    ) -> None:
        self.submission = submission
        self.statuses = list(statuses)
        self.report = report
        self.calls: list[tuple[str, dict[str, str]]] = []
        self.polls = 0

    def post_text(self, url: str, data: Any = None, **_: Any) -> str:
        self.calls.append(("POST", dict(data or {})))
        return self.submission

    def get_text(self, url: str, params: Any = None, **_: Any) -> str:
        sent = dict(params or {})
        self.calls.append(("GET", sent))
        if sent.get("FORMAT_OBJECT") != "SearchInfo":
            return self.report
        # Replay the status list, then hold on its last entry.
        index = min(self.polls, len(self.statuses) - 1)
        self.polls += 1
        return _status(self.statuses[index]) if self.statuses else _status("UNKNOWN")


class _Clock:
    """A clock that only advances when the code under test sleeps."""

    def __init__(self, start: float = 10_000.0) -> None:
        self.now = start
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def _blast(**transport_kwargs: Any) -> tuple[Blast, _Transport, _Clock]:
    """A client whose transport, sleep and clock are all under test control."""
    client = Blast()
    transport = _Transport(**transport_kwargs)
    clock = _Clock()
    client.http = transport  # type: ignore[assignment]  # test double
    client._sleep = clock.sleep
    client._clock = clock
    return client, transport, clock


@pytest.fixture(autouse=True)
def _no_ambient_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's own NCBI key must not change what these tests observe."""
    monkeypatch.delenv("NCBI_API_KEY", raising=False)


# -- the contract that matters: the RID outlives the budget --------------


def test_a_budget_that_runs_out_returns_the_job_instead_of_raising() -> None:
    # Arrange: a search that is still queued every time we look. The old tool
    # raised here and the RID — the only handle on 2,580s of NCBI queue time —
    # was lost with the exception.
    client, _, _ = _blast(submission=_submission(), statuses=["WAITING"])
    job = client.submit("MKVLLASTPQR")

    # Act
    result = client.wait(job, budget=150)

    # Assert
    assert isinstance(result, BlastJob)
    assert result.rid == job.rid, "the RID must survive an exhausted budget"
    assert result.polls >= 1
    assert result.last_status == "WAITING"


def test_an_exhausted_budget_does_not_overrun_the_time_it_was_given() -> None:
    # A wait that quietly runs long is the same stall, one level down.
    client, _, clock = _blast(submission=_submission(), statuses=["WAITING"])
    job = client.submit("MKVLLASTPQR")

    # Act
    client.wait(job, budget=150)

    # Assert
    assert sum(clock.slept) <= 150


def test_a_budget_shorter_than_one_poll_interval_issues_no_request_at_all() -> None:
    # Arrange
    client, transport, clock = _blast(submission=_submission(), statuses=["WAITING"])
    job = client.submit("MKVLLASTPQR")
    requests_after_submit = len(transport.calls)

    # Act — 30s cannot contain a poll NCBI asks us to space 60s apart.
    result = client.wait(job, budget=30)

    # Assert
    assert isinstance(result, BlastJob)
    assert result.polls == 0
    assert len(transport.calls) == requests_after_submit, "no request should be wasted"
    assert clock.slept == []


def test_the_returned_job_tells_the_agent_to_resume_rather_than_resubmit() -> None:
    # The resubmit is what turned one queue wait into three.
    client, _, _ = _blast(submission=_submission(), statuses=["WAITING"])
    job = client.submit("MKVLLASTPQR")

    # Act
    result = client.wait(job, budget=150)

    # Assert
    assert isinstance(result, BlastJob)
    hint = result.resume_hint()
    assert result.rid in hint
    assert "Do NOT resubmit" in hint


def test_the_hint_is_printed_and_not_merely_available(capsys: pytest.CaptureFixture[str]) -> None:
    """The model reads stdout, and nothing else.

    Returning the job and keeping the advice behind a method the agent has
    to think to call is advice it does not get: the benchmark's run held a
    live RID, was told nothing, and resubmitted.
    """
    client, _, _ = _blast(submission=_submission(), statuses=["WAITING"])
    job = client.submit("MKVLLASTPQR")

    result = client.wait(job, budget=150)

    assert isinstance(result, BlastJob)
    assert "Do NOT resubmit" in capsys.readouterr().out


def test_a_job_older_than_a_rid_lifetime_says_so_instead_of_promising_a_resume() -> None:
    # Arrange: NCBI drops a RID after about 24h, so "resume later" stops being
    # true and an agent needs to be told.
    stale = BlastJob(rid="OLDRID01", submitted_at=0.0, rtoe=10)

    # Act / Assert
    assert stale.expired is True
    assert "resubmit the sequence" in stale.resume_hint()


class TestAStalledQueue:
    """A queue wait that has gone on long enough is a wrong turn, not a delay.

    NCBI's queue has no upper bound. The benchmark's conservation node sat on
    it for 3409s inside a one-hour budget and reported nothing; the same
    search on another harness took 6.3 hours. Telling an agent only to "keep
    waiting" is advice that cannot succeed, so past a point the job says what
    else would answer the question.
    """

    def test_a_short_wait_still_says_resume(self) -> None:
        fresh = BlastJob(rid="RID00001", submitted_at=time.time() - 60.0, rtoe=10)

        assert fresh.stalled is False
        assert "biokit.homology" not in fresh.resume_hint()

    def test_a_long_wait_offers_the_alignment_route(self) -> None:
        stuck = BlastJob(
            rid="RID00002", submitted_at=time.time() - blast.STALLED_AFTER_SEC - 1.0, rtoe=10
        )

        hint = stuck.resume_hint()
        assert stuck.stalled is True
        assert "biokit.homology" in hint
        # Still true, and still the mistake that costs the most.
        assert "Do NOT resubmit" in hint

    def test_an_expired_job_is_not_called_stalled(self) -> None:
        """Gone is a different problem from slow, and has a different fix."""
        gone = BlastJob(rid="RID00003", submitted_at=0.0, rtoe=10)

        assert gone.stalled is False
        assert "resubmit the sequence" in gone.resume_hint()


# -- polling behaviour ---------------------------------------------------


def test_wait_returns_parsed_hits_once_the_search_is_ready() -> None:
    # Arrange
    client, _, _ = _blast(submission=_submission(), statuses=["WAITING", "READY"], report=_REPORT)
    job = client.submit("MKVLLASTPQR")

    # Act
    result = client.wait(job, budget=600)

    # Assert
    assert isinstance(result, list)
    assert [hit.accession for hit in result] == ["QNP12875", "NP_123456"]


def test_no_two_polls_of_one_rid_are_closer_than_ncbis_documented_minute() -> None:
    # "Do not poll for any single RID more often than once a minute."
    client, _, clock = _blast(submission=_submission(), statuses=["WAITING"])
    job = client.submit("MKVLLASTPQR")

    # Act
    client.wait(job, budget=2_000)

    # Assert
    assert clock.slept, "the wait should actually have polled"
    assert min(clock.slept) >= MIN_POLL_INTERVAL


def test_a_caller_cannot_poll_faster_than_the_minute_by_asking_nicely() -> None:
    # Arrange / Act — an explicit 5s interval is raised, not honoured.
    client, _, clock = _blast(submission=_submission(), statuses=["WAITING"])
    job = client.submit("MKVLLASTPQR")
    client.wait(job, budget=400, poll_interval=5)

    # Assert
    assert min(clock.slept) >= MIN_POLL_INTERVAL


def test_the_first_poll_honours_ncbis_own_completion_estimate() -> None:
    # Arrange: NCBI says 180s, so polling at t=60 buys two wasted requests.
    client, _, clock = _blast(submission=_submission(rtoe=180), statuses=["WAITING"])
    job = client.submit("MKVLLASTPQR")

    # Act
    client.wait(job, budget=1_000)

    # Assert
    assert clock.slept[0] == 180


def test_poll_intervals_back_off_rather_than_hammering_a_slow_search() -> None:
    # Arrange / Act
    client, _, clock = _blast(submission=_submission(), statuses=["WAITING"])
    job = client.submit("MKVLLASTPQR")
    client.wait(job, budget=3_000)

    # Assert
    assert clock.slept == sorted(clock.slept)
    assert clock.slept[-1] > clock.slept[0]


def test_a_search_ncbi_reports_as_failed_is_not_waited_on() -> None:
    # Arrange: FAILED means the query was rejected after queueing. Polling it
    # for ten more minutes buys nothing.
    client, transport, _ = _blast(submission=_submission(), statuses=["FAILED"])
    job = client.submit("MKVLLASTPQR")

    # Act / Assert
    with pytest.raises(HttpError, match="FAILED"):
        client.wait(job, budget=600)
    assert transport.polls == 1


def test_an_unknown_rid_is_tolerated_briefly_because_ncbi_reports_it_at_first() -> None:
    # Arrange: the salvaged tool raised on the very first UNKNOWN and threw the
    # search away; NCBI reports it for a short while after accepting a job.
    client, _, _ = _blast(
        submission=_submission(), statuses=["UNKNOWN", "UNKNOWN", "READY"], report=_REPORT
    )
    job = client.submit("MKVLLASTPQR")

    # Act
    result = client.wait(job, budget=1_000)

    # Assert
    assert isinstance(result, list)


def test_a_rid_that_stays_unknown_is_reported_as_expired() -> None:
    # Arrange
    client, transport, _ = _blast(submission=_submission(), statuses=["UNKNOWN"])
    job = client.submit("MKVLLASTPQR")

    # Act / Assert
    with pytest.raises(HttpError, match="does not recognise"):
        client.wait(job, budget=2_000)
    assert transport.polls == 3, "tolerance should be a couple of polls, not endless"


def test_an_exception_from_wait_still_leaves_the_caller_holding_the_rid() -> None:
    # Arrange: submit being its own call is what makes this true — the failure
    # mode being fixed is losing the handle, not getting an error.
    client, _, _ = _blast(submission=_submission(), statuses=["FAILED"])
    job = client.submit("MKVLLASTPQR")

    # Act
    with pytest.raises(HttpError):
        client.wait(job, budget=600)

    # Assert
    assert job.rid == "1PPVAAPJ016"


def test_a_non_positive_budget_is_refused() -> None:
    client, _, _ = _blast(submission=_submission())
    job = client.submit("MKVLLASTPQR")
    with pytest.raises(ValueError, match="budget must be positive"):
        client.wait(job, budget=0)


# -- the convenience path ------------------------------------------------


def test_blastp_hands_back_a_resumable_job_when_the_budget_expires() -> None:
    # The one-call shape must not reintroduce the all-or-nothing failure.
    client, _, _ = _blast(submission=_submission(), statuses=["WAITING"])

    # Act
    result = client.blastp("MKVLLASTPQR", budget=150)

    # Assert
    assert isinstance(result, BlastJob)
    assert result.rid == "1PPVAAPJ016"


def test_blastp_returns_hits_for_the_simple_case() -> None:
    # Arrange / Act
    client, _, _ = _blast(submission=_submission(), statuses=["READY"], report=_REPORT)
    result = client.blastp("MKVLLASTPQR", budget=600)

    # Assert
    assert isinstance(result, list)
    assert len(result) == 2


# -- submission ----------------------------------------------------------


def test_submit_reads_the_rid_and_the_time_estimate() -> None:
    # Arrange / Act
    client, _, _ = _blast(submission=_submission(rid="ABCD1234015", rtoe=42))
    job = client.submit("MKVLLASTPQR")

    # Assert
    assert job.rid == "ABCD1234015"
    assert job.rtoe == 42


def test_the_rid_is_found_whatever_indentation_ncbi_uses() -> None:
    # Arrange: the salvaged parser matched the literal prefix "    RID = ", so
    # a whitespace change at NCBI would have read as "submission failed".
    body = "<!--QBlastInfoBegin\nRID=ZZZ9\n\tRTOE\t=\t5\nQBlastInfoEnd\n-->"
    client, _, _ = _blast(submission=body)

    # Act
    job = client.submit("MKVLLASTPQR")

    # Assert
    assert (job.rid, job.rtoe) == ("ZZZ9", 5)


def test_a_submission_with_no_time_estimate_still_yields_a_usable_job() -> None:
    client, _, _ = _blast(submission="<!--QBlastInfoBegin\n RID = QQ1\nQBlastInfoEnd\n-->")
    assert client.submit("MKVLLASTPQR").rtoe == 0


def test_a_rejected_submission_reports_ncbis_own_reason() -> None:
    # Arrange: "Could not obtain RID" told an agent nothing it could act on.
    client, _, _ = _blast(
        submission="<html><body><p class='error'>Message ID#24 "
        "<b>Error:</b> Failed to resolve the database nr_typo</p></body></html>"
    )

    # Act / Assert
    with pytest.raises(HttpError, match="Failed to resolve the database"):
        client.submit("MKVLLASTPQR")


def test_a_response_without_a_qblastinfo_block_is_an_error_not_an_empty_rid() -> None:
    # Searching the whole page would match NCBI's own hidden RID form field and
    # hand back a job that can never be polled.
    client, _, _ = _blast(submission="<html><body><input name='RID' value=''></body></html>")
    with pytest.raises(HttpError, match="did not queue the search"):
        client.submit("MKVLLASTPQR")


def test_a_fasta_record_is_accepted_as_a_query() -> None:
    # Arrange: this is what every neighbouring biokit reader hands out, and the
    # salvaged tool rejected its own header line as a non-amino-acid character.
    client, transport, _ = _blast(submission=_submission())

    # Act
    client.submit(">sp|P24941|CDK2_HUMAN Cyclin-dependent kinase 2\nMENFQKV\nEKIGEGT\n")

    # Assert
    _, sent = transport.calls[0]
    assert sent["QUERY"] == "MENFQKVEKIGEGT"


def test_a_query_in_the_wrong_alphabet_is_refused_before_anything_is_sent() -> None:
    # Arrange
    client, transport, _ = _blast(submission=_submission())

    # Act / Assert
    with pytest.raises(ValueError, match="not amino-acid codes"):
        client.submit("MKV123LLL")
    assert transport.calls == []


def test_an_empty_query_is_refused() -> None:
    client, _, _ = _blast(submission=_submission())
    with pytest.raises(ValueError, match="non-empty sequence"):
        client.submit("---\n")


def test_an_unknown_program_is_refused_before_anything_is_sent() -> None:
    client, transport, _ = _blast(submission=_submission())
    with pytest.raises(ValueError, match="program must be one of"):
        client.submit("MKVLLASTPQR", program="blastpp")
    assert transport.calls == []


def test_a_nucleotide_program_accepts_a_nucleotide_query() -> None:
    # blastx takes DNA; validating every query as protein would reject it.
    client, transport, _ = _blast(submission=_submission())
    client.submit("ACGTACGTNN", program="blastx")
    assert transport.calls[0][1]["PROGRAM"] == "blastx"


def test_the_query_travels_in_the_body_not_the_url() -> None:
    # A 1,000-residue sequence in a query string is over most request limits.
    client, transport, _ = _blast(submission=_submission())
    client.submit("M" * 1000)
    assert transport.calls[0][0] == "POST"


# -- status parsing ------------------------------------------------------


@pytest.mark.parametrize("status", ["WAITING", "READY", "FAILED", "UNKNOWN"])
def test_every_documented_status_is_reported_verbatim(status: str) -> None:
    client, _, _ = _blast(submission=_submission(), statuses=[status])
    job = client.submit("MKVLLASTPQR")
    assert client.check(job) == status


def test_status_parsing_is_not_tied_to_ncbis_indentation() -> None:
    # The salvaged parser required exactly six leading spaces.
    client, transport, _ = _blast(submission=_submission())
    job = client.submit("MKVLLASTPQR")
    transport.statuses = ["READY"]
    transport.get_text = lambda url, params=None, **_: "Status=READY"  # type: ignore[method-assign]  # test double
    assert client.check(job) == "READY"


def test_a_body_with_no_status_line_reads_as_unknown_not_as_ready() -> None:
    # Arrange: an NCBI maintenance page must never look like a finished search.
    client, transport, _ = _blast(submission=_submission())
    job = client.submit("MKVLLASTPQR")
    transport.get_text = lambda url, params=None, **_: "<html>maintenance</html>"  # type: ignore[method-assign]  # test double

    # Act / Assert
    assert client.check(job) == "UNKNOWN"


def test_check_issues_exactly_one_request() -> None:
    # "Non-blocking" is the whole point; a hidden retry loop would undo it.
    client, transport, _ = _blast(submission=_submission(), statuses=["WAITING"])
    job = client.submit("MKVLLASTPQR")
    before = len(transport.calls)
    client.check(job)
    assert len(transport.calls) == before + 1


# -- hit parsing ---------------------------------------------------------


def test_hits_are_parsed_from_a_realistic_report() -> None:
    # Act
    hits = parse_hits(_REPORT)

    # Assert
    top = hits[0]
    assert top.accession == "QNP12875"
    assert top.organism == "Monkeypox virus"
    assert top.identity_percent == 100.0
    assert top.align_length == 372
    assert top.e_value == 0.0
    assert top.bit_score == 722.6
    assert top.query_coverage == 100.0
    assert top.subject_sequence == "MWPFASVPAGAKCRL"


def test_ncbis_doctype_declaration_does_not_stop_the_safe_parser() -> None:
    # defusedxml must allow the DTD NCBI declares while still refusing to
    # resolve anything external; forbidding DTDs outright breaks every report.
    assert "<!DOCTYPE BlastOutput" in _REPORT
    assert parse_hits(_REPORT), "the real report shape must parse"


def test_the_strongest_hsp_of_a_hit_is_the_one_reported() -> None:
    # Arrange: the fixture lists the weaker alignment first on purpose, so a
    # parser that takes the first or the last HSP fails here.
    hits = parse_hits(_REPORT)

    # Assert
    assert hits[0].bit_score == 722.6
    assert hits[0].align_length == 372


def test_the_organism_comes_from_the_first_title_of_a_merged_definition() -> None:
    # nr merges identical sequences and joins their titles with ">". Reading
    # the last one credits the hit to the wrong species.
    assert parse_hits(_REPORT)[0].organism == "Monkeypox virus"


def test_a_definition_without_a_species_bracket_yields_no_organism() -> None:
    # Guessing here would invent a species for a conservation count.
    assert parse_hits(_REPORT)[1].organism is None


def test_query_coverage_is_measured_against_the_declared_query_length() -> None:
    # Aligned 93 of 372 residues: (102 - 10 + 1) / 372.
    assert parse_hits(_REPORT)[1].query_coverage == 25.0


def test_query_coverage_is_none_when_the_report_declares_no_query_length() -> None:
    # Arrange: the salvaged tool divided by max(query_len, 1) and so reported
    # coverages in the thousands of percent — noise shaped like data.
    report = _REPORT.replace("<BlastOutput_query-len>372</BlastOutput_query-len>", "").replace(
        "<Iteration_query-len>372</Iteration_query-len>", ""
    )

    # Act
    hits = parse_hits(report)

    # Assert
    assert all(hit.query_coverage is None for hit in hits)


def test_a_search_with_no_hits_parses_to_an_empty_list() -> None:
    # "No homologues" is an answer, not a failure.
    assert parse_hits(_EMPTY_REPORT) == []


def test_a_hit_with_no_usable_alignment_is_dropped_rather_than_divided_by_zero() -> None:
    # Arrange: a zero align-len would make identity percent a ZeroDivisionError.
    report = _EMPTY_REPORT.replace(
        "<Iteration_message>No hits found</Iteration_message>",
        "<Iteration_hits><Hit><Hit_accession>X1</Hit_accession><Hit_hsps><Hsp>"
        "<Hsp_align-len>0</Hsp_align-len></Hsp></Hit_hsps></Hit></Iteration_hits>",
    )

    # Act / Assert
    assert parse_hits(report) == []


def test_a_status_page_fetched_as_a_report_is_a_clear_error() -> None:
    # Fetching a job that is not READY returns HTML; the message must say so.
    with pytest.raises(HttpError, match="not READY"):
        parse_hits(_status("WAITING"))


def test_an_empty_report_body_is_rejected_rather_than_read_as_no_hits() -> None:
    # Silently reporting "no homologues" for a failed download is the worst
    # possible answer to a conservation question.
    with pytest.raises(HttpError, match="empty BLAST report"):
        parse_hits("   ")


def test_a_truncated_report_is_a_clear_error_not_a_traceback() -> None:
    with pytest.raises(HttpError, match="Could not parse"):
        parse_hits("<BlastOutput><BlastOutput_iterations>")


def test_fetch_asks_for_as_many_alignments_as_the_job_requested() -> None:
    # Arrange: NCBI defaults to far fewer alignments than descriptions, so the
    # hitlist size has to be restated at fetch time.
    client, transport, _ = _blast(submission=_submission(), report=_REPORT)
    job = client.submit("MKVLLASTPQR", hitlist_size=250)

    # Act
    client.fetch(job)

    # Assert
    _, sent = transport.calls[-1]
    assert sent["ALIGNMENTS"] == "250"
    assert sent["DESCRIPTIONS"] == "250"


# -- conservation reduction ---------------------------------------------


def test_best_per_organism_keeps_the_strongest_hit_per_species() -> None:
    # Arrange: nr holds many identical entries per virus, so counting hits
    # instead of species inflates whichever protein is most re-deposited.
    hits = [
        Hit("A1", "a", "Variola virus", 90.0, 100, 1e-50, 300.0),
        Hit("A2", "a", "Variola virus", 91.0, 100, 1e-60, 310.0),
        Hit("B1", "b", "Cowpox virus", 70.0, 100, 1e-20, 150.0),
    ]

    # Act
    best = best_per_organism(hits)

    # Assert
    assert set(best) == {"Variola virus", "Cowpox virus"}
    assert best["Variola virus"].accession == "A2"


def test_hits_without_an_organism_are_grouped_under_unknown_not_dropped() -> None:
    best = best_per_organism([Hit("A1", "a", None, 90.0, 100, 1e-50, 300.0)])
    assert "unknown" in best


# -- sequence handling ---------------------------------------------------


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("  mkv llL\n", "MKVLLL"),
        (">header\nMKV\nLLL", "MKVLLL"),
        (">a\nMKV\n>b\nLLL", "MKVLLL"),
        ("MKV-LLL*", "MKV-LLL*"),
    ],
)
def test_clean_sequence_normalises_what_the_other_readers_produce(
    given: str, expected: str
) -> None:
    assert clean_sequence(given) == expected


# -- identification and secrets -----------------------------------------


def test_no_request_ever_carries_an_email_or_other_personal_identifier() -> None:
    # Arrange: NCBI asks for tool and email; only the non-identifying half of
    # that request is honoured, deliberately.
    client, transport, _ = _blast(submission=_submission(), statuses=["READY"], report=_REPORT)

    # Act — exercise every endpoint the module can reach.
    job = client.submit("MKVLLASTPQR")
    client.check(job)
    client.fetch(job)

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
    client, transport, _ = _blast(submission=_submission())

    # Act
    client.submit("MKVLLASTPQR")

    # Assert
    assert transport.calls[0][1]["api_key"] == "test-key-not-a-real-one"


def test_no_api_key_parameter_is_sent_when_the_environment_has_none() -> None:
    # An empty api_key is an error at NCBI, not a no-op.
    client, transport, _ = _blast(submission=_submission())
    client.submit("MKVLLASTPQR")
    assert "api_key" not in transport.calls[0][1]


def test_the_client_never_caches_because_a_cached_waiting_would_be_permanent() -> None:
    # HttpClient has no per-request cache opt-out, and a stored "Status=WAITING"
    # would be replayed forever, so this client opts out wholesale.
    assert Blast().http.cache_dir is None


class TestNcbisOwnEstimateIsBelieved:
    """NCBI says at submission how long the queue will take. Nothing read it.

    `rtoe` was captured, logged at DEBUG and used to delay the first poll,
    so a job NCBI estimated at 20,650 seconds was treated exactly like one
    estimated at 27. Task 3 submitted sixteen of them into a one-hour
    budget, waited half an hour and fetched an empty result file; the
    `stalled` hint that names the local route fires at 900s, long after
    the answer was knowable.

    It was knowable at second zero: 5.7 hours does not fit in an hour, and
    no amount of polling changes that.
    """

    def test_a_job_knows_when_it_cannot_fit(self) -> None:
        job = BlastJob(rid="X", submitted_at=time.time(), rtoe=20_650)

        assert job.too_slow_for(3600.0)

    def test_a_quick_job_is_not_called_hopeless(self) -> None:
        job = BlastJob(rid="X", submitted_at=time.time(), rtoe=27)

        assert not job.too_slow_for(3600.0)

    def test_time_already_waited_counts_against_the_estimate(self) -> None:
        """What is left of the estimate is what has to fit, not all of it.

        A job NCBI put at 5,000s that has already queued 4,000 has 1,000
        to go, and 1,000 fits in an hour.
        """
        fresh = BlastJob(rid="X", submitted_at=time.time(), rtoe=5000)
        nearly_there = BlastJob(rid="X", submitted_at=time.time() - 4000.0, rtoe=5000)

        assert fresh.too_slow_for(3600.0)
        assert not nearly_there.too_slow_for(3600.0)

    def test_wait_does_not_poll_a_job_that_cannot_finish(self) -> None:
        # Arrange
        client, transport, clock = _blast(statuses=["WAITING"])
        job = BlastJob(rid="X", submitted_at=time.time(), rtoe=20_650)

        # Act
        returned = client.wait(job, budget=600.0)

        # Assert: handed straight back, no request and no sleeping.
        assert returned is job
        assert transport.calls == []
        assert clock.slept == []

    def test_the_hint_names_the_estimate_and_the_local_route(self) -> None:
        job = BlastJob(rid="X", submitted_at=time.time(), rtoe=20_650)

        hint = job.resume_hint()

        assert "5.7h" in hint or "20,650" in hint or "20650" in hint
        assert "biokit.homology" in hint

    def test_a_fitting_job_is_polled_as_before(self) -> None:
        client, transport, _clock = _blast(statuses=["WAITING", "WAITING"])
        job = BlastJob(rid="X", submitted_at=time.time(), rtoe=1)

        client.wait(job, budget=600.0)

        assert transport.calls


class TestWhatTheAgentIsToldAboutTheQueue:
    """The agent plans from the one-line summaries, and they were silent.

    ``api_reference`` puts the first line of each docstring in the system
    prompt, and that is the whole of what an agent knows about a function
    before it writes the cell. For BLAST those lines said nothing about
    NCBI's ten-second rule and nothing about queues that run to hours,
    while ``check`` advertised "Does not block or sleep" -- which reads as
    the efficient choice.

    Benchmark task 3 then did the rational thing with that information: it
    submitted 180 searches and hand-rolled its own polling around
    ``submit``/``check``/``fetch``, skipping ``wait``, which is the only
    one that refuses a hopeless job. 180 submissions at one per ten
    seconds is 1,800s of queueing before a single result, and the node
    spent 2,282 of its 2,565 seconds in the sandbox.

    None of that was a mistake the agent could have avoided. It was told
    the wrong things, so it is the summaries that have to carry the two
    facts that decide the plan: what a request costs, and which call
    refuses work that cannot finish.
    """

    @staticmethod
    def _summary(obj: object) -> str:
        from bioagents.core.reference import _summary

        return _summary(obj)

    def test_submitting_says_what_a_request_costs(self) -> None:
        # The arithmetic an agent needs before it writes `for seq in 180`.
        summary = self._summary(Blast.submit)

        assert "10s" in summary.replace(" ", "")

    def test_waiting_says_it_refuses_a_queue_too_long_to_wait_out(self) -> None:
        # Otherwise there is no reason to prefer it over a hand-rolled loop.
        summary = self._summary(Blast.wait).lower()

        assert "refus" in summary

    def test_checking_does_not_read_as_the_cheaper_path(self) -> None:
        # It is cheaper per call and more expensive per search, which is
        # the opposite of what "does not block or sleep" implies alone.
        summary = self._summary(Blast.check).lower()

        assert "wait" in summary or "poll" in summary

    def test_the_facts_survive_into_the_reference_the_agent_reads(self) -> None:
        from bioagents.core.reference import api_reference

        text = api_reference()

        assert "10s" in text.replace(" ", "")

    @pytest.mark.parametrize("call", [Blast.submit, Blast.check, Blast.wait, Blast.blastp])
    def test_each_summary_is_a_whole_sentence(self, call: object) -> None:
        """Only the first line reaches the prompt, so it has to end there.

        Writing a summary that runs onto a second line does not lengthen
        what the agent reads -- it truncates it mid-clause. The first
        attempt at this fix left the agent reading "costs 10s, as NCBI
        allows one" and "refuses outright when NCBI's own", with the
        operative half of each sentence cut off, and the assertions above
        all passed while it did.
        """
        summary = self._summary(call)

        assert summary.endswith("."), summary
