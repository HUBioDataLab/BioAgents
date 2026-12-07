"""NCBI BLAST over the URL API, split into submit / check / fetch.

Benchmark task 3 spent **2,580 seconds** inside three BLAST calls and came back
with nothing to show for it. The salvaged tool
(``bioagents/tools/custom_tools/ncbi_blastp.py``) submitted a search and then
blocked in a ``time.sleep`` loop *inside one LLM tool call*; when the agent
loop's anti-stall guard cut the call off, the RID — the only handle on work NCBI
was still doing — went with it. The next turn resubmitted the same sequence, so
those 2,580s bought three identical queue waits and zero results.

Hence three separate, cheap, public stages:

- :meth:`Blast.submit` returns a :class:`BlastJob` the caller keeps;
- :meth:`Blast.check` is one non-blocking status request;
- :meth:`Blast.fetch` parses the results of a finished job;
- :meth:`Blast.wait` polls under a *budget* and, when the budget runs out,
  **returns the job instead of raising**, so the RID survives into the next cell
  and resuming costs one request rather than another queue wait.

Because ``submit`` is its own call, the RID also survives every exception raised
further down: the job object is already in the caller's scope. Nothing in this
module can lose it.

Two more deliberate carry-overs:

**Politeness.** NCBI documents two different limits — "Do not contact the server
more often than once every 10 seconds" and "Do not poll for any single RID more
often than once a minute." Both are honoured: 10s host spacing on the shared
HTTP client, and a 60s floor between polls of one RID in :meth:`wait`. The
looser 10s figure alone is *not* enough, which is why :meth:`check` is
documented as something :meth:`wait` should normally drive.

**Anonymity.** NCBI asks automated clients to identify themselves with ``tool``
and ``email`` URL parameters. Only the non-identifying half is sent: a generic
``tool=biokit``. No email, no operator name, nothing user-specific. An
``NCBI_API_KEY`` is read from the environment when present and passed as a
query parameter — never hardcoded, and never placed anywhere
:class:`~biokit._http.HttpClient` logs or quotes (it logs and reports the URL,
which carries no query string).
"""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

# defusedxml ships no type stubs.
from defusedxml import ElementTree as DefusedET  # type: ignore[import-untyped]

from biokit._http import CACHE_FOREVER, HttpClient, HttpError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

logger = logging.getLogger(__name__)

BLAST_URL = "https://blast.ncbi.nlm.nih.gov/Blast.cgi"
HOST = "blast.ncbi.nlm.nih.gov"

#: Generic client identifier sent as ``tool``. Never a person, never a mailbox.
TOOL_NAME = "biokit"

#: "Do not contact the server more often than once every 10 seconds."
MIN_REQUEST_INTERVAL = 10.0
#: "Do not poll for any single RID more often than once a minute." The stricter
#: of the two documented rules, and the one that governs :meth:`Blast.wait`.
MIN_POLL_INTERVAL = 60.0
#: Ceiling on the backed-off poll interval, so a long queue still gets noticed.
MAX_POLL_INTERVAL = 300.0
POLL_BACKOFF = 1.5

#: Default ceiling on how long :meth:`Blast.wait` will sit on one job. Chosen to
#: be well under a typical agent step budget: the point is to come back with a
#: resumable job, not to win a staring contest.
DEFAULT_WAIT_BUDGET = 600.0

#: Queue time past which waiting is the wrong move, not a slow one. NCBI's
#: queue has no upper bound: the benchmark's conservation node sat on it for
#: 3409s of a one-hour budget and reported nothing, and the same search on
#: another harness took 6.3 hours. Past this, an agent told only to keep
#: waiting is being given advice that cannot succeed inside a run.
STALLED_AFTER_SEC = 900.0

#: NCBI keeps a finished RID retrievable for roughly 24 hours.
RID_LIFETIME = 86_400.0

DEFAULT_DATABASE = "nr"
DEFAULT_EXPECT = 1e-5
DEFAULT_HITLIST_SIZE = 100

STATUS_WAITING = "WAITING"
STATUS_READY = "READY"
STATUS_UNKNOWN = "UNKNOWN"
STATUS_FAILED = "FAILED"
STATUSES = frozenset({STATUS_WAITING, STATUS_READY, STATUS_UNKNOWN, STATUS_FAILED})

#: NCBI briefly reports UNKNOWN for a freshly issued RID before the job is
#: registered. The salvaged tool raised on the first one and threw the search
#: away; a couple of polls of patience costs two minutes and saves a resubmit.
UNKNOWN_TOLERANCE = 2

VALID_PROGRAMS = frozenset(
    {"blastp", "blastn", "blastx", "tblastn", "tblastx", "psiblast", "deltablast"}
)
#: Programs whose *query* is protein. blastx and tblastx take nucleotides, so
#: validating every query against the amino-acid alphabet would reject them.
PROTEIN_QUERY_PROGRAMS = frozenset({"blastp", "tblastn", "psiblast", "deltablast"})

PROTEIN_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWYUBZXJO-*")
NUCLEOTIDE_ALPHABET = frozenset("ACGTURYKMSWBDHVN-")

# The submission response wraps its machine-readable part in an HTML comment:
#
#     <!--QBlastInfoBegin
#          RID = 1PPVAAPJ016
#          RTOE = 27  # noqa: ERA001
#     QBlastInfoEnd
#     -->
#
# The salvaged tool matched the literal prefix ``"    RID = "``, so any change to
# NCBI's indentation would have silently produced "no RID" on a successful
# submission. Scope the search to the block, then match whitespace loosely.
_QBLAST_BLOCK_RE = re.compile(r"QBlastInfoBegin(.*?)QBlastInfoEnd", re.DOTALL)
_RID_RE = re.compile(r"\bRID\s*=\s*(\S+)")
_RTOE_RE = re.compile(r"\bRTOE\s*=\s*(\d+)")
_STATUS_RE = re.compile(r"\bStatus\s*=\s*([A-Za-z_]+)")
_MESSAGE_RE = re.compile(r"Message ID#\d+(.*?)(?:</p>|</div>|\n)", re.DOTALL)
_TAG_RE = re.compile(r"<[^>]*>")
#: Trailing ``[Organism name]`` on a BLAST definition line.
_ORGANISM_RE = re.compile(r"\[([^\[\]]+)\]\s*$")


@dataclass(frozen=True)
class BlastJob:
    """A submitted BLAST search that NCBI is holding for us.

    This is the object the whole module exists to produce. It is plain data, so
    an agent can print it, stash it in a variable and come back to it in a later
    cell; the search keeps running at NCBI either way.

    Attributes:
        rid: NCBI's request id. The only thing needed to resume.
        submitted_at: Wall-clock epoch seconds at submission.
        rtoe: NCBI's own estimate, in seconds, of how long the search will take.
        program: The BLAST program used, echoed back for :meth:`Blast.fetch`.
        database: The database searched.
        hitlist_size: How many alignments to ask for when fetching.
        polls: Status requests issued for this job so far.
        last_status: The most recent status seen, or ``WAITING`` if never polled.
    """

    rid: str
    submitted_at: float
    rtoe: int
    program: str = "blastp"
    database: str = DEFAULT_DATABASE
    hitlist_size: int = DEFAULT_HITLIST_SIZE
    polls: int = 0
    last_status: str = STATUS_WAITING

    @property
    def age(self) -> float:
        """Seconds since submission."""
        return max(0.0, time.time() - self.submitted_at)

    @property
    def expired(self) -> bool:
        """True once NCBI is likely to have discarded the RID."""
        return self.age > RID_LIFETIME

    def too_slow_for(self, budget_sec: float) -> bool:
        """True when NCBI's own estimate says this cannot finish in time.

        ``rtoe`` arrives with the submission and was only ever used to delay
        the first poll, so a job NCBI estimated at 20,650 seconds was treated
        exactly like one estimated at 27. Task 3 submitted sixteen of the
        former into a one-hour budget, waited half an hour and fetched an
        empty file. It was knowable at second zero.

        Args:
            budget_sec: Seconds still available for an answer.
        """
        return (self.rtoe - self.age) > float(budget_sec)

    @property
    def stalled(self) -> bool:
        """True once this job has queued longer than a run can afford.

        Distinct from :attr:`expired`: the job is alive and may yet finish,
        but not in time to be part of this answer.
        """
        return not self.expired and self.age >= STALLED_AFTER_SEC

    def resume_hint(self) -> str:
        """A line to put in front of a model when a budget runs out.

        Says the one thing that went wrong last time: do not resubmit.
        """
        if self.expired:
            return (
                f"BLAST job {self.rid} was submitted {self.age / 3600:.1f}h ago and NCBI "
                "keeps a RID for only about 24h. This one is gone; resubmit the sequence."
            )
        estimate = ""
        if self.rtoe > STALLED_AFTER_SEC:
            estimate = (
                f" NCBI's own estimate for it was {self.rtoe:,}s "
                f"({self.rtoe / 3600:.1f}h), given at submission."
            )
        resume = (
            f"BLAST job {self.rid} is {self.last_status} after {self.age:.0f}s "
            f"and {self.polls} poll(s). The RID stays valid at NCBI for about 24h: keep "
            "this job and call wait(job, budget=...) or check(job) in a later cell. "
            "Do NOT resubmit the sequence — that starts a second queue wait and "
            "discards the first."
        )
        if not self.stalled and not estimate:
            return resume
        return (
            resume + estimate + " This queue takes longer than a run lasts. If the "
            "question is how similar some known sequences are — conservation "
            "across named organisms, homologues within a set you can already "
            "fetch — stop waiting and align them directly with "
            "biokit.homology.search or biokit.homology.conservation, which "
            "answer in seconds and never queue. Only a search of all of NCBI "
            "needs this job."
        )


@dataclass(frozen=True)
class Hit:
    """One BLAST hit, reduced to its best high-scoring pair.

    A hit can hold several HSPs; the one with the highest bit score is the
    alignment every downstream metric is quoted over, so that is the one kept.

    Attributes:
        accession: Subject accession, e.g. ``QNP12875``.
        description: The first definition line of the subject.
        organism: Species parsed out of the definition's trailing brackets, when
            it has any.
        identity_percent: Identical residues over the aligned length.
        align_length: Length of the aligned region.
        e_value: Expectation value of the alignment.
        bit_score: Normalised alignment score.
        query_coverage: Percent of the query covered, or ``None`` when the XML
            did not declare a query length.
        subject_sequence: The aligned subject sequence, gaps included, when the
            report carries one.
        hit_id: NCBI's internal hit identifier.
    """

    accession: str
    description: str
    organism: str | None
    identity_percent: float
    align_length: int
    e_value: float
    bit_score: float
    query_coverage: float | None = None
    subject_sequence: str | None = None
    hit_id: str = ""


def clean_sequence(sequence: str, *, program: str = "blastp") -> str:
    """Normalise a query sequence and check it against the program's alphabet.

    FASTA is accepted because that is what the neighbouring readers hand out
    (``UniProt.get_fasta``, ``Pdb.chain_sequences`` via a header). The salvaged
    tool joined the whole string and then rejected its own ``>`` header line.

    Args:
        sequence: Raw sequence, optionally a FASTA record with header lines.
        program: Decides which alphabet is enforced.

    Returns:
        The uppercased sequence with whitespace and headers removed.

    Raises:
        ValueError: when the sequence is empty or carries characters the
            program's alphabet does not contain.
    """
    lines = [line for line in str(sequence).splitlines() if not line.startswith(">")]
    seq = "".join("".join(lines).split()).upper()
    if not seq.strip("-*"):
        raise ValueError("sequence must be a non-empty sequence, not just gaps")

    is_protein = program in PROTEIN_QUERY_PROGRAMS
    alphabet = PROTEIN_ALPHABET if is_protein else NUCLEOTIDE_ALPHABET
    bad = sorted({character for character in seq if character not in alphabet})
    if bad:
        kind = "amino-acid" if is_protein else "nucleotide"
        raise ValueError(
            f"sequence contains characters that are not {kind} codes: {bad}. "
            f"Check the query is the right molecule type for program={program!r}."
        )
    return seq


def parse_hits(xml_text: str) -> list[Hit]:
    """Parse an NCBI BLAST XML report into :class:`Hit` records.

    Args:
        xml_text: The body of a ``CMD=Get&FORMAT_TYPE=XML`` response.

    Returns:
        Every hit in the report, in NCBI's order (best first). An empty list is
        a legitimate answer: it means the search found nothing.

    Raises:
        HttpError: when the body is empty or is not a BLAST report — which is
            what NCBI returns for a job that is not READY yet.
    """
    if not xml_text.strip():
        raise HttpError("NCBI returned an empty BLAST report body")

    root = _parse_xml(xml_text)
    if root.tag != "BlastOutput":
        raise HttpError(
            f"Expected a BLAST XML report, got a <{root.tag}> document. The job is "
            "probably not READY — call check(job) before fetch(job)."
        )

    report_query_len = _as_int(root.findtext("BlastOutput_query-len"))
    hits: list[Hit] = []
    for iteration in root.iter("Iteration"):
        query_len = _as_int(iteration.findtext("Iteration_query-len")) or report_query_len
        for element in iteration.iter("Hit"):
            hit = _parse_hit(element, query_len)
            if hit is not None:
                hits.append(hit)
    return hits


def best_per_organism(hits: Iterable[Hit]) -> dict[str, Hit]:
    """Keep the strongest hit per organism, by bit score.

    Conservation across species is counted per *species*, not per accession —
    ``nr`` holds dozens of identical entries for one virus, and counting them
    all inflates the conservation score of whichever protein happens to be most
    re-deposited. The salvaged conservation tool open-coded this reduction three
    times over, once per supported input layout.
    """
    best: dict[str, Hit] = {}
    for hit in hits:
        organism = hit.organism or "unknown"
        current = best.get(organism)
        if current is None or hit.bit_score > current.bit_score:
            best[organism] = hit
    return best


class Blast:
    """Client for the NCBI BLAST URL API.

    Status polls are **never** cached and finished reports always are. A
    cached ``Status=WAITING`` would be replayed for the life of the entry and
    the job would never be seen to finish, which costs the whole budget; a
    cached report, by contrast, makes resuming a RID free. Caching in
    :class:`~biokit._http.HttpClient` is opt-in per request, so the split is
    simply which calls pass a ``cache_ttl``.
    """

    def __init__(self, cache_dir: Path | str | None = None, *, api_key: str | None = None) -> None:
        """
        Args:
            cache_dir: Where finished reports are cached. Status polls ignore
                it entirely.
            api_key: Overrides ``NCBI_API_KEY`` from the environment. Supplying
                one raises NCBI's per-client limits; it is never required.
        """
        self.http = HttpClient(
            allowed_hosts=[HOST],
            cache_dir=cache_dir,
            rate_limits={HOST: MIN_REQUEST_INTERVAL},
        )
        # os.getenv, never a literal. The value only ever travels as a query
        # parameter, which HttpClient keeps out of its log lines and messages.
        self._api_key = api_key or os.getenv("NCBI_API_KEY") or None
        # Injected so the budget contract can be tested without sleeping for
        # minutes. Production values are the real clock and the real sleep.
        self._sleep: Callable[[float], None] = time.sleep
        self._clock: Callable[[], float] = time.monotonic

    # -- stages ---------------------------------------------------------

    def submit(
        self,
        sequence: str,
        *,
        program: str = "blastp",
        database: str = DEFAULT_DATABASE,
        expect: float = DEFAULT_EXPECT,
        hitlist_size: int = DEFAULT_HITLIST_SIZE,
        entrez_query: str | None = None,
    ) -> BlastJob:
        """Queue a search and return its handle; one per 10s, so N cost N*10s.

        NCBI allows one request every ten seconds, and the client honours it by
        sleeping, so a batch is not slow by accident: 180 searches are 1,800s of
        submission before a single result exists. Do that arithmetic before the
        loop, not after it.

        Args:
            sequence: Query sequence; FASTA is accepted.
            program: One of :data:`VALID_PROGRAMS`.
            database: NCBI database name, e.g. ``nr`` or ``swissprot``.
            expect: E-value threshold.
            hitlist_size: How many hits to ask NCBI to keep.
            entrez_query: Optional Entrez filter, e.g. ``viruses[orgn]``.

        Returns:
            A :class:`BlastJob`. Keep it — it is the only way back to this
            search.

        Raises:
            ValueError: for an unknown program or a sequence that is not in the
                program's alphabet. Both are checked before anything is sent.
            HttpError: when NCBI declines the submission, with its own reason.
        """
        if program not in VALID_PROGRAMS:
            raise ValueError(f"program must be one of {sorted(VALID_PROGRAMS)}, not {program!r}")
        seq = clean_sequence(sequence, program=program)
        size = max(1, int(hitlist_size))

        params = self._identified(
            {
                "CMD": "Put",
                "PROGRAM": program,
                "DATABASE": database,
                "QUERY": seq,
                "EXPECT": str(expect),
                "HITLIST_SIZE": str(size),
            }
        )
        if entrez_query:
            params["ENTREZ_QUERY"] = entrez_query

        # POST, not GET: a 1,000-residue query in a URL is over most request
        # line limits, and NCBI's own examples submit by POST.
        body = self.http.post_text(BLAST_URL, params)
        rid, rtoe = _parse_submission(body)
        logger.debug("BLAST %s job %s queued, NCBI estimate %ss", program, rid, rtoe)
        return BlastJob(
            rid=rid,
            submitted_at=time.time(),
            rtoe=rtoe,
            program=program,
            database=database,
            hitlist_size=size,
        )

    def check(self, job: BlastJob) -> str:
        """Ask once, for a poll loop of your own; wait() is the one that gives up.

        Cheaper per call and dearer per search: it neither paces your polling to
        NCBI's one-a-minute rule nor notices a queue too long to wait out.

        Prefer driving this from :meth:`wait`, which enforces NCBI's one-poll-
        per-minute-per-RID rule; calling it in a tight loop does not.

        Returns:
            ``WAITING``, ``READY``, ``FAILED``, or ``UNKNOWN`` for a RID NCBI
            does not recognise (which includes one it has just been handed, and
            one that has expired).
        """
        # No cache_ttl: a status poll answered from disk is a job that never
        # finishes.
        body = self.http.get_text(
            BLAST_URL,
            self._identified({"CMD": "Get", "FORMAT_OBJECT": "SearchInfo", "RID": job.rid}),
        )
        return _parse_status(body)

    def fetch(self, job: BlastJob) -> list[Hit]:
        """Download and parse the report for a finished job.

        Raises:
            HttpError: when the job is not READY, so the body is a status page
                rather than a report.
        """
        xml_text = self.http.get_text(
            BLAST_URL,
            self._identified(
                {
                    "CMD": "Get",
                    "FORMAT_TYPE": "XML",
                    "RID": job.rid,
                    "ALIGNMENTS": str(job.hitlist_size),
                    "DESCRIPTIONS": str(job.hitlist_size),
                }
            ),
            # A finished report never changes, so resuming a RID is free.
            cache_ttl=CACHE_FOREVER,
        )
        return parse_hits(xml_text)

    def wait(
        self,
        job: BlastJob,
        *,
        budget: float = DEFAULT_WAIT_BUDGET,
        poll_interval: float = MIN_POLL_INTERVAL,
    ) -> BlastJob | list[Hit]:
        """Poll for *budget* seconds, refusing outright if NCBI's estimate exceeds it.

        The refusal is the point: NCBI states a queue time at submission, so a
        search that cannot finish is known to be hopeless before any of the
        budget is spent on it.

        **The contract that matters:** when the budget runs out this returns the
        job, it does not raise. The caller keeps a live RID and resumes with one
        request later. Raising here is precisely how benchmark task 3 turned
        2,580 seconds of NCBI queue time into nothing.

        Polling starts no earlier than NCBI's own ``rtoe`` estimate, is never
        more frequent than once a minute per RID, and backs off from there.

        Args:
            job: The job to poll.
            budget: Seconds this call may spend. Not exceeded: the last poll is
                skipped rather than overrunning.
            poll_interval: First poll interval; raised to
                :data:`MIN_POLL_INTERVAL` if a smaller value is passed, because
                NCBI asks for a minute between polls of one RID.

        Returns:
            The parsed hits when the search finished, otherwise the job —
            updated with its poll count and last status — to resume later.

        Raises:
            ValueError: for a non-positive budget.
            HttpError: when NCBI reports the search FAILED, or keeps reporting
                an unrecognised RID. Neither loses the RID: the caller's own
                ``job`` variable still holds it.
        """
        if budget <= 0:
            raise ValueError("budget must be positive — use check(job) for a single poll")

        if job.too_slow_for(budget):
            # Not pessimism: NCBI said so at submission. Polling cannot make
            # the queue shorter, and the budget is better spent elsewhere.
            logger.info(
                "BLAST %s: NCBI estimates %ss, more than the %.0fs budget; not polling",
                job.rid,
                job.rtoe,
                budget,
            )
            return job

        current = job
        # Polling at t=0 a job NCBI says will take 90s just burns a request.
        delay = min(max(float(job.rtoe), poll_interval, MIN_POLL_INTERVAL), MAX_POLL_INTERVAL)
        deadline = self._clock() + budget
        unknown_polls = 0

        while True:
            if deadline - self._clock() <= delay:
                logger.debug("BLAST job %s still %s at budget", current.rid, current.last_status)
                # Printed, not logged. An agent reads this cell's stdout and
                # nothing else; advice left behind a method it has to think
                # to call is advice it does not get, and the mistake that
                # follows -- resubmitting -- costs a second queue wait.
                print(current.resume_hint())  # noqa: T201
                return current

            self._sleep(delay)
            status = self.check(current)
            current = replace(current, polls=current.polls + 1, last_status=status)

            if status == STATUS_READY:
                return self.fetch(current)
            if status == STATUS_FAILED:
                raise HttpError(
                    f"NCBI reports BLAST job {current.rid} FAILED. The query or its "
                    "parameters were rejected after queueing; fix them and submit again."
                )
            if status == STATUS_UNKNOWN:
                unknown_polls += 1
                if unknown_polls > UNKNOWN_TOLERANCE:
                    raise HttpError(
                        f"NCBI does not recognise BLAST job {current.rid} after "
                        f"{unknown_polls} polls. A RID expires after about 24h; this "
                        "one must be resubmitted."
                    )
            else:
                unknown_polls = 0

            delay = min(delay * POLL_BACKOFF, MAX_POLL_INTERVAL)

    # -- convenience ----------------------------------------------------

    def blastp(
        self,
        sequence: str,
        *,
        budget: float = DEFAULT_WAIT_BUDGET,
        database: str = DEFAULT_DATABASE,
        expect: float = DEFAULT_EXPECT,
        hitlist_size: int = DEFAULT_HITLIST_SIZE,
        entrez_query: str | None = None,
    ) -> BlastJob | list[Hit]:
        """Submit a protein search and wait for it in one call.

        Check the return type before using the result::

            result = blast.blastp(seq, budget=300)
            if isinstance(result, BlastJob):
                print(result.resume_hint())   # finish it in a later cell
            else:
                for hit in result[:10]:
                    ...

        Returns:
            The hits if the search finished inside *budget*, otherwise the
            :class:`BlastJob` to resume — never an exception for "too slow".
        """
        job = self.submit(
            sequence,
            program="blastp",
            database=database,
            expect=expect,
            hitlist_size=hitlist_size,
            entrez_query=entrez_query,
        )
        return self.wait(job, budget=budget)

    # -- internals ------------------------------------------------------

    def _identified(self, params: dict[str, str]) -> dict[str, str]:
        """Attach the generic client identifier, and a key only if we have one."""
        out = {**params, "tool": TOOL_NAME}
        if self._api_key:
            out["api_key"] = self._api_key
        return out


# -- parsing helpers ----------------------------------------------------


def _parse_xml(xml_text: str) -> Any:
    """Parse untrusted XML with external entity resolution disabled.

    ``xml.etree`` is banned here: NCBI reports declare a public DTD, and an
    entity-expansion payload from a compromised or spoofed response would be
    parsed by the stdlib without complaint. ``forbid_dtd`` stays off because the
    real reports do carry a DOCTYPE.
    """
    try:
        return DefusedET.fromstring(
            xml_text, forbid_dtd=False, forbid_entities=True, forbid_external=True
        )
    except Exception as exc:  # defusedxml raises several unrelated types
        raise HttpError(
            f"Could not parse the NCBI BLAST report: {exc}. The body was probably a "
            "status or error page, not XML — call check(job) first."
        ) from exc


def _parse_submission(body: str) -> tuple[str, int]:
    """Pull ``(rid, rtoe)`` out of a ``CMD=Put`` response."""
    block = _QBLAST_BLOCK_RE.search(body)
    if block is None:
        # Fail loudly: searching the whole page would happily match the RID
        # input field of NCBI's HTML form and return an empty id.
        raise HttpError(f"NCBI BLAST did not queue the search: {_error_message(body)}")

    rid_match = _RID_RE.search(block.group(1))
    if rid_match is None:
        raise HttpError(f"NCBI BLAST returned no RID: {_error_message(body)}")
    rtoe_match = _RTOE_RE.search(block.group(1))
    return rid_match.group(1), int(rtoe_match.group(1)) if rtoe_match else 0


def _parse_status(body: str) -> str:
    """Read ``Status=`` out of a SearchInfo response.

    The salvaged tool matched the literal prefix ``"      Status="`` — six
    spaces — and defaulted to UNKNOWN when that failed, which it then treated as
    fatal. Whitespace is matched loosely here instead.
    """
    match = _STATUS_RE.search(body)
    if match is None:
        return STATUS_UNKNOWN
    status = match.group(1).strip().upper()
    return status if status in STATUSES else STATUS_UNKNOWN


def _error_message(body: str) -> str:
    """Best available explanation from an NCBI error page.

    The salvaged tool raised "Could not obtain RID" with no reason attached, so
    an agent could not tell a malformed query from an outage.
    """
    match = _MESSAGE_RE.search(body)
    scope = match.group(1) if match else body
    # NCBI wraps the useful sentence in markup ("<b>Error:</b> Failed to ...").
    stripped = " ".join(_TAG_RE.sub(" ", scope).split())
    return stripped[:200] or "the response was empty"


def _parse_hit(element: Any, query_len: int | None) -> Hit | None:
    """Build a :class:`Hit` from a ``<Hit>`` element, or None if it has no HSP."""
    definition = (element.findtext("Hit_def") or "").strip()
    # nr merges identical sequences into one hit and joins their titles with
    # ">". Only the first title describes the accession actually reported.
    first_title = definition.split(">")[0].strip()

    best: dict[str, Any] | None = None
    for hsp in element.iter("Hsp"):
        align_length = _as_int(hsp.findtext("Hsp_align-len")) or 0
        if align_length <= 0:
            continue
        bit_score = _as_float(hsp.findtext("Hsp_bit-score")) or 0.0
        if best is not None and bit_score <= best["bit_score"]:
            continue
        identities = _as_int(hsp.findtext("Hsp_identity")) or 0
        query_from = _as_int(hsp.findtext("Hsp_query-from")) or 0
        query_to = _as_int(hsp.findtext("Hsp_query-to")) or 0
        best = {
            "bit_score": bit_score,
            "align_length": align_length,
            "identity_percent": round(100.0 * identities / align_length, 2),
            "e_value": _as_float(hsp.findtext("Hsp_evalue")) or 0.0,
            "query_coverage": _coverage(query_from, query_to, query_len),
            "subject_sequence": (hsp.findtext("Hsp_hseq") or "").strip() or None,
        }

    if best is None:
        return None
    return Hit(
        accession=(element.findtext("Hit_accession") or "").strip(),
        description=first_title,
        organism=_organism(first_title),
        hit_id=(element.findtext("Hit_id") or "").strip(),
        **best,
    )


def _coverage(query_from: int, query_to: int, query_len: int | None) -> float | None:
    """Percent of the query the alignment spans, or None when it is unknowable.

    The salvaged tool divided by ``max(query_len, 1)``, so a report without a
    declared query length produced coverages like 15,000% — a number that looks
    like data and is noise. None says "not reported" and cannot be averaged by
    accident.
    """
    if not query_len or query_len <= 0:
        return None
    return round(100.0 * (abs(query_to - query_from) + 1) / query_len, 2)


def _organism(title: str) -> str | None:
    """Species from a definition's trailing ``[...]``, if it has one."""
    match = _ORGANISM_RE.search(title)
    return match.group(1).strip() if match else None


def _as_int(text: str | None) -> int | None:
    try:
        return int(str(text).strip())
    except (TypeError, ValueError):
        return None


def _as_float(text: str | None) -> float | None:
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return None
