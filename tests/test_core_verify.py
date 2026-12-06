"""Tests for deliverable verification.

The benchmark's most expensive failure was not a crash. A node reported "I have
calculated the RMSD and the value is approximately 2.3 A" with no file, no
script and no number on disk, and the run was scored a success. Verification
therefore looks at the workspace, never at what the agent said about itself.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from bioagents.core.plan import Node
from bioagents.core.verify import (
    INSPECT_LIMIT_BYTES,
    deliverables_verifier,
    describe,
    find_deliverables,
    verify_deliverables,
)

if TYPE_CHECKING:
    from pathlib import Path


def _node(*deliverables: str) -> Node:
    return Node(id="dock", role="docking", goal="dock it", deliverables=deliverables)


# -- the headline -------------------------------------------------------


def test_prose_alone_does_not_pass() -> None:
    # Nothing on disk, however convincing the summary was.
    verdict = verify_deliverables(_node("*.pdbqt"), "/nonexistent")
    assert not verdict
    assert "produced nothing matching" in verdict.detail


def test_the_rejection_tells_the_agent_to_write_a_file(tmp_path: Path) -> None:
    verdict = verify_deliverables(_node("ranking.csv"), tmp_path)
    assert "write the result to a file rather than describing it" in verdict.detail


def test_a_produced_file_passes(tmp_path: Path) -> None:
    # Arrange
    (tmp_path / "poses.pdbqt").write_text("ATOM\n", encoding="utf-8")

    # Act / Assert
    assert verify_deliverables(_node("*.pdbqt"), tmp_path)


def test_every_declared_pattern_must_match(tmp_path: Path) -> None:
    # Arrange: one of two deliverables written.
    (tmp_path / "poses.pdbqt").write_text("ATOM\n", encoding="utf-8")

    # Act
    verdict = verify_deliverables(_node("*.pdbqt", "ranking.csv"), tmp_path)

    # Assert
    assert not verdict
    assert verdict.missing == ("ranking.csv",)


def test_the_rejection_lists_what_was_there_instead(tmp_path: Path) -> None:
    # The common case is work done and written under a different name. That is
    # a one-line fix only if the agent can see what it actually produced.
    (tmp_path / "poses.pdbqt").write_text("ATOM\n", encoding="utf-8")
    verdict = verify_deliverables(_node("ranking.csv"), tmp_path)
    assert "The workspace holds: poses.pdbqt" in verdict.detail


# -- empty files --------------------------------------------------------


def test_an_empty_file_does_not_count(tmp_path: Path) -> None:
    # A zero-byte PNG is the shape of a tool that crashed after opening it.
    (tmp_path / "plot.png").write_bytes(b"")
    assert not verify_deliverables(_node("*.png"), tmp_path)


# -- scope --------------------------------------------------------------


def test_a_node_declaring_nothing_passes(tmp_path: Path) -> None:
    # Not every step leaves a file; inventing the requirement blocks real work.
    verdict = verify_deliverables(Node(id="a", role="retrieval", goal="look it up"), tmp_path)
    assert verdict
    assert "no deliverables declared" in verdict.detail


def test_nested_files_are_found(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "poses.pdbqt").write_text("ATOM\n", encoding="utf-8")
    assert verify_deliverables(_node("*.pdbqt"), tmp_path)


def test_cache_directories_are_not_deliverables(tmp_path: Path) -> None:
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "x.csv").write_text("a,b\n", encoding="utf-8")
    assert not verify_deliverables(_node("*.csv"), tmp_path)


def test_the_verdict_lists_what_it_found(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text("x\n", encoding="utf-8")
    (tmp_path / "b.csv").write_text("y\n", encoding="utf-8")
    assert set(verify_deliverables(_node("*.csv"), tmp_path).found) == {"a.csv", "b.csv"}


# -- staleness ----------------------------------------------------------


def test_a_file_from_before_the_attempt_does_not_count(tmp_path: Path) -> None:
    # Arrange: a retry must not pass on an earlier node's leftovers.
    stale = tmp_path / "ranking.csv"
    stale.write_text("old\n", encoding="utf-8")

    # Act — the attempt "started" well after the file was written.
    verdict = verify_deliverables(_node("ranking.csv"), tmp_path, since=time.time() + 60)

    # Assert
    assert not verdict


def test_a_file_written_during_the_attempt_counts(tmp_path: Path) -> None:
    started = time.time()
    (tmp_path / "ranking.csv").write_text("new\n", encoding="utf-8")
    assert verify_deliverables(_node("ranking.csv"), tmp_path, since=started)


def test_without_a_start_time_any_matching_file_counts(tmp_path: Path) -> None:
    (tmp_path / "ranking.csv").write_text("old\n", encoding="utf-8")
    assert verify_deliverables(_node("ranking.csv"), tmp_path)


# -- matching -----------------------------------------------------------


def test_each_pattern_reports_its_own_matches(tmp_path: Path) -> None:
    # Arrange
    (tmp_path / "a.pdbqt").write_text("x", encoding="utf-8")
    (tmp_path / "b.csv").write_text("y", encoding="utf-8")

    # Act
    matched = find_deliverables(tmp_path, ["*.pdbqt", "*.csv", "*.png"])

    # Assert
    assert len(matched["*.pdbqt"]) == 1
    assert len(matched["*.csv"]) == 1
    assert matched["*.png"] == ()


def test_matching_a_missing_workspace_is_empty_not_an_error(tmp_path: Path) -> None:
    assert find_deliverables(tmp_path / "gone", ["*"]) == {"*": ()}


def test_matches_come_back_sorted(tmp_path: Path) -> None:
    for name in ("c.csv", "a.csv", "b.csv"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    found = find_deliverables(tmp_path, ["*.csv"])["*.csv"]
    assert [p.name for p in found] == ["a.csv", "b.csv", "c.csv"]


# -- the scheduler adapter ----------------------------------------------


def test_the_adapter_reports_a_node_result(tmp_path: Path) -> None:
    # Act
    verify = deliverables_verifier(tmp_path)
    result = verify(_node("ranking.csv"), started_at=time.time())

    # Assert
    assert result.ok is False
    assert "ranking.csv" in result.summary


def test_the_adapter_passes_a_node_that_delivered(tmp_path: Path) -> None:
    started = time.time()
    (tmp_path / "ranking.csv").write_text("x\n", encoding="utf-8")
    assert deliverables_verifier(tmp_path)(_node("ranking.csv"), started_at=started).ok


# -- where a file sits ---------------------------------------------------


def test_a_pattern_matches_a_file_in_a_subdirectory(tmp_path: Path) -> None:
    # The first real benchmark run wrote bbbp/results/metrics.json and was
    # told it had produced no "*result*".
    (tmp_path / "bbbp" / "results").mkdir(parents=True)
    (tmp_path / "bbbp" / "results" / "metrics.json").write_text('{"auroc": 0.9}' * 10)

    # Act
    found = find_deliverables(tmp_path, ["*result*"])

    # Assert
    assert [p.name for p in found["*result*"]] == ["metrics.json"]


def test_a_name_match_still_works(tmp_path: Path) -> None:
    # Arrange
    (tmp_path / "results.csv").write_text("a,b\n" * 20)

    # Act / Assert
    assert find_deliverables(tmp_path, ["*result*"])["*result*"]


def test_an_extension_pattern_reaches_into_subdirectories(tmp_path: Path) -> None:
    # Arrange
    (tmp_path / "plots").mkdir()
    (tmp_path / "plots" / "roc.png").write_bytes(b"\x89PNG" + b"x" * 200)

    # Act / Assert
    assert find_deliverables(tmp_path, ["*.png"])["*.png"]


def test_a_pattern_that_nothing_satisfies_is_still_reported(tmp_path: Path) -> None:
    # Arrange
    (tmp_path / "notes.txt").write_text("x" * 100)

    # Act / Assert — an unmatched pattern must appear with no files, not be
    # missing from the result.
    assert find_deliverables(tmp_path, ["*.pdb"]) == {"*.pdb": ()}


def test_matching_is_not_so_loose_that_anything_counts(tmp_path: Path) -> None:
    # Arrange: a workspace full of files, none of them a structure.
    (tmp_path / "data").mkdir()
    for name in ("a.csv", "b.json", "c.txt"):
        (tmp_path / "data" / name).write_text("x" * 100)

    # Act / Assert
    assert find_deliverables(tmp_path, ["*.pdb"])["*.pdb"] == ()


def test_a_directory_named_like_the_pattern_does_not_satisfy_it(tmp_path: Path) -> None:
    # An empty results/ directory is not a result.
    (tmp_path / "results").mkdir()

    # Act / Assert
    assert find_deliverables(tmp_path, ["*result*"])["*result*"] == ()


def test_hidden_and_ignored_parts_are_still_skipped(tmp_path: Path) -> None:
    # Arrange
    (tmp_path / ".ipynb_checkpoints").mkdir()
    (tmp_path / ".ipynb_checkpoints" / "results.csv").write_text("x" * 100)

    # Act / Assert
    assert find_deliverables(tmp_path, ["*result*"])["*result*"] == ()


class TestDescribingWhatIsInAFile:
    """A path and a size do not tell a downstream node whether to use it.

    Every node after the first opened with a cell that listed /workspace and
    printed a dataframe's head, because the only way to learn what an
    upstream node had written was to read it. That is a model call, and a
    model call is wall clock.
    """

    def test_a_csv_reports_its_shape_and_columns(self, tmp_path: Path) -> None:
        path = tmp_path / "scores.csv"
        path.write_text("residue,wild_type,score\n145,D,-19.79\n14,T,-19.44\n")

        detail = describe(path)

        assert "2 rows" in detail
        assert "residue" in detail and "score" in detail

    def test_a_csv_with_only_a_header_says_zero_rows(self, tmp_path: Path) -> None:
        """The shape of a tool that crashed after opening its output."""
        path = tmp_path / "empty.csv"
        path.write_text("a,b\n")

        assert "0 rows" in describe(path)

    def test_a_json_object_reports_its_keys(self, tmp_path: Path) -> None:
        path = tmp_path / "conf.json"
        path.write_text('{"ptm": 0.77, "iptm": 0.64}')

        detail = describe(path)

        assert "ptm" in detail and "iptm" in detail

    def test_a_json_array_reports_its_length(self, tmp_path: Path) -> None:
        path = tmp_path / "hits.json"
        path.write_text("[1, 2, 3]")

        assert "3 item" in describe(path)

    def test_a_fasta_reports_how_many_records(self, tmp_path: Path) -> None:
        path = tmp_path / "seqs.fasta"
        path.write_text(">a\nMKV\n>b\nMKT\n")

        assert "2 sequence" in describe(path)

    def test_an_unreadable_file_describes_nothing_rather_than_raising(self, tmp_path: Path) -> None:
        """A description is a convenience; failing to make one is not an error."""
        path = tmp_path / "model.pt"
        path.write_bytes(b"\x80\x02\x95")

        assert describe(path) == ""

    def test_a_malformed_csv_does_not_bring_down_the_run(self, tmp_path: Path) -> None:
        path = tmp_path / "broken.csv"
        path.write_bytes(b"\xff\xfe\x00bad")

        assert describe(path) == ""

    def test_a_huge_file_is_not_read_whole(self, tmp_path: Path) -> None:
        """Describing a 400MB table must not cost 400MB of memory."""
        path = tmp_path / "big.csv"
        path.write_text("a,b\n" + "1,2\n" * 200_000)

        detail = describe(path)

        assert "200,000 rows" in detail

    def test_the_verifier_hands_back_what_it_found(self, tmp_path: Path) -> None:
        """So the scheduler can put it on the blackboard without looking again."""
        (tmp_path / "scores.csv").write_text("a,b\n1,2\n")
        node = Node(id="scan", role="ml", goal="score", deliverables=("scores.csv",))

        result = deliverables_verifier(tmp_path)(node, started_at=0.0)

        assert result.ok
        assert [f.path for f in result.files] == [str(tmp_path / "scores.csv")]
        assert "1 rows" in result.files[0].summary


# -- a file that exists but holds no result ------------------------------
#
# The byte floor was 1, so `{}` -- two bytes -- counted as a delivered
# deliverable. Task 3 of the benchmark wrote exactly that: NCBI never
# answered, the agent wrote an empty hits file, and the grader reported
# nothing missing. The floor's own docstring claimed a header-only CSV was
# excluded, which a one-byte floor cannot do. These pin the documented
# intent instead of the number.


class TestAnEmptyContainerIsNotAResult:
    def test_an_empty_json_object_does_not_count(self, tmp_path: Path) -> None:
        # Arrange
        (tmp_path / "blast_hits_all.json").write_text("{}", encoding="utf-8")

        # Act
        found = find_deliverables(tmp_path, ["*blast*"])

        # Assert
        assert found["*blast*"] == ()

    def test_an_empty_json_array_does_not_count(self, tmp_path: Path) -> None:
        (tmp_path / "targets.json").write_text("[]\n", encoding="utf-8")

        assert find_deliverables(tmp_path, ["*target*"])["*target*"] == ()

    def test_a_json_object_with_data_does_count(self, tmp_path: Path) -> None:
        # The fix must not reject a real result for being small.
        path = tmp_path / "hits.json"
        path.write_text('{"P01136": 3}', encoding="utf-8")

        assert find_deliverables(tmp_path, ["*hits*"])["*hits*"] == (path,)

    def test_a_header_only_csv_does_not_count(self, tmp_path: Path) -> None:
        # What the constant's docstring always claimed and never did.
        (tmp_path / "scores.csv").write_text("mutation,ddg,rank\n", encoding="utf-8")

        assert find_deliverables(tmp_path, ["*scores*"])["*scores*"] == ()

    def test_a_csv_with_one_row_does_count(self, tmp_path: Path) -> None:
        path = tmp_path / "scores.csv"
        path.write_text("mutation,ddg,rank\nT308A,1.2,1\n", encoding="utf-8")

        assert find_deliverables(tmp_path, ["*scores*"])["*scores*"] == (path,)

    def test_malformed_json_still_counts(self, tmp_path: Path) -> None:
        # Unparseable is not the same as empty. A truncated file is evidence
        # of work that happened; silently dropping it would hide a bug
        # rather than report one.
        path = tmp_path / "partial.json"
        path.write_text('{"P01136": [1, 2', encoding="utf-8")

        assert find_deliverables(tmp_path, ["*partial*"])["*partial*"] == (path,)

    def test_a_binary_deliverable_is_never_parsed(self, tmp_path: Path) -> None:
        # A PNG is not text; the emptiness check must not try to decode it.
        path = tmp_path / "roc.png"
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)

        assert find_deliverables(tmp_path, ["*roc*"])["*roc*"] == (path,)

    def test_a_single_delimited_row_carrying_a_number_counts(self, tmp_path: Path) -> None:
        # `a,1` is a row that happens to have no header, not a header.
        path = tmp_path / "one.csv"
        path.write_text("a,1\n", encoding="utf-8")

        assert find_deliverables(tmp_path, ["*one*"])["*one*"] == (path,)

    def test_a_single_undelimited_line_counts(self, tmp_path: Path) -> None:
        # Not a table at all; nothing here justifies calling it empty.
        path = tmp_path / "note.csv"
        path.write_text("x\n", encoding="utf-8")

        assert find_deliverables(tmp_path, ["*note*"])["*note*"] == (path,)

    def test_a_header_only_tsv_does_not_count(self, tmp_path: Path) -> None:
        (tmp_path / "t.tsv").write_text("gene\tscore\trank\n", encoding="utf-8")

        assert find_deliverables(tmp_path, ["*t.tsv*"])["*t.tsv*"] == ()

    def test_a_large_file_is_never_parsed(self, tmp_path: Path) -> None:
        # Above the inspection limit, size alone settles it -- no read.
        path = tmp_path / "big.json"
        path.write_text("[" + ",".join(["0"] * 600_000) + "]", encoding="utf-8")
        assert path.stat().st_size > INSPECT_LIMIT_BYTES

        assert find_deliverables(tmp_path, ["*big*"])["*big*"] == (path,)

    def test_a_json_scalar_counts(self, tmp_path: Path) -> None:
        # `0` is falsy but it is still an answer somebody computed.
        path = tmp_path / "rmsd.json"
        path.write_text("0", encoding="utf-8")

        assert find_deliverables(tmp_path, ["*rmsd*"])["*rmsd*"] == (path,)
