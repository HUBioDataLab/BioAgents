"""Tests for the blackboard.

Two properties are the whole point. A fact is clipped at record time, so one
agent dumping a dataframe cannot grow everyone else's prompt — the previous
system had nowhere to put payloads and one transcript reached 10.5M tokens
against a 1M-token model. And a node sees only what its own dependencies
produced, so nobody pays strong-model prices to read work with no bearing on
theirs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from bioagents.core.blackboard import (
    MAX_FACT_CHARS,
    ArtifactRef,
    Blackboard,
    Fact,
    scan_workspace,
)
from bioagents.core.plan import Node, TaskGraph

if TYPE_CHECKING:
    from pathlib import Path

_GRAPH = TaskGraph.from_dict(
    {
        "goal": "dock the actives",
        "nodes": [
            {"id": "structure", "role": "retrieval", "goal": "fetch 1HSG"},
            {"id": "actives", "role": "retrieval", "goal": "fetch actives"},
            {"id": "papers", "role": "literature", "goal": "read the literature"},
            {
                "id": "dock",
                "role": "docking",
                "goal": "dock them",
                "depends_on": ["structure", "actives"],
            },
            {"id": "report", "role": "reporter", "goal": "write up", "depends_on": ["dock"]},
        ],
    }
)


def _node(node_id: str) -> Node:
    return _GRAPH.by_id[node_id]


# -- bounding -----------------------------------------------------------


def test_a_long_fact_is_clipped_when_it_is_recorded() -> None:
    # Arrange: an agent printing a whole dataframe.
    board = Blackboard()

    # Act
    fact = board.record(_node("actives"), "x" * 50_000)

    # Assert
    assert len(fact.text) < 50_000
    assert "not kept on the blackboard" in fact.text


def test_the_clip_says_how_much_was_dropped() -> None:
    # Trailing off silently hides that anything was lost.
    board = Blackboard()
    fact = board.record(_node("actives"), "y" * (MAX_FACT_CHARS + 1234))
    assert "1,234 more characters" in fact.text


def test_a_short_fact_is_kept_whole() -> None:
    board = Blackboard()
    fact = board.record(_node("actives"), "  CHEMBL4282 is human AKT1  ")
    assert fact.text == "CHEMBL4282 is human AKT1"
    assert fact.role == "retrieval"
    # Text whose stripped length equals the exact limit is kept without clipping.
    exact = Blackboard(max_fact_chars=10).record(_node("actives"), "0123456789")
    assert exact.text == "0123456789"


def test_the_clip_limit_is_configurable() -> None:
    board = Blackboard(max_fact_chars=10)
    assert board.record(_node("actives"), "z" * 100).text.startswith("z" * 10)


# -- artifacts ----------------------------------------------------------


def test_an_artifact_is_recorded_by_reference_not_by_value(tmp_path: Path) -> None:
    # Arrange: files are the real shared state; the bytes never travel.
    path = tmp_path / "poses.pdbqt"
    path.write_text("A" * 5000, encoding="utf-8")
    board = Blackboard()

    # Act
    ref = board.record_artifact(_node("dock"), path, summary="9 docked poses")

    # Assert
    assert ref.size_bytes == 5000
    assert "A" * 100 not in ref.render()
    assert "9 docked poses" in ref.render()


def test_an_artifact_path_is_relative_to_the_workspace(tmp_path: Path) -> None:
    # So a blackboard is portable between the host and the container.
    workspace = tmp_path / "run"
    (workspace / "out").mkdir(parents=True)
    path = workspace / "out" / "ranking.csv"
    path.write_text("a,b\n", encoding="utf-8")

    ref = Blackboard().record_artifact(_node("dock"), path, workspace=workspace)
    assert ref.path == "out/ranking.csv"


def test_an_artifact_outside_the_workspace_keeps_its_full_path(tmp_path: Path) -> None:
    path = tmp_path / "elsewhere.txt"
    path.write_text("x", encoding="utf-8")
    ref = Blackboard().record_artifact(_node("dock"), path, workspace=tmp_path / "run")
    assert str(path) in ref.path


def test_a_missing_file_is_recorded_with_zero_size(tmp_path: Path) -> None:
    # Recording it anyway keeps the claim visible for the verifier to reject.
    ref = Blackboard().record_artifact(_node("dock"), tmp_path / "never_written.csv")
    assert ref.size_bytes == 0


def test_an_artifact_summary_is_also_bounded(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    path.write_text("x", encoding="utf-8")
    board = Blackboard()
    # Default summary is empty; summaries up to 300 chars are kept whole, 301+ clipped.
    assert board.record_artifact(_node("dock"), path).summary == ""
    assert board.record_artifact(_node("dock"), path, summary="s" * 300).summary == "s" * 300
    clipped = board.record_artifact(_node("dock"), path, summary="s" * 301)
    assert "1 more characters not kept on the blackboard" in clipped.summary


# -- targeting ----------------------------------------------------------


def test_a_node_sees_what_its_dependencies_established() -> None:
    # Arrange
    board = Blackboard()
    board.record(_node("structure"), "fetched 1HSG")
    board.record(_node("actives"), "12 actives under 100 nM")

    # Act
    context = board.context_for(_node("dock"), _GRAPH)

    # Assert
    assert "fetched 1HSG" in context
    assert "12 actives" in context


def test_a_node_does_not_pay_for_unrelated_work() -> None:
    # The main cost lever: the previous system gave every agent everything.
    board = Blackboard()
    board.record(_node("structure"), "fetched 1HSG")
    board.record(_node("papers"), "nineteen papers on HIV protease")

    context = board.context_for(_node("dock"), _GRAPH)

    assert "nineteen papers" not in context


def test_context_reaches_through_the_whole_dependency_chain() -> None:
    # report depends on dock, which depends on structure.
    board = Blackboard()
    board.record(_node("structure"), "fetched 1HSG")
    assert "fetched 1HSG" in board.context_for(_node("report"), _GRAPH)


def test_a_first_layer_node_starts_from_the_goal_alone() -> None:
    board = Blackboard()
    board.record(_node("papers"), "something")
    assert board.context_for(_node("structure"), _GRAPH) == ""


def test_context_lists_only_the_relevant_artifacts(tmp_path: Path) -> None:
    # Arrange
    board = Blackboard()
    for node_id, name in (("structure", "1hsg.pdb"), ("papers", "notes.md")):
        path = tmp_path / name
        path.write_text("x", encoding="utf-8")
        board.record_artifact(_node(node_id), path, workspace=tmp_path)

    # Act
    context = board.context_for(_node("dock"), _GRAPH)

    # Assert
    assert "1hsg.pdb" in context
    assert "notes.md" not in context


def test_context_is_capped_even_with_many_upstream_facts() -> None:
    board = Blackboard()
    for index in range(200):
        board.record(_node("structure"), f"fact {index}: " + "q" * 500)
    assert len(board.context_for(_node("dock"), _GRAPH)) < 14_000


def test_upstream_is_transitive_and_not_the_node_itself() -> None:
    board = Blackboard()
    assert set(board.upstream_of(_node("report"), _GRAPH)) == {"dock", "structure", "actives"}


# -- failures -----------------------------------------------------------


def test_a_failure_is_kept_so_a_retry_can_see_it() -> None:
    # A retry that cannot see why the last attempt failed repeats it.
    board = Blackboard()
    board.record_failure(_node("dock"), "meeko could not type the ligand")

    assert board.failed() == ("dock",)
    assert "FAILED" in board.facts[0].render()


def test_a_failure_reaches_the_nodes_downstream_of_it() -> None:
    board = Blackboard()
    board.record_failure(_node("structure"), "404 from RCSB")
    assert "404 from RCSB" in board.context_for(_node("dock"), _GRAPH)


def test_a_node_that_succeeded_is_not_listed_as_failed() -> None:
    board = Blackboard()
    board.record(_node("dock"), "ranked 12 ligands")
    assert board.failed() == ()


def test_each_failed_node_is_listed_once() -> None:
    board = Blackboard()
    board.record_failure(_node("dock"), "first")
    board.record_failure(_node("dock"), "second")
    assert board.failed() == ("dock",)


# -- the digest ---------------------------------------------------------


def test_the_digest_covers_every_node(tmp_path: Path) -> None:
    # Arrange
    board = Blackboard()
    board.record(_node("structure"), "fetched 1HSG")
    board.record(_node("papers"), "nineteen papers")
    path = tmp_path / "ranking.csv"
    path.write_text("x", encoding="utf-8")
    board.record_artifact(_node("dock"), path, workspace=tmp_path)

    # Act
    digest = board.digest()

    # Assert
    assert "fetched 1HSG" in digest
    assert "nineteen papers" in digest
    assert "ranking.csv" in digest


def test_notes_stay_out_of_the_digest() -> None:
    board = Blackboard()
    board.record(_node("structure"), "internal scratch", kind="note")
    assert "internal scratch" not in board.digest()


def test_the_digest_is_bounded_too() -> None:
    board = Blackboard()
    for index in range(500):
        board.record(_node("structure"), f"{index} " + "w" * 1000)
    assert len(board.digest()) < 30_000


# -- bookkeeping --------------------------------------------------------


def test_facts_come_back_in_the_order_they_were_made() -> None:
    board = Blackboard()
    board.record(_node("structure"), "first")
    board.record(_node("actives"), "second")
    assert [f.text for f in board.facts] == ["first", "second"]


def test_the_board_knows_how_much_it_holds() -> None:
    board = Blackboard()
    board.record(_node("structure"), "x")
    assert len(board) == 1


def test_the_board_serialises_for_a_run_record(tmp_path: Path) -> None:
    # Arrange
    board = Blackboard()
    board.record(_node("structure"), "fetched")
    path = tmp_path / "f.csv"
    path.write_text("x", encoding="utf-8")
    board.record_artifact(_node("dock"), path, workspace=tmp_path)

    # Act
    data = board.to_dict()

    # Assert
    assert set(data["facts"][0]) == {"node_id", "role", "kind", "text", "created_at"}
    assert data["facts"][0]["node_id"] == "structure"
    assert data["facts"][0]["role"] == "retrieval"
    assert data["facts"][0]["kind"] == "result"
    assert data["facts"][0]["text"] == "fetched"
    assert data["artifacts"][0] == {
        "path": "f.csv",
        "node_id": "dock",
        "size_bytes": 1,
        "summary": "",
    }


def test_a_fact_renders_with_its_node_and_role() -> None:
    assert (
        Fact(node_id="dock", role="docking", kind="result", text="done").render()
        == "[dock (docking)] done"
    )
    assert (
        Fact(node_id="dock", role="docking", kind="failure", text="boom").render()
        == "[dock (docking)] FAILED: boom"
    )
    assert (
        Fact(node_id="dock", role="docking", kind="note", text="memo").render()
        == "[dock (docking)] note: memo"
    )


def test_an_artifact_renders_its_size() -> None:
    assert (
        ArtifactRef(path="x.csv", node_id="dock", size_bytes=1234).render()
        == "x.csv (1,234 B, from dock)"
    )
    assert (
        ArtifactRef(path="x.csv", node_id="dock", size_bytes=1234, summary="top 10").render()
        == "x.csv (1,234 B, from dock) — top 10"
    )


def test_concurrent_writers_do_not_lose_facts() -> None:
    # The scheduler dispatches a whole layer at once.
    import threading

    board = Blackboard()

    def writer(index: int) -> None:
        for step in range(50):
            board.record(_node("structure"), f"{index}-{step}")

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(board) == 400


# -- workspace scanning -------------------------------------------------


def test_scanning_finds_files_recursively(tmp_path: Path) -> None:
    # Arrange
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.csv").write_text("x", encoding="utf-8")
    (tmp_path / "sub" / "b.png").write_text("x", encoding="utf-8")

    # Act / Assert — checking files is what stops prose scoring as a result.
    assert len(scan_workspace(tmp_path)) == 2


def test_scanning_matches_a_deliverable_pattern(tmp_path: Path) -> None:
    (tmp_path / "poses.pdbqt").write_text("x", encoding="utf-8")
    (tmp_path / "notes.md").write_text("x", encoding="utf-8")
    found = scan_workspace(tmp_path, patterns=["*.pdbqt"])
    assert [p.name for p in found] == ["poses.pdbqt"]


def test_scanning_can_ignore_directories(tmp_path: Path) -> None:
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "x.pyc").write_text("x", encoding="utf-8")
    (tmp_path / "real.csv").write_text("x", encoding="utf-8")
    found = scan_workspace(tmp_path, ignore=["__pycache__"])
    assert [p.name for p in found] == ["real.csv"]


def test_scanning_a_missing_directory_is_empty_not_an_error(tmp_path: Path) -> None:
    assert scan_workspace(tmp_path / "nope") == []


def test_scanning_does_not_report_directories(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    assert scan_workspace(tmp_path) == []


def test_a_file_matching_two_patterns_is_listed_once(tmp_path: Path) -> None:
    (tmp_path / "results.csv").write_text("x", encoding="utf-8")
    assert len(scan_workspace(tmp_path, patterns=["*.csv", "results*"])) == 1


# -- steering -----------------------------------------------------------


def test_a_steer_reaches_a_node_with_no_upstream() -> None:
    # Arrange: steering is the one thing deliberately not scoped. A note
    # saying "use the 2024 release" is useless if only the node that happened
    # to be running hears it.
    board = Blackboard()
    graph = TaskGraph(nodes=(Node(id="a", role="coder", goal="g"),))
    board.steer("Use the 2024 release, not the latest.")

    # Act
    context = board.context_for(graph.nodes[0], graph)

    # Assert
    assert "Use the 2024 release" in context
    assert "override the goal" in context


def test_steers_are_listed_in_the_order_they_were_given() -> None:
    # Arrange
    board = Blackboard()
    graph = TaskGraph(nodes=(Node(id="a", role="coder", goal="g"),))

    # Act
    board.steer("First.")
    board.steer("Second.")

    # Assert
    assert board.steers == ("First.", "Second.")
    context = board.context_for(graph.nodes[0], graph)
    assert context.index("First.") < context.index("Second.")


def test_an_empty_steer_is_ignored() -> None:
    # A stray Enter in the steering box must not add a blank instruction.
    board = Blackboard()

    # Act
    returned = board.steer("   \n ")

    # Assert
    assert returned == ""
    assert board.steers == ()


def test_a_steer_is_clipped_like_any_other_fact() -> None:
    # Arrange
    board = Blackboard(max_fact_chars=50)

    # Act
    note = board.steer("x" * 500)

    # Assert — clipped, and saying so rather than trailing off.
    assert note.startswith("x" * 50)
    assert "450 more characters" in note


def test_steering_alone_is_enough_context_to_report() -> None:
    # Arrange: a first-layer node with nothing established yet.
    board = Blackboard()
    graph = TaskGraph(nodes=(Node(id="a", role="coder", goal="g"),))

    # Act / Assert
    assert board.context_for(graph.nodes[0], graph) == ""
    board.steer("Stop after the first ten.")
    assert board.context_for(graph.nodes[0], graph) != ""


def test_upstream_deduplicates_diamond_ancestors_without_dropping_siblings() -> None:
    # A shared ancestor appears twice in the BFS frontier; skipping the repeat
    # must continue scanning later entries (here `extra`) rather than breaking.
    graph = TaskGraph.from_dict(
        {
            "nodes": [
                {"id": "shared", "role": "retrieval", "goal": "g"},
                {"id": "extra", "role": "retrieval", "goal": "g"},
                {"id": "left", "role": "coder", "goal": "g", "depends_on": ["shared"]},
                {
                    "id": "right",
                    "role": "coder",
                    "goal": "g",
                    "depends_on": ["shared", "extra"],
                },
                {"id": "join", "role": "reporter", "goal": "g", "depends_on": ["left", "right"]},
            ]
        }
    )

    upstream = Blackboard().upstream_of(graph.by_id["join"], graph)

    assert upstream == ("left", "right", "shared", "extra")


def test_context_excludes_own_history_by_default_and_includes_it_on_retry() -> None:
    # Arrange — dock recorded a failed attempt; a fresh call hides own history,
    # while a retry explicitly asks for it.
    board = Blackboard()
    board.record_failure(_node("dock"), "ligand typing failed")

    # Act / Assert
    assert board.context_for(_node("dock"), _GRAPH) == ""
    retry_ctx = board.context_for(_node("dock"), _GRAPH, include_own_history=True)
    assert "ligand typing failed" in retry_ctx


def test_context_and_digest_sections_are_clearly_formatted(tmp_path: Path) -> None:
    # Arrange — populate steers, upstream facts, and an artifact.
    board = Blackboard()
    board.steer("Use 2024 release")
    board.record(_node("structure"), "fetched 1HSG")
    artifact = tmp_path / "1hsg.pdb"
    artifact.write_text("ATOM", encoding="utf-8")
    board.record_artifact(_node("structure"), artifact, workspace=tmp_path, summary="receptor")

    # Act
    context = board.context_for(_node("dock"), _GRAPH)
    digest = board.digest()

    # Assert
    assert context == (
        "Instructions from the operator, which override the goal:\n"
        "- Use 2024 release\n"
        "\n"
        "Established by earlier steps:\n"
        "- [structure (retrieval)] fetched 1HSG\n"
        "\n"
        "Files already in the workspace:\n"
        "- 1hsg.pdb (4 B, from structure) — receptor"
    )
    assert digest == (
        "Findings:\n"
        "- [structure (retrieval)] fetched 1HSG\n"
        "\n"
        "Artifacts produced:\n"
        "- 1hsg.pdb (4 B, from structure) — receptor"
    )
