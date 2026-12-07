"""Tests for deriving a plan's dependencies from its data flow.

A declared edge is a claim nothing can check. Every plan the benchmark
produced was a straight chain -- five runs, all ``width 1``, nothing ever
running beside anything else -- because nothing stopped the planner from
ordering work that had no reason to be ordered. The multi-agent system was
paying coordination costs and collecting none of the parallelism it exists
for. An edge derived from a file one node writes and another reads is a
fact, and false serialisation stops being expressible.
"""

from __future__ import annotations

from bioagents.core.plan import Node, TaskGraph, wire


def _node(node_id: str, *, inputs: tuple[str, ...] = (), gives: tuple[str, ...] = ()) -> Node:
    return Node(
        id=node_id,
        role="coder",
        goal=f"do {node_id}",
        inputs=inputs,
        deliverables=gives,
    )


class TestWiring:
    def test_a_node_depends_on_whoever_writes_what_it_reads(self) -> None:
        fetch = _node("fetch", gives=("cdk2.fasta",))
        score = _node("score", inputs=("cdk2.fasta",), gives=("scores.csv",))

        wired = {n.id: n for n in wire([fetch, score])}

        assert wired["score"].depends_on == ("fetch",)
        assert wired["fetch"].depends_on == ()

    def test_nodes_that_share_no_files_run_beside_each_other(self) -> None:
        """The case that cost the benchmark its wall clock.

        An ESM scan and a literature search for the same protein touch none
        of each other's files, yet were ordered one after the other: 194s
        and 382s run serially where 382s would have done.
        """
        fetch = _node("fetch", gives=("cdk2.fasta",))
        esm = _node("esm", inputs=("cdk2.fasta",), gives=("scores.csv",))
        lit = _node("lit", inputs=("cdk2.fasta",), gives=("evidence.json",))

        graph = TaskGraph(nodes=wire([fetch, esm, lit]), goal="g")

        assert graph.width > 1
        assert {n.id for n in graph.layers()[1]} == {"esm", "lit"}

    def test_a_glob_deliverable_matches_a_concrete_input(self) -> None:
        producer = _node("make", gives=("*.pdb",))
        consumer = _node("use", inputs=("4gv1.pdb",))

        assert {n.id: n.depends_on for n in wire([producer, consumer])}["use"] == ("make",)

    def test_a_concrete_deliverable_matches_a_glob_input(self) -> None:
        producer = _node("make", gives=("4gv1.pdb",))
        consumer = _node("use", inputs=("*.pdb",))

        assert {n.id: n.depends_on for n in wire([producer, consumer])}["use"] == ("make",)

    def test_a_file_nobody_produces_makes_no_edge(self) -> None:
        """Reading from the network or the image is not a dependency."""
        lone = _node("fetch", inputs=("https://rcsb.org/4gv1",), gives=("4gv1.pdb",))

        assert wire([lone])[0].depends_on == ()

    def test_wiring_cannot_make_a_cycle(self) -> None:
        """Two nodes that each read the other's output would deadlock.

        Edges only ever point forward through the plan, so a graph that
        cannot be scheduled cannot be built.
        """
        first = _node("a", inputs=("b.txt",), gives=("a.txt",))
        second = _node("b", inputs=("a.txt",), gives=("b.txt",))

        graph = TaskGraph(nodes=wire([first, second]), goal="g")  # must not raise

        assert graph.by_id["b"].depends_on == ("a",)
        assert graph.by_id["a"].depends_on == ()

    def test_a_node_does_not_depend_on_itself(self) -> None:
        """A node that rewrites a file it also reads is one step, not two."""
        solo = _node("refine", inputs=("model.pt",), gives=("model.pt",))

        assert wire([solo])[0].depends_on == ()

    def test_an_explicit_edge_survives_when_no_node_declares_inputs(self) -> None:
        """Plans written before inputs existed still schedule correctly."""
        first = Node(id="a", role="coder", goal="a")
        second = Node(id="b", role="coder", goal="b", depends_on=("a",))

        assert {n.id: n.depends_on for n in wire([first, second])}["b"] == ("a",)

    def test_declared_order_does_not_by_itself_create_an_edge(self) -> None:
        """Listing one node after another is not a reason to wait for it."""
        first = _node("a", gives=("a.txt",))
        second = _node("b", gives=("b.txt",))

        assert all(n.depends_on == () for n in wire([first, second]))


class TestWidth:
    def test_a_plan_of_independent_nodes_has_width_equal_to_its_size(self) -> None:
        nodes = wire([_node(f"n{i}", gives=(f"{i}.txt",)) for i in range(4)])

        assert TaskGraph(nodes=nodes, goal="g").width == 4

    def test_a_genuine_chain_is_still_serial(self) -> None:
        """Real data dependencies must survive: correctness beats speed."""
        nodes = wire(
            [
                _node("a", gives=("a.txt",)),
                _node("b", inputs=("a.txt",), gives=("b.txt",)),
                _node("c", inputs=("b.txt",), gives=("c.txt",)),
            ]
        )

        assert TaskGraph(nodes=nodes, goal="g").width == 1


class TestWiringHappensWhereverAGraphIsBuilt:
    """Edges are derived, not declared — on every construction path.

    Deriving them only in ``from_dict`` meant a graph built in code kept
    whatever edges it was given, so the rule held for the planner's output
    and nowhere else. A plan is a plan however it arrived.
    """

    def test_a_graph_built_directly_is_wired_from_its_data_flow(self) -> None:
        graph = TaskGraph(
            nodes=(
                Node(id="fetch", role="retrieval", goal="fetch", deliverables=("4gv1.pdb",)),
                Node(id="dock", role="docking", goal="dock", inputs=("4gv1.pdb",)),
            )
        )

        assert graph.by_id["dock"].depends_on == ("fetch",)

    def test_a_node_declaring_no_inputs_keeps_the_edges_it_was_given(self) -> None:
        """Plans written before data flow existed still schedule as they did."""
        graph = TaskGraph(
            nodes=(
                Node(id="a", role="retrieval", goal="a"),
                Node(id="b", role="ml", goal="b", depends_on=("a",)),
            )
        )

        assert graph.by_id["b"].depends_on == ("a",)
