"""Tests for the typed plan.

Two properties carry the weight. First, ``ready()`` returns *every* runnable
node, because dispatching them together is the whole reason the plan exists —
the supervisor it replaces returned one next step, so four independent lookups
cost four sequential strong-model round trips. Second, every rejection message
is repairable by the model that wrote the plan, since that is exactly who
receives it.
"""

from __future__ import annotations

import json

import pytest

from bioagents.core.plan import (
    ALL_ROLES,
    DEFAULT_MAX_ATTEMPTS,
    TIER_OF_ROLE,
    Node,
    PlanError,
    TaskGraph,
    single_node_plan,
)

_DIAMOND = {
    "goal": "dock the actives",
    "nodes": [
        {"id": "structure", "role": "retrieval", "goal": "fetch 1HSG"},
        {"id": "actives", "role": "retrieval", "goal": "fetch ChEMBL actives"},
        {
            "id": "dock",
            "role": "docking",
            "goal": "dock them",
            "depends_on": ["structure", "actives"],
            "deliverables": ["*.pdbqt", "ranking.csv"],
            "acceptance": "a ranked table with one row per ligand",
        },
        {"id": "report", "role": "reporter", "goal": "write it up", "depends_on": ["dock"]},
    ],
}


def _graph() -> TaskGraph:
    return TaskGraph.from_dict(_DIAMOND)


# -- node validation ----------------------------------------------------


def test_an_unknown_role_is_rejected_with_the_valid_ones_listed() -> None:
    # The planner gets this message back, so it has to be repairable.
    with pytest.raises(PlanError) as exc_info:
        Node(id="a", role="researcher", goal="find out")
    msg = str(exc_info.value)
    assert "unknown role 'researcher'. Valid roles: " in msg
    assert ", ".join(sorted(ALL_ROLES)) in msg


def test_a_near_miss_role_gets_a_suggestion() -> None:
    with pytest.raises(PlanError, match="did you mean 'docking'"):
        Node(id="a", role="dockingg", goal="dock")


@pytest.mark.parametrize("bad", ["Fetch", "1fetch", "fetch-structure", "", "a" * 70])
def test_malformed_ids_are_rejected(bad: str) -> None:
    with pytest.raises(
        PlanError,
        match=r"not valid.*and underscores, starting with a letter, e\.g\. 'fetch_structure'\.",
    ):
        Node(id=bad, role="coder", goal="x")


def test_an_empty_goal_is_rejected() -> None:
    with pytest.raises(PlanError, match="empty goal"):
        Node(id="a", role="coder", goal="   ")


def test_a_node_cannot_depend_on_itself() -> None:
    with pytest.raises(PlanError, match="depends on itself"):
        Node(id="a", role="coder", goal="x", depends_on=("a",))


def test_a_duplicated_dependency_is_rejected() -> None:
    with pytest.raises(PlanError, match="twice"):
        Node(id="a", role="coder", goal="x", depends_on=("b", "b"))


def test_a_node_with_no_budget_is_rejected() -> None:
    # The scheduler refuses to dispatch what it cannot fund, so zero is a bug,
    # whereas any positive budget (even sub-second) is allowed.
    with pytest.raises(PlanError, match="non-positive budget"):
        Node(id="a", role="coder", goal="x", budget_sec=0.0)
    assert Node(id="a", role="coder", goal="x", budget_sec=0.5).budget_sec == 0.5


def test_a_node_must_allow_at_least_one_attempt() -> None:
    with pytest.raises(PlanError, match="at least one attempt"):
        Node(id="a", role="coder", goal="x", max_attempts=0)


def test_every_role_has_a_tier() -> None:
    assert set(TIER_OF_ROLE) == set(ALL_ROLES)


def test_cheap_roles_are_the_retrieval_ones() -> None:
    # Cost comes down because the high-volume narrow work runs cheap.
    assert TIER_OF_ROLE["literature"] == "retrieve"
    assert TIER_OF_ROLE["dl"] == "execute"


# -- graph validation ---------------------------------------------------


def test_an_empty_plan_is_rejected() -> None:
    with pytest.raises(PlanError, match=r"^a plan needs at least one node$"):
        TaskGraph(nodes=())


def test_duplicate_node_ids_are_rejected() -> None:
    with pytest.raises(PlanError, match="share the id"):
        TaskGraph(nodes=(Node(id="a", role="coder", goal="x"), Node(id="a", role="ml", goal="y")))


def test_a_dangling_dependency_names_the_node_and_the_target() -> None:
    with pytest.raises(PlanError, match="'dock' depends on 'structur'"):
        TaskGraph.from_dict(
            {
                "nodes": [
                    {"id": "structure", "role": "retrieval", "goal": "fetch"},
                    {
                        "id": "dock",
                        "role": "docking",
                        "goal": "dock",
                        "depends_on": ["structur"],
                    },
                ]
            }
        )


def test_a_typo_in_a_dependency_gets_a_suggestion() -> None:
    with pytest.raises(PlanError, match="did you mean 'structure'"):
        TaskGraph.from_dict(
            {
                "nodes": [
                    {"id": "structure", "role": "retrieval", "goal": "fetch"},
                    {
                        "id": "dock",
                        "role": "docking",
                        "goal": "dock",
                        "depends_on": ["structur"],
                    },
                ]
            }
        )


def test_a_cycle_is_reported_with_the_nodes_in_it() -> None:
    # "invalid graph" is not repairable; a named cycle is.
    with pytest.raises(PlanError, match=r"^the plan has a dependency cycle: a -> b -> a$"):
        TaskGraph.from_dict(
            {
                "nodes": [
                    {"id": "a", "role": "coder", "goal": "x", "depends_on": ["b"]},
                    {"id": "b", "role": "coder", "goal": "y", "depends_on": ["a"]},
                ]
            }
        )


def test_a_three_node_cycle_is_also_caught() -> None:
    with pytest.raises(PlanError, match="cycle"):
        TaskGraph.from_dict(
            {
                "nodes": [
                    {"id": "a", "role": "coder", "goal": "x", "depends_on": ["c"]},
                    {"id": "b", "role": "coder", "goal": "y", "depends_on": ["a"]},
                    {"id": "c", "role": "coder", "goal": "z", "depends_on": ["b"]},
                ]
            }
        )


def test_a_diamond_is_not_a_cycle() -> None:
    # Two nodes sharing a dependency is the shape parallelism comes from.
    assert len(_graph().nodes) == 4


# -- scheduling views ---------------------------------------------------


def test_every_independent_node_is_ready_at_once() -> None:
    # Act
    ready = _graph().ready(done=[])

    # Assert — not one node. This is the parallelism the old supervisor lost.
    assert {node.id for node in ready} == {"structure", "actives"}


def test_a_node_waits_for_all_of_its_dependencies() -> None:
    graph = _graph()
    assert {n.id for n in graph.ready(done=["structure"])} == {"actives"}
    assert {n.id for n in graph.ready(done=["structure", "actives"])} == {"dock"}


def test_a_finished_node_is_not_ready_again() -> None:
    assert _graph().ready(done=["structure", "actives", "dock", "report"]) == ()


def test_layers_run_in_dependency_order() -> None:
    # Act
    layers = [[node.id for node in layer] for layer in _graph().layers()]

    # Assert
    assert layers == [["structure", "actives"], ["dock"], ["report"]]


def test_width_reports_how_parallel_the_plan_actually_is() -> None:
    assert _graph().width == 2
    assert single_node_plan("x").width == 1


def test_the_critical_path_is_shorter_than_running_everything_in_series() -> None:
    # Arrange
    graph = _graph()

    # Assert — this gap is the time parallel dispatch buys.
    assert graph.critical_path_sec < graph.total_budget_sec


def test_a_chain_has_no_slack() -> None:
    chain = TaskGraph.from_dict(
        {
            "nodes": [
                {"id": "a", "role": "coder", "goal": "x"},
                {"id": "b", "role": "coder", "goal": "y", "depends_on": ["a"]},
            ]
        }
    )
    assert chain.critical_path_sec == chain.total_budget_sec


def test_descendants_say_what_a_failure_would_block() -> None:
    # Act
    assert _graph().descendants("structure") == frozenset({"dock", "report"})


def test_a_leaf_blocks_nothing() -> None:
    assert _graph().descendants("report") == frozenset()


def test_asking_about_an_unknown_node_is_refused() -> None:
    with pytest.raises(PlanError, match="no node 'nope'"):
        _graph().descendants("nope")


# -- planner output -----------------------------------------------------


def test_a_plan_round_trips_through_json() -> None:
    # Act
    graph = _graph()
    serialized = graph.to_dict()
    restored = TaskGraph.from_json(json.dumps(serialized))

    # Assert
    assert restored == graph
    assert set(serialized["nodes"][0]) == {
        "id",
        "role",
        "goal",
        "depends_on",
        "inputs",
        "deliverables",
        "acceptance",
        "budget_sec",
        "max_attempts",
    }
    assert restored.by_id["dock"].acceptance == "a ranked table with one row per ligand"


def test_a_fenced_code_block_is_tolerated() -> None:
    # Models wrap JSON in fences (lowercase or uppercase language tags) however
    # firmly they are told not to.
    for tag in ("json", "JSON"):
        text = f"```{tag}\n" + json.dumps(_DIAMOND) + "\n```"
        assert len(TaskGraph.from_json(text).nodes) == 4


def test_malformed_json_says_to_reply_with_json_only() -> None:
    with pytest.raises(PlanError, match=r"Reply with a JSON object only, no prose around it\.$"):
        TaskGraph.from_json("Here is my plan: it has four steps.")


def test_a_bare_list_is_rejected_with_the_expected_shape() -> None:
    with pytest.raises(
        PlanError, match=r"^the plan must be a JSON object, not a bare list or string$"
    ):
        TaskGraph.from_json("[]")


def test_a_plan_without_nodes_shows_an_example() -> None:
    with pytest.raises(PlanError) as exc_info:
        TaskGraph.from_dict({"goal": "x"})
    assert str(exc_info.value) == (
        "a plan must be an object with a non-empty 'nodes' list, e.g. "
        '{"goal": "...", "nodes": [{"id": "fetch", "role": "retrieval", '
        '"goal": "..."}]}'
    )


def test_a_node_missing_a_field_names_the_field() -> None:
    payload = {"id": "a", "role": "coder", "extra": "x" * 250}
    with pytest.raises(PlanError) as exc_info:
        TaskGraph.from_dict({"nodes": [payload]})
    msg = str(exc_info.value)
    assert "missing 'goal'" in msg
    assert json.dumps(payload)[:200] in msg
    assert json.dumps(payload)[:201] not in msg


def test_optional_fields_take_their_defaults() -> None:
    node = TaskGraph.from_dict(
        {"nodes": [{"id": "a", "role": "coder", "goal": "  trimmed goal  "}]}
    ).nodes[0]
    assert node.goal == "trimmed goal"
    assert node.depends_on == ()
    assert node.acceptance == ""
    assert node.max_attempts == DEFAULT_MAX_ATTEMPTS

    custom = Node.from_dict({"id": "b", "role": "coder", "goal": "g", "max_attempts": 5})
    assert custom.max_attempts == 5


def test_deliverables_survive_the_round_trip() -> None:
    # The verifier checks files, so losing these would let prose pass as work.
    assert _graph().by_id["dock"].deliverables == ("*.pdbqt", "ranking.csv")


# -- the trivial plan ---------------------------------------------------


def test_a_one_step_task_gets_a_one_node_plan() -> None:
    # A task that needs no decomposition should not pay for one: the old path
    # took four to nine LLM hops before any code ran.
    plan = single_node_plan("compute the RMSD")

    assert len(plan.nodes) == 1
    assert plan.ready(done=[])[0].id == "main"
    assert plan.nodes[0].budget_sec == 1800.0
    assert single_node_plan("compute the RMSD", budget_sec=42.0).nodes[0].budget_sec == 42.0


def test_the_trivial_plan_keeps_the_user_goal() -> None:
    assert single_node_plan("compute the RMSD").goal == "compute the RMSD"


def test_the_summary_reports_shape_not_contents() -> None:
    text = _graph().summary()
    assert "4 nodes" in text
    assert "width 2" in text
