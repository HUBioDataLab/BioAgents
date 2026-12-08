"""Tests for the two LLM calls that bracket a run.

The planner's job is not to produce a plan — any model does that. Its job is
to produce a plan the scheduler can actually run, or to get out of the way.
Half of these tests are about the second half of that sentence.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

import pytest

from bioagents.core.blackboard import Blackboard
from bioagents.core.llm import Message, Reply, Usage
from bioagents.core.plan import ALL_ROLES, Node, TaskGraph
from bioagents.core.planner import (
    MAX_PLAN_ATTEMPTS,
    PLANNER_SYSTEM,
    SYNTHESIZER_SYSTEM,
    describe_roles,
    plan_run,
    synthesize,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


class StubChat:
    """A Chat that replays canned texts and records what it was asked."""

    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)
        self.seen: list[list[Message]] = []
        self.models: list[str] = []

    def __call__(self, messages: Sequence[Message], *, model: str, timeout: float = 180.0) -> Reply:
        self.seen.append(list(messages))
        self.models.append(model)
        text = self.texts.pop(0) if self.texts else self.texts_exhausted()
        return Reply(text=text, model=model, prompt_tokens=10, completion_tokens=5)

    def texts_exhausted(self) -> str:
        raise AssertionError("the planner asked for more replies than the test supplied")


def _plan(**overrides: Any) -> str:
    node = {
        "id": "dock",
        "role": "coder",
        "goal": "Dock the ligands",
        "depends_on": [],
        "deliverables": ["*.csv"],
        "acceptance": "a csv of scores exists",
        "budget_sec": 600,
    }
    node.update(overrides)
    return json.dumps({"goal": "Dock things", "nodes": [node]})


# -- planning -----------------------------------------------------------


def test_a_valid_plan_is_parsed() -> None:
    # Arrange
    chat = StubChat(_plan())

    # Act
    graph = plan_run(chat, "dock some ligands")

    # Assert
    assert [n.id for n in graph.nodes] == ["dock"]
    assert graph.goal == "Dock things"
    assert chat.seen[0] == [
        Message("system", PLANNER_SYSTEM),
        Message("user", "dock some ligands"),
    ]


def test_the_task_becomes_the_goal_when_the_model_omits_one() -> None:
    # Arrange
    chat = StubChat(json.dumps({"nodes": json.loads(_plan())["nodes"]}))

    # Act
    graph = plan_run(chat, "dock some ligands")

    # Assert
    assert graph.goal == "dock some ligands"


def test_an_invalid_plan_is_retried_with_the_reason_attached() -> None:
    # Arrange: an unknown role is the common failure, and the error suggests one.
    chat = StubChat(_plan(role="chemistrer"), _plan())

    # Act
    graph = plan_run(chat, "dock some ligands")

    # Assert
    assert len(graph.nodes) == 1
    assert len(chat.seen) == 2
    followup = chat.seen[1][-1].content
    assert "rejected" in followup
    assert "chemistrer" in followup, "the model must be told what it got wrong"


def test_the_retry_carries_the_models_own_bad_plan_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Arrange
    chat = StubChat("not json at all", _plan())

    # Act
    with caplog.at_level(logging.INFO, logger="bioagents.core.planner"):
        plan_run(chat, "task")

    # Assert — assistant turn preserved verbatim, so the model can see its own output.
    roles = [m.role for m in chat.seen[1]]
    assert roles == ["system", "user", "assistant", "user"]
    assert chat.seen[1][2] == Message("assistant", "not json at all")
    assert any(
        msg.startswith("plan attempt 1 rejected:") and "not valid JSON" in msg
        for msg in caplog.messages
    )


def test_a_hopeless_planner_falls_back_to_one_node() -> None:
    # Arrange: never valid. A task that cannot be decomposed is still a task.
    chat = StubChat(*["{}"] * MAX_PLAN_ATTEMPTS)

    # Act
    graph = plan_run(chat, "count the atoms")

    # Assert
    assert len(graph.nodes) == 1
    assert graph.nodes[0].goal == "count the atoms"
    assert len(chat.seen) == MAX_PLAN_ATTEMPTS


def test_the_fallback_is_not_reached_while_attempts_remain() -> None:
    # Arrange: fails twice, succeeds on the last allowed attempt.
    chat = StubChat("{}", "{}", _plan())

    # Act
    graph = plan_run(chat, "task", max_attempts=3)

    # Assert
    assert graph.nodes[0].id == "dock"


def test_planning_is_charged_to_the_usage_counter() -> None:
    # Arrange
    usage = Usage()
    chat = StubChat("{}", _plan())

    # Act
    plan_run(chat, "task", usage=usage)

    # Assert — the repair attempt costs real money and must be counted.
    assert usage.calls == 2
    assert usage.prompt_tokens == 20


def test_planning_uses_the_plan_tier() -> None:
    # Act
    chat = StubChat(_plan())
    plan_run(chat, "task")

    # Assert
    assert chat.models == ["gpt-5.1"]


def test_a_json_fenced_plan_is_accepted() -> None:
    # Arrange: models fence their JSON however often you ask them not to.
    chat = StubChat(f"```json\n{_plan()}\n```")

    # Act
    graph = plan_run(chat, "task")

    # Assert
    assert graph.nodes[0].id == "dock"


# -- the planner prompt -------------------------------------------------


def test_the_prompt_lists_every_working_role() -> None:
    # A role the planner never hears about is a role no plan can use.
    from bioagents.core.plan import ROLES

    for role in ROLES["execute"] + ROLES["retrieve"] + ROLES["assure"]:
        assert role in PLANNER_SYSTEM


def test_the_prompt_does_not_offer_the_roles_the_run_fills_itself() -> None:
    # Offering `synthesizer` is an invitation to plan the reporting node the
    # prompt goes on to forbid.
    from bioagents.core.plan import ROLES

    for role in ROLES["plan"] + ROLES["report"]:
        assert role not in PLANNER_SYSTEM


def test_no_tier_name_is_offered_where_a_role_belongs() -> None:
    # The first live run emitted `"role": "execute"` — a tier, not a role —
    # and paid a repair call for it.
    from bioagents.core.plan import ROLES

    roles_section = PLANNER_SYSTEM[PLANNER_SYSTEM.index("Roles.") :]
    for tier in ROLES:
        assert tier not in roles_section.split("Every agent writes")[0]


def test_the_prompt_argues_against_pointless_decomposition() -> None:
    """A chain of nodes that feed each other is still one piece of work.

    v1's failure was 4-9 agent hops before any code ran. The cure for it
    used to be "fewer nodes is better", which overshot: every plan the
    benchmark produced came back a straight chain, width 1, with nothing
    running beside anything else. What is wanted is fewer *links*, not
    fewer nodes.
    """
    assert "one node pretending to be five" in PLANNER_SYSTEM
    assert "a model call per link" in PLANNER_SYSTEM


def test_the_prompt_does_not_ask_for_an_order() -> None:
    """Ordering is derived from the files, so asking for it invites fiction."""
    assert "depends_on" not in PLANNER_SYSTEM
    assert "`inputs`" in PLANNER_SYSTEM


def test_the_prompt_says_independent_work_runs_together() -> None:
    """The reason to emit more than one node, stated as a cost."""
    assert "at the same time" in PLANNER_SYSTEM
    assert "longer of the two" in PLANNER_SYSTEM


def test_the_prompt_states_the_agents_real_step_budget() -> None:
    """The planner must size a node to what an agent can actually finish.

    Told only "fewer nodes is better", it packed a p53 request into one node
    with four deliverables and ten analyses. The node ran out of cells and the
    run reported nothing. A number the planner cannot see is a constraint it
    cannot plan against, so it is interpolated rather than written out.
    """
    from bioagents.core.agent import DEFAULT_MAX_STEPS

    assert f"{DEFAULT_MAX_STEPS} code cells" in PLANNER_SYSTEM


def test_the_prompt_does_not_ask_for_a_reporting_node() -> None:
    # The run synthesizes its own answer; a reporting node is a wasted call.
    assert "Do not add a reporting node" in PLANNER_SYSTEM


def test_describe_roles_names_them_all() -> None:
    # Act
    described = describe_roles()

    # Assert
    assert set(described.split(", ")) == set(ALL_ROLES)


# -- synthesis ----------------------------------------------------------


def _board() -> Blackboard:
    board = Blackboard()
    board.record(Node(id="dock", role="coder", goal="dock"), "Best score -9.4 kcal/mol")
    return board


def test_the_answer_is_returned_stripped() -> None:
    # Arrange
    chat = StubChat("  The best pose scores -9.4 kcal/mol.\n")

    # Act
    answer = synthesize(chat, "how good is the binding?", _board())

    # Assert
    assert answer == "The best pose scores -9.4 kcal/mol."


def test_the_synthesizer_is_given_the_findings() -> None:
    # Arrange
    chat = StubChat("ok")
    board = _board()

    # Act
    synthesize(chat, "how good is the binding?", board)

    # Assert
    assert chat.seen[0] == [
        Message("system", SYNTHESIZER_SYSTEM),
        Message("user", f"Task: how good is the binding?\n\n{board.digest()}"),
    ]


def test_failures_are_named_so_a_partial_run_cannot_read_as_complete() -> None:
    # Arrange
    chat = StubChat("ok")
    board = _board()

    # Act
    synthesize(chat, "task", board, failures=("fetch_pdb", "train"))

    # Assert
    assert chat.seen[0] == [
        Message("system", SYNTHESIZER_SYSTEM),
        Message(
            "user",
            f"Task: task\n\n{board.digest()}\n\n"
            "These steps did not complete: fetch_pdb, train. Say so.",
        ),
    ]


def test_nothing_about_failures_is_said_when_nothing_failed() -> None:
    # Arrange
    chat = StubChat("ok")

    # Act
    synthesize(chat, "task", _board())

    # Assert
    assert "did not complete" not in chat.seen[0][-1].content


def test_synthesis_uses_the_cheaper_report_tier() -> None:
    # The write-up reads a digest and writes prose; it does not need the
    # strong model, and v1 made it one of the most expensive steps of a run.
    chat = StubChat("ok")

    # Act
    synthesize(chat, "task", _board())

    # Assert
    assert chat.models == ["gpt-5.1-mini"]


def test_synthesis_is_charged_to_the_usage_counter() -> None:
    # Arrange
    usage = Usage()
    chat = StubChat("ok")

    # Act
    synthesize(chat, "task", _board(), usage=usage)

    # Assert
    assert usage.calls == 1


def test_the_synthesizer_is_forbidden_from_inventing_numbers() -> None:
    assert "Never state a quantity that is not in the findings" in SYNTHESIZER_SYSTEM


def test_the_synthesizer_is_told_it_has_no_tools() -> None:
    # v1's summary step had an executor and re-ran analyses while writing them up.
    assert "cannot run anything" in SYNTHESIZER_SYSTEM


def test_an_empty_blackboard_still_produces_a_prompt() -> None:
    # Arrange: every node failed. The write-up must still happen, honestly.
    chat = StubChat("Nothing completed.")

    # Act
    answer = synthesize(chat, "task", Blackboard(), failures=("a",))

    # Assert
    assert answer == "Nothing completed."


def test_plan_run_rejects_a_graph_whose_nodes_are_not_a_list() -> None:
    # Arrange
    chat = StubChat(json.dumps({"nodes": "dock"}), _plan())

    # Act
    graph = plan_run(chat, "task")

    # Assert
    assert isinstance(graph, TaskGraph)
    assert len(chat.seen) == 2


def test_an_exhausted_stub_is_an_error_not_a_silent_pass() -> None:
    # Guards the tests above: a planner that stopped retrying early would
    # otherwise look like a pass.
    chat = StubChat()
    with pytest.raises(AssertionError):
        plan_run(chat, "task")


class TestAChainIsNotAPlan:
    """A plan with no parallelism is one node pretending to be several.

    Benchmark task 5 ran as a single 11-step node in 126s, and as a
    four-node chain -- retrieval, cheminformatics, cheminformatics, coder,
    width 1 -- in 805s. Nothing in the chain could run beside anything
    else, so every link bought a model call and a cold sandbox namespace
    and bought back nothing: sandbox time alone went 22s to 164s, because
    each node re-imported and re-derived what the last one had in memory.

    The planner prompt already says not to do this. Saying it again at the
    moment it happens works better than saying it louder in advance, and
    the repair loop for rejected plans is already there. One retry only:
    some work genuinely is serial, and tasks 1 and 3 are.
    """

    @staticmethod
    def _chain(count: int) -> str:
        nodes = [
            {
                "id": f"n{i}",
                "role": "coder",
                "goal": f"step {i}",
                "inputs": [] if i == 0 else [f"f{i - 1}.csv"],
                "deliverables": [f"f{i}.csv"],
            }
            for i in range(count)
        ]
        return json.dumps({"goal": "g", "nodes": nodes})

    @staticmethod
    def _parallel() -> str:
        return json.dumps(
            {
                "goal": "g",
                "nodes": [
                    {"id": "a", "role": "coder", "goal": "a", "deliverables": ["a.csv"]},
                    {"id": "b", "role": "coder", "goal": "b", "deliverables": ["b.csv"]},
                ],
            }
        )

    def test_a_serial_chain_is_sent_back_once(self, caplog: pytest.LogCaptureFixture) -> None:
        # Exact boundary: CHAIN_LENGTH (3) serial nodes trigger the single question.
        chain3 = self._chain(3)
        chat = StubChat(chain3, self._parallel())

        with caplog.at_level(logging.INFO, logger="bioagents.core.planner"):
            graph = plan_run(chat, "task")

        assert len(chat.seen) == 2
        assert graph.width == 2
        assert chat.seen[1][2] == Message("assistant", chain3)
        assert chat.seen[1][3].role == "user"
        assert "plan is 3 nodes wide 1; asking once for a reason" in caplog.messages

    def test_the_rejection_says_what_is_wrong_with_it(self) -> None:
        chat = StubChat(self._chain(4), self._parallel())

        plan_run(chat, "task")

        complaint = chat.seen[1][-1].content
        assert "same time" in complaint
        assert "fewer nodes" in complaint

    def test_serial_work_is_accepted_when_the_planner_stands_by_it(self) -> None:
        """Task 1 is four nodes wide one, and genuinely sequential."""
        chat = StubChat(self._chain(4), self._chain(4))

        graph = plan_run(chat, "task")

        assert len(graph.nodes) == 4
        assert len(chat.seen) == 2

    def test_a_single_node_is_never_questioned(self) -> None:
        chat = StubChat(self._chain(1))

        graph = plan_run(chat, "task")

        assert len(chat.seen) == 1
        assert len(graph.nodes) == 1

    def test_a_parallel_plan_is_taken_first_time(self) -> None:
        chat = StubChat(self._parallel())

        graph = plan_run(chat, "task")

        assert len(chat.seen) == 1
        assert graph.width == 2


class TestTheSizeOfANodeIsMeasuredNotGuessed:
    """ "Roughly one deliverable" licensed one node per output file.

    It was written against step exhaustion, which is real, and it reads as
    a formula: a pipeline whose natural output is six files gets six
    nodes. Task 6 did, and finished a random-forest classification in 565s
    and 185,807 output tokens. The same task, as one node, took 173s and
    18,823 -- its single 8,371-character cell fetched BBBP, featurised it,
    split it, trained, scored and plotted.

    So the planner needs the measurement, not the formula: twelve cells is
    a great deal of work, and files that fall out of one computation are
    one node's.
    """

    def test_the_prompt_says_what_one_node_can_actually_do(self) -> None:
        prompt = " ".join(PLANNER_SYSTEM.split())

        assert "one cell" in prompt
        assert "fetched" in prompt or "fetch" in prompt

    def test_it_no_longer_offers_one_deliverable_as_the_unit(self) -> None:
        assert "one deliverable and one line of work" not in PLANNER_SYSTEM

    def test_it_still_warns_about_running_out_of_cells(self) -> None:
        """The rule this replaces was fixing a real failure; keep that."""
        prompt = " ".join(PLANNER_SYSTEM.split())

        assert "runs out of cells" in prompt

    def test_files_from_one_computation_are_named_as_one_node(self) -> None:
        prompt = " ".join(PLANNER_SYSTEM.split())

        assert "same computation" in prompt


class TestAPlanMustFitTheRunItIsFor:
    """A plan whose critical path exceeds the budget cannot ever finish.

    v5's task 1 was planned as three nodes in three layers, critical path
    4,200s, inside a 3,600s run. The chain check asked about it, the
    planner stood by the plan, and the scheduler then did the only thing it
    could: funded what it could afford and logged
    ``cofold_complex: skipped (unfunded)``. The run spent 37 seconds
    producing a structure and a sequence, and never co-folded anything.

    This is not the chain question. A chain can be the right shape -- some
    work really is sequential -- but arithmetic is not a matter of opinion,
    so this one is a validation error and repeats until the plan fits or
    the attempts run out. Running out is fine: the fallback is a single
    node, which is what the same case did in 219s a run earlier.
    """

    @staticmethod
    def _plan(*budgets: float) -> str:
        nodes = []
        for i, b in enumerate(budgets):
            nodes.append(
                {
                    "id": f"n{i}",
                    "role": "coder",
                    "goal": f"step {i}",
                    "inputs": [] if i == 0 else [f"out{i - 1}.csv"],
                    "deliverables": [f"out{i}.csv"],
                    "acceptance": "done",
                    "budget_sec": b,
                }
            )
        return json.dumps({"goal": "g", "nodes": nodes})

    def test_a_plan_longer_than_the_run_is_sent_back(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Arrange: 2 serial nodes of 2000s = 4000s, in a 3600s run.
        too_long = self._plan(2000, 2000)
        fits = self._plan(600, 600)
        chat = StubChat(too_long, fits)

        # Act
        with caplog.at_level(logging.INFO, logger="bioagents.core.planner"):
            graph = plan_run(chat, "task", budget_sec=3600.0)

        # Assert
        assert graph.critical_path_sec <= 3600.0
        assert len(chat.seen) == 2
        assert chat.seen[1][2] == Message("assistant", too_long)
        assert chat.seen[1][3].role == "user"
        assert (
            "plan attempt 1 rejected: critical path 4000s exceeds the 3600s run" in caplog.messages
        )

    def test_a_plan_matching_the_budget_exactly_is_accepted(self) -> None:
        # Exact boundary: critical_path_sec == budget_sec still fits.
        exact = self._plan(1800, 1800)
        chat = StubChat(exact)

        graph = plan_run(chat, "task", budget_sec=3600.0)

        assert graph.critical_path_sec == 3600.0
        assert len(chat.seen) == 1

    def test_the_complaint_names_both_numbers(self) -> None:
        chat = StubChat(self._plan(2000, 2000), self._plan(600, 600))

        plan_run(chat, "task", budget_sec=3600.0)

        complaint = chat.seen[1][-1].content
        assert "4000" in complaint.replace(",", "")
        assert "3600" in complaint.replace(",", "")

    def test_a_plan_that_fits_is_accepted_untouched(self) -> None:
        chat = StubChat(self._plan(600, 600))

        graph = plan_run(chat, "task", budget_sec=3600.0)

        assert len(graph.nodes) == 2
        assert len(chat.seen) == 1

    def test_the_first_prompt_states_the_run_budget_and_non_default_step_cap(self) -> None:
        """Without the budget up front, every 300s interactive run paid a wasted repair call."""
        from bioagents.core.agent import DEFAULT_MAX_STEPS

        chat = StubChat(self._plan(60, 110))
        plan_run(chat, "analyse p53", budget_sec=300.0, max_steps=6)

        assert chat.seen[0][0] == Message("system", PLANNER_SYSTEM)
        user_prompt = chat.seen[0][1].content
        assert "analyse p53" in user_prompt
        assert "300s" in user_prompt
        assert "6 code cells" in user_prompt

        # Default step cap is already in PLANNER_SYSTEM, so it is not repeated.
        default_chat = StubChat(self._plan(600))
        plan_run(default_chat, "analyse p53", budget_sec=3600.0, max_steps=DEFAULT_MAX_STEPS)
        assert "3600s" in default_chat.seen[0][1].content
        assert "code cells" not in default_chat.seen[0][1].content

    def test_without_a_budget_nothing_is_checked(self) -> None:
        # The planner is used in places that do not fund a run.
        chat = StubChat(self._plan(2000, 2000))

        graph = plan_run(chat, "task")

        assert len(graph.nodes) == 2

    def test_an_unfixable_plan_falls_back_to_one_node(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Better a single node that runs than three that cannot.
        chat = StubChat(*[self._plan(2000, 2000)] * 6)

        with caplog.at_level(logging.WARNING, logger="bioagents.core.planner"):
            graph = plan_run(chat, "task", budget_sec=3600.0, max_attempts=3)

        assert len(graph.nodes) == 1
        assert (
            "planner failed 3 times (critical path 4000s exceeds the 3600s run); "
            "running a single node"
        ) in caplog.messages

    def test_parallel_work_is_judged_on_the_path_not_the_total(self) -> None:
        # Three independent 1400s nodes total 4200s but finish in 1400s.
        nodes = [
            {
                "id": f"n{i}",
                "role": "coder",
                "goal": f"step {i}",
                "inputs": [],
                "deliverables": [f"out{i}.csv"],
                "acceptance": "done",
                "budget_sec": 1400,
            }
            for i in range(3)
        ]
        chat = StubChat(json.dumps({"goal": "g", "nodes": nodes}))

        graph = plan_run(chat, "task", budget_sec=3600.0)

        assert len(graph.nodes) == 3
        assert len(chat.seen) == 1


class TestTheFallbackPlanRespectsTheRun:
    """The planner's last resort ignored the budget it was planning for.

    After three refused plans ``plan_run`` gives up and runs a single
    node, which is the right shape for a task that needs no
    decomposition. But ``single_node_plan`` carries its own 1800s default,
    so the escape hatch from "this plan does not fit the run" was a node
    six times longer than an interactive run is allowed to be -- the
    shape that already cost a browser request 27 minutes.
    """

    def test_a_fallback_node_fits_the_run_it_is_for(self) -> None:
        chat = StubChat(*(["not json at all"] * 4))

        graph = plan_run(chat, "do something", budget_sec=300.0)

        assert len(graph.nodes) == 1
        assert graph.nodes[0].budget_sec <= 300.0

    def test_without_a_budget_the_fallback_keeps_its_own_default(self) -> None:
        from bioagents.core.plan import single_node_plan

        chat = StubChat(*(["not json at all"] * 4))

        graph = plan_run(chat, "do something")

        assert graph.nodes[0].budget_sec == single_node_plan("x").nodes[0].budget_sec


class TestTheAnswerCanQuoteItsOwnNumbers:
    """A fact is clipped at 2,000 characters, and a table of results is not.

    So the node that computed 53 KB of physicochemical properties handed the
    synthesizer a stump, and the write-up said the values were "in files"
    rather than stating them — which, to someone who asked what the values
    are, is not an answer. The synthesizer is read-only and runs last, so it
    is the one place where the bytes may travel with the reference.
    """

    def test_a_small_result_file_is_quoted_to_the_synthesizer(self, tmp_path: Path) -> None:
        # Arrange
        (tmp_path / "props.json").write_text('{"molecular_weight": 43653.2, "pI": 6.33}')
        board = Blackboard()
        node = Node(id="biochem", role="coder", goal="properties")
        board.record(node, "Computed the properties; full table in props.json")
        board.record_artifact(node, tmp_path / "props.json", workspace=tmp_path)
        chat = StubChat("The molecular weight is 43,653.2 Da.")

        # Act
        synthesize(chat, "what is p53's molecular weight?", board, workspace=tmp_path)

        # Assert
        prompt = chat.seen[0][1].content
        assert "43653.2" in prompt
        assert "6.33" in prompt

    def test_a_structure_file_is_not_pasted_into_the_prompt(self, tmp_path: Path) -> None:
        # Arrange: a PDB holds no quotable number and would swamp the budget.
        (tmp_path / "fold.pdb").write_text("ATOM   1  N   MET A   1      12.345\n" * 500)
        board = Blackboard()
        node = Node(id="fetch", role="structure", goal="fetch")
        board.record(node, "Downloaded the model")
        board.record_artifact(node, tmp_path / "fold.pdb", workspace=tmp_path)
        chat = StubChat("Downloaded.")

        # Act
        synthesize(chat, "fetch it", board, workspace=tmp_path)

        # Assert
        assert "ATOM" not in chat.seen[0][1].content

    def test_without_a_workspace_nothing_is_read(self) -> None:
        # Arrange: the old signature must keep working, and keep its promise.
        chat = StubChat("fine")

        # Act
        synthesize(chat, "task", _board())

        # Assert
        assert "Contents of" not in chat.seen[0][1].content

    def test_a_file_outside_the_workspace_is_not_quoted(self, tmp_path: Path) -> None:
        # Arrange: record_artifact keeps an absolute path when the file was
        # not under the workspace, and that path must not be followed.
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        (outside / "other.json").write_text('{"secret": "not for the prompt"}')
        workspace = tmp_path / "ws"
        workspace.mkdir()
        board = Blackboard()
        node = Node(id="n", role="coder", goal="g")
        board.record_artifact(node, outside / "other.json", workspace=workspace)
        chat = StubChat("fine")

        # Act
        synthesize(chat, "task", board, workspace=workspace)

        # Assert
        assert "not for the prompt" not in chat.seen[0][1].content
