"""Tests for the code agent.

The model and the sandbox are both stubbed. What is under test is the loop's
economy: one cell can do work that cost the previous system one LLM turn per
datum, observations cannot grow the prompt without limit, and the system
prompt stays byte-identical so a provider can cache it.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pytest

from bioagents.core.agent import (
    MAX_OBSERVATION_CHARS,
    REPORTING_RESERVE_SEC,
    ROLE_NOTES,
    SYSTEM_PROMPT,
    CodeAgent,
    clip,
    code_executor,
    extract_code,
)
from bioagents.core.llm import Message, Reply, Usage
from bioagents.core.plan import ALL_ROLES, ROLES, Node

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@dataclass
class _Exec:
    """Stands in for ExecResult."""

    status: str = "ok"
    value: Any = None
    stdout: str = ""
    stderr: str = ""
    traceback: str = ""
    elapsed: float = 0.1
    heartbeats: int = 0

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def is_final_answer(self) -> bool:
        return self.status == "final_answer"


class _Sandbox:
    def __init__(self, results: list[_Exec]) -> None:
        self.results = results
        self.ran: list[str] = []
        self.sessions = 0
        self.open_sessions = 0
        self.max_open = 0

    def execute(self, code: str, **kwargs: Any) -> _Exec:
        self.ran.append(code)
        return self.results[min(len(self.ran) - 1, len(self.results) - 1)]

    @contextlib.contextmanager
    def session(self) -> Iterator[_Sandbox]:
        self.sessions += 1
        self.open_sessions += 1
        self.max_open = max(self.max_open, self.open_sessions)
        try:
            yield self
        finally:
            self.open_sessions -= 1


class _Chat:
    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.seen: list[list[Message]] = []
        self.models: list[str] = []

    def __call__(self, messages: Any, *, model: str, timeout: float = 180.0) -> Reply:
        self.seen.append(list(messages))
        self.models.append(model)
        text = self.replies[min(len(self.seen) - 1, len(self.replies) - 1)]
        return Reply(text=text, model=model, prompt_tokens=100, completion_tokens=20)


def _node(**kwargs: Any) -> Node:
    return Node(
        id=kwargs.pop("id", "dock"),
        role=kwargs.pop("role", "docking"),
        goal=kwargs.pop("goal", "dock the ligands"),
        **kwargs,
    )


# -- code extraction ----------------------------------------------------


def test_a_fenced_block_is_extracted() -> None:
    assert extract_code("here you go\n```python\nprint(1)\n```") == "print(1)"


def test_an_unlabelled_fence_works_too() -> None:
    assert extract_code("```\nx = 1\n```") == "x = 1"


def test_the_last_block_wins() -> None:
    # Models often restate a prior cell before giving the real one.
    assert extract_code("```python\nold\n```\nand now\n```python\nnew\n```") == "new"


def test_prose_alone_yields_no_code() -> None:
    assert extract_code("I would import rdkit and then compute the RMSD.") is None


# -- clipping -----------------------------------------------------------


def test_a_long_observation_is_clipped() -> None:
    assert len(clip("x" * 100_000)) < MAX_OBSERVATION_CHARS + 200


def test_clipping_keeps_the_head_and_the_tail() -> None:
    # A traceback's cause is at the top and its message at the bottom.
    text = "CAUSE" + ("-" * 50_000) + "FINAL LINE"
    clipped = clip(text)
    assert clipped.startswith("CAUSE")
    assert clipped.endswith("FINAL LINE")


def test_clipping_says_how_much_it_dropped() -> None:
    assert "characters omitted" in clip("y" * 50_000)


def test_short_text_is_untouched() -> None:
    assert clip("  hello  ") == "hello"


# -- the prompt ---------------------------------------------------------


def test_the_system_prompt_does_not_vary_with_the_task() -> None:
    # Interpolating the goal here defeats prefix caching on every call.
    agent = CodeAgent(_Chat([]), _Sandbox([]))
    first = agent.instructions(_node(goal="dock A"), "")[0].content
    second = agent.instructions(_node(goal="dock B"), "")[0].content
    assert first == second


def test_the_goal_is_in_the_user_message() -> None:
    agent = CodeAgent(_Chat([]), _Sandbox([]))
    assert "dock the ligands" in agent.instructions(_node(), "")[1].content


def test_a_role_note_reaches_the_agent_without_moving_the_prefix() -> None:
    # It used to be appended to the system prompt, which made the cached
    # prefix differ per role. See TestTheCachedPrefixIsTheSameForEveryRole.
    agent = CodeAgent(_Chat([]), _Sandbox([]))
    system, user = agent.instructions(_node(role="docking"), "")
    assert system.content == SYSTEM_PROMPT
    assert "co-crystallised ligand" in user.content


def test_a_role_without_a_note_gets_the_bare_prompt() -> None:
    agent = CodeAgent(_Chat([]), _Sandbox([]))
    assert agent.instructions(_node(role="coder"), "")[0].content == SYSTEM_PROMPT


def test_deliverables_are_stated_as_files_not_as_a_summary() -> None:
    agent = CodeAgent(_Chat([]), _Sandbox([]))
    user = agent.instructions(_node(deliverables=("*.pdbqt",)), "")[1].content
    assert "*.pdbqt" in user
    assert "not against your summary" in user


def test_upstream_context_is_included_when_there_is_some() -> None:
    agent = CodeAgent(_Chat([]), _Sandbox([]))
    user = agent.instructions(_node(), "Established: 1HSG is fetched")[1].content
    assert "1HSG is fetched" in user


# -- the loop -----------------------------------------------------------


def test_one_cell_that_calls_final_answer_ends_the_node() -> None:
    # Arrange: the economy of the whole design. 190 variants is this, once.
    chat = _Chat(["```python\nfinal_answer('done')\n```"])
    sandbox = _Sandbox([_Exec(status="final_answer", value="done")])

    # Act
    result = CodeAgent(chat, sandbox).run(_node())

    # Assert
    assert result.ok
    assert result.steps == 1
    assert len(chat.seen) == 1


def test_output_is_fed_back_so_the_next_cell_can_use_it() -> None:
    # Arrange
    chat = _Chat(["```python\nprint('45 actives')\n```", "```python\nfinal_answer(45)\n```"])
    sandbox = _Sandbox([_Exec(stdout="45 actives"), _Exec(status="final_answer", value=45)])

    # Act
    CodeAgent(chat, sandbox).run(_node())

    # Assert
    assert "45 actives" in chat.seen[1][-1].content


def test_a_traceback_reaches_the_model_verbatim_enough_to_fix() -> None:
    # The previous design surfaced "tool call failed", which is unfixable.
    chat = _Chat(["```python\nboom()\n```", "```python\nfinal_answer(1)\n```"])
    sandbox = _Sandbox(
        [
            _Exec(status="error", traceback="NameError: name 'boom' is not defined"),
            _Exec(status="final_answer", value=1),
        ]
    )

    CodeAgent(chat, sandbox).run(_node())

    assert "NameError" in chat.seen[1][-1].content


def test_a_reply_without_code_is_corrected_rather_than_failed() -> None:
    # Arrange
    chat = _Chat(["I will begin by considering the problem.", "```python\nfinal_answer('ok')\n```"])
    sandbox = _Sandbox([_Exec(status="final_answer", value="ok")])

    # Act
    result = CodeAgent(chat, sandbox).run(_node())

    # Assert
    assert result.ok
    assert "exactly one fenced" in chat.seen[1][-1].content


def test_a_node_that_never_finishes_is_stopped_at_the_step_cap() -> None:
    # A model stuck in a loop must cost bounded money: three steps, three cells.
    chat = _Chat(["```python\nx = 1\n```"])
    sandbox = _Sandbox([_Exec(stdout="")])

    result = CodeAgent(chat, sandbox, max_steps=3).run(_node())

    assert not result.ok
    assert result.steps == 3
    assert len(sandbox.ran) == 3


def test_the_model_is_told_how_many_turns_are_left() -> None:
    """Without this the cap is invisible and the agent walks into it.

    A p53 run from the UI and the benchmark's ESM case both ended with every
    file written and nothing reported, because the agent had no idea it was
    on its last turn.
    """
    chat = _Chat(["```python\nx = 1\n```"])
    CodeAgent(chat, _Sandbox([_Exec(stdout="done")]), max_steps=4).run(_node())

    observations = [m.content for messages in chat.seen for m in messages if m.role == "user"]
    assert any("[turn 1 of 4]" in text for text in observations)
    # And the warning arrives in time to act on: two turns, not one.
    assert any("2 turns left" in text for text in observations)
    assert any("1 turn left" in text for text in observations)


def test_running_out_of_turns_still_reports_what_was_done() -> None:
    """The work is on disk either way; the question is whether anyone hears.

    Reported as a failure — the node did not meet its contract — but with the
    model's own account of what it achieved instead of a bare "used all N
    steps", which is what the synthesizer then has to work from.
    """
    chat = _Chat(["```python\nx = 1\n```", "```python\nx = 1\n```", "Wrote /workspace/p53.fasta."])
    result = CodeAgent(chat, _Sandbox([_Exec(stdout="")]), max_steps=2).run(_node())

    assert not result.ok
    assert "p53.fasta" in result.summary


def test_the_salvage_turn_runs_no_code() -> None:
    # It exists to report, not to sneak in a thirteenth cell.
    chat = _Chat(["```python\nx = 1\n```", "```python\nprint('more work')\n```"])
    sandbox = _Sandbox([_Exec(stdout="")])
    CodeAgent(chat, sandbox, max_steps=1).run(_node())
    assert len(sandbox.ran) == 1


def test_a_node_out_of_time_does_not_get_a_salvage_turn() -> None:
    # Out of time means out of time: no budget is left to spend on prose.
    chat = _Chat(["```python\nx = 1\n```"])
    CodeAgent(chat, _Sandbox([_Exec()]), max_steps=1).run(_node(), budget=0.0)
    assert chat.seen == []


def test_a_node_out_of_time_stops_without_another_model_call() -> None:
    chat = _Chat(["```python\nx = 1\n```"])
    result = CodeAgent(chat, _Sandbox([_Exec()])).run(_node(), budget=0.0)
    assert not result.ok
    assert "ran out of time" in result.summary
    assert chat.seen == []


def test_the_transcript_records_what_was_run() -> None:
    chat = _Chat(["```python\nimport biokit\n```", "```python\nfinal_answer(1)\n```"])
    sandbox = _Sandbox([_Exec(), _Exec(status="final_answer", value=1)])
    result = CodeAgent(chat, sandbox).run(_node())
    assert result.transcript[0] == "import biokit"


# -- routing and cost ---------------------------------------------------


def test_a_cheap_role_does_not_use_the_strong_model() -> None:
    # This is where multi-agent actually beats one loop.
    from bioagents.core.llm import tier_models

    chat = _Chat(["```python\nfinal_answer(1)\n```"])
    sandbox = _Sandbox([_Exec(status="final_answer", value=1)])
    CodeAgent(chat, sandbox).run(_node(role="literature"))

    assert chat.models == [tier_models()["retrieve"]]


def test_an_execute_role_uses_the_strong_model() -> None:
    from bioagents.core.llm import tier_models

    chat = _Chat(["```python\nfinal_answer(1)\n```"])
    CodeAgent(chat, _Sandbox([_Exec(status="final_answer", value=1)])).run(_node(role="dl"))
    assert chat.models == [tier_models()["execute"]]


def test_tokens_are_counted_across_steps() -> None:
    # Arrange
    usage = Usage()
    chat = _Chat(["```python\nx=1\n```", "```python\nfinal_answer(1)\n```"])
    sandbox = _Sandbox([_Exec(), _Exec(status="final_answer", value=1)])

    # Act
    CodeAgent(chat, sandbox, usage=usage).run(_node())

    # Assert
    assert usage.calls == 2
    assert usage.total_tokens == 240


def test_a_cell_that_fails_does_not_kill_the_node() -> None:
    """A killed cell is news for the agent, not the end of the node.

    The sandbox raises when a cell outlives its budget. That exception used
    to travel all the way to the scheduler, which failed the node -- so the
    BLAST case and the co-folding case each spent an hour, kept partial
    output on disk, and reported nothing whatsoever. The agent can only
    report what it is told about.
    """

    class _FailsOnce:
        def __init__(self) -> None:
            self.calls = 0

        def execute(self, code: str, **kwargs: Any) -> _Exec:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("Cell exceeded its 3216.24s budget")
            return _Exec(status="final_answer", value="partial results")

        @contextlib.contextmanager
        def session(self) -> Iterator[Any]:
            yield self

    chat = _Chat(["```python\nblast()\n```", "```python\nfinal_answer('partial results')\n```"])

    result = CodeAgent(chat, _FailsOnce()).run(_node())

    assert result.ok
    assert "partial" in result.summary
    # The agent was told why, or it cannot report usefully.
    assert "budget" in chat.seen[-1][-1].content


def test_a_cell_is_never_handed_the_whole_node_budget() -> None:
    """Something must be left over to report with.

    A cell allowed to run until the deadline leaves no time for a summary,
    so the node dies silently however much it achieved.
    """

    class _Recording:
        def __init__(self) -> None:
            self.budgets: list[float] = []

        def execute(self, code: str, **kwargs: Any) -> _Exec:
            self.budgets.append(kwargs["budget"])
            return _Exec(status="final_answer", value=1)

        @contextlib.contextmanager
        def session(self) -> Iterator[Any]:
            yield self

    sandbox = _Recording()
    CodeAgent(_Chat(["```python\nfinal_answer(1)\n```"]), sandbox).run(_node(), budget=600.0)

    assert sandbox.budgets[0] <= 600.0 - REPORTING_RESERVE_SEC


def test_a_cell_killed_by_its_budget_still_counts_as_sandbox_time() -> None:
    """The breakdown must not go quiet exactly when a run goes wrong.

    The sandbox raises when a cell outlives its budget, which skipped the
    line that records how long the cell ran. A benchmark case that spent
    56 minutes in one co-folding cell therefore reported "3s sandbox" and
    filed the rest under unaccounted time -- the one number that would
    have said where the hour went.
    """

    class _Slow:
        """A cell that runs a while and is then killed."""

        def execute(self, code: str, **kwargs: Any) -> _Exec:
            time.sleep(0.05)
            raise RuntimeError("budget exceeded")

        @contextlib.contextmanager
        def session(self) -> Iterator[Any]:
            yield self

    usage = Usage()
    with contextlib.suppress(RuntimeError):
        CodeAgent(_Chat(["```python\nslow()\n```"]), _Slow(), usage=usage).run(_node())

    assert usage.sandbox_sec >= 0.05


def test_usage_summarises_itself() -> None:
    usage = Usage()
    usage.add(
        Reply(text="", model="m", prompt_tokens=1000, completion_tokens=100, cached_tokens=800)
    )
    assert "1,100 tokens" in usage.summary()
    assert "80% " in usage.summary() or "80%)" in usage.summary()


def test_an_unknown_tier_is_refused_rather_than_defaulting() -> None:
    # A silent fall back to the strong model costs 20x without saying so.
    from bioagents.core.llm import model_for

    with pytest.raises(KeyError):
        model_for("nonexistent")


# -- events -------------------------------------------------------------


def test_the_ui_sees_the_code_and_its_output() -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    chat = _Chat(["```python\nprint(1)\n```", "```python\nfinal_answer(1)\n```"])
    sandbox = _Sandbox([_Exec(stdout="1"), _Exec(status="final_answer", value=1)])

    CodeAgent(chat, sandbox, on_event=lambda k, p: events.append((k, p))).run(_node())

    kinds = [kind for kind, _ in events]
    assert "code" in kinds
    assert "output" in kinds


def test_a_broken_listener_does_not_stop_the_agent() -> None:
    def listener(kind: str, payload: dict[str, Any]) -> None:
        raise ValueError("gone")

    chat = _Chat(["```python\nfinal_answer(1)\n```"])
    sandbox = _Sandbox([_Exec(status="final_answer", value=1)])
    assert CodeAgent(chat, sandbox, on_event=listener).run(_node()).ok


# -- the scheduler adapter ----------------------------------------------


def test_the_executor_adapter_reports_a_node_result() -> None:
    chat = _Chat(["```python\nfinal_answer('ranked 12 ligands')\n```"])
    sandbox = _Sandbox([_Exec(status="final_answer", value="ranked 12 ligands")])

    result = code_executor(chat, sandbox)(_node(), "", budget=600.0)

    assert result.ok
    assert "ranked 12 ligands" in result.summary


def test_every_role_shares_one_sandbox() -> None:
    # No role can be in a state where execution is unavailable to it, which is
    # how the previous system's research nodes pre-failed.
    sandbox = _Sandbox([_Exec(status="final_answer", value=1)])
    execute = code_executor(_Chat(["```python\nfinal_answer(1)\n```"]), sandbox)

    execute(_node(id="a", role="literature"), "", budget=600.0)
    execute(_node(id="b", role="docking"), "", budget=600.0)

    assert len(sandbox.ran) == 2


def test_each_node_gets_a_session_of_its_own() -> None:
    # One container, but a namespace per node. Six nodes used to share one
    # REPL connection: their frames interleaved on that socket and a node was
    # handed its neighbour's stdout and return value, marked ok.
    # Arrange
    sandbox = _Sandbox([_Exec(status="final_answer", value=1)])
    execute = code_executor(_Chat(["```python\nfinal_answer(1)\n```"]), sandbox)

    # Act
    execute(_node(id="a", role="literature"), "", budget=600.0)
    execute(_node(id="b", role="docking"), "", budget=600.0)

    # Assert
    assert sandbox.sessions == 2


def test_a_nodes_session_is_closed_when_it_finishes() -> None:
    # A session per node is only affordable if each is handed back; leaking
    # one connection per node would exhaust the container's listener.
    # Arrange
    sandbox = _Sandbox([_Exec(status="final_answer", value=1)])
    execute = code_executor(_Chat(["```python\nfinal_answer(1)\n```"]), sandbox)

    # Act
    execute(_node(id="a", role="coder"), "", budget=600.0)
    execute(_node(id="b", role="coder"), "", budget=600.0)

    # Assert — never two open at once here, and none left open at the end.
    assert sandbox.max_open == 1
    assert sandbox.open_sessions == 0


def test_a_session_is_closed_even_when_the_node_raises() -> None:
    # Arrange — a chat that blows up mid-node.
    class _Boom:
        def __call__(self, *a: Any, **k: Any) -> Any:
            raise RuntimeError("provider is down")

    sandbox = _Sandbox([_Exec(status="ok")])
    execute = code_executor(_Boom(), sandbox)

    # Act / Assert
    with pytest.raises(RuntimeError):
        execute(_node(id="a", role="coder"), "", budget=600.0)
    assert sandbox.open_sessions == 0


# -- the role roster ----------------------------------------------------


def test_every_specialist_role_carries_a_domain_note() -> None:
    # The roster is the multi-agent claim. A role with nothing specific to say
    # is a role that is only a label on the same generic agent, so every
    # specialist — everything but the deliberately general `coder` — must
    # bring knowledge the generic agent does not have.
    specialists = set(ROLES["execute"] + ROLES["retrieve"] + ROLES["assure"]) - {"coder"}
    missing = sorted(specialists - set(ROLE_NOTES))
    assert not missing, f"roles with no domain note: {missing}"


def test_no_note_is_attached_to_a_role_that_does_not_exist() -> None:
    # A typo here silently disables a specialisation.
    assert set(ROLE_NOTES) <= set(ALL_ROLES)


class _Writes:
    """A cell runner that leaves *files* behind, as a real one does."""

    def __init__(self, workspace: Path, files: tuple[str, ...] = ()) -> None:
        self.workspace = workspace
        self.files = files
        self.ran: list[str] = []

    def execute(self, code: str, **kwargs: Any) -> _Exec:
        self.ran.append(code)
        for name in self.files:
            (self.workspace / name).write_text("a,b\n1,2\n")
        return _Exec()


class TestTheNudgeWhenTheWorkIsOnDisk:
    """A node whose files all exist has nothing left to explore.

    The benchmark's literature node spent eleven turns and 382 seconds
    probing cBioPortal, COSMIC and ClinVar after it already had what it was
    asked for, and turns are wall-clock: output tokens are generated one at
    a time. Nothing told it the work was done, because nothing was looking.
    """

    @staticmethod
    def _said(chat: _Chat) -> int:
        """How many times the nudge appears across every prompt sent.

        Each prompt repeats the whole history, so one occurrence in the last
        prompt means it was appended exactly once.
        """
        return sum("every file you were asked for" in m.content for m in (chat.seen[-1] or []))

    def test_the_agent_is_told_once_its_files_are_all_there(self, tmp_path: Path) -> None:
        chat = _Chat(["```python\npass\n```"])
        runner = _Writes(tmp_path, ("report.csv",))
        agent = CodeAgent(chat, runner, usage=Usage(), max_steps=3, workspace=tmp_path)

        agent.run(_node(deliverables=("report.csv",)), budget=600.0)

        assert self._said(chat) == 1

    def test_a_missing_file_is_not_called_done(self, tmp_path: Path) -> None:
        chat = _Chat(["```python\npass\n```"])
        agent = CodeAgent(chat, _Writes(tmp_path), usage=Usage(), max_steps=3, workspace=tmp_path)

        agent.run(_node(deliverables=("report.csv",)), budget=600.0)

        assert self._said(chat) == 0

    def test_a_node_with_no_deliverables_is_never_nudged(self, tmp_path: Path) -> None:
        """It cannot be judged done by its files, so saying so would be a lie."""
        chat = _Chat(["```python\npass\n```"])
        runner = _Writes(tmp_path, ("report.csv",))
        agent = CodeAgent(chat, runner, usage=Usage(), max_steps=3, workspace=tmp_path)

        agent.run(_node(), budget=600.0)

        assert self._said(chat) == 0

    def test_a_file_an_earlier_node_left_does_not_count(self, tmp_path: Path) -> None:
        """Otherwise a node is told it is finished before it has begun."""
        old = tmp_path / "report.csv"
        old.write_text("a,b\n1,2\n")
        import os

        os.utime(old, (0, 0))
        chat = _Chat(["```python\npass\n```"])
        agent = CodeAgent(chat, _Writes(tmp_path), usage=Usage(), max_steps=3, workspace=tmp_path)

        agent.run(_node(deliverables=("report.csv",)), budget=600.0)

        assert self._said(chat) == 0

    def test_without_a_workspace_the_loop_behaves_as_before(self, tmp_path: Path) -> None:
        """The agent is usable without one; it just cannot check."""
        chat = _Chat(["```python\npass\n```"])
        agent = CodeAgent(chat, _Sandbox([_Exec()]), usage=Usage(), max_steps=2)

        result = agent.run(_node(deliverables=("report.csv",)), budget=600.0)

        assert result.steps > 0


class TestIdentityIsLookedUpNotRecognised:
    """A confident wrong identification is worse than a slow run.

    Task 1's agent read 4GV1 chain A, recognised a glycine-rich loop and
    reported "a CDK-family kinase, consistent with 4gv1 = CDK6". It is AKT1
    -- 100% identity to P31749 over the fragment it looked at, 28% to CDK6.
    Nothing downstream questioned it: the claim named the Boltz run
    (`cdk6_0xz`), was repeated by the next node, and reached the write-up.
    Task 2's agent, on the same entry, called UniProt and got it right.
    """

    def test_the_rules_forbid_naming_what_was_not_looked_up(self) -> None:
        from bioagents.core.agent import SYSTEM_PROMPT

        # Wrapped across lines in the prompt, so compare on words.
        rules = " ".join(SYSTEM_PROMPT[SYSTEM_PROMPT.index("Rules:") :].split()).lower()

        assert "you have not looked up" in rules
        assert "guess" in rules

    def test_the_rule_names_the_call_that_answers_it(self) -> None:
        from bioagents.core.agent import SYSTEM_PROMPT

        assert "polymer_entities" in SYSTEM_PROMPT


class TestTheReportingReserveIsNotSpentOnCells:
    """A cell issued inside the reserve can only be killed.

    `_cell_budget` floored its answer at MIN_CELL_SEC, which overrode the
    subtraction meant to protect the reserve: with 100s to the deadline a
    cell was handed max(15, 10) = 15s, ran into the reserve and died with
    heartbeat 0 -- it never started. Every remaining turn then did the same.
    Task 3's blast_viral node spent its last turns exactly this way, after
    one real cell had already timed out on the NCBI queue.

    Below one cell plus the reserve there is no time to work, only time to
    report, and the node should say so while it still can.
    """

    @staticmethod
    def _agent() -> object:
        from bioagents.core.agent import CodeAgent

        return CodeAgent.__new__(CodeAgent)

    def test_a_cell_never_eats_into_the_reserve(self) -> None:
        from bioagents.core.agent import REPORTING_RESERVE_SEC, CodeAgent

        agent = self._agent()
        for remaining in (105.0, 150.0, 300.0, 600.0, 3600.0):
            budget = CodeAgent._cell_budget(agent, remaining)  # type: ignore[arg-type]
            assert remaining - budget >= REPORTING_RESERVE_SEC, remaining

    def test_there_is_a_floor_below_which_no_cell_is_worth_issuing(self) -> None:
        from bioagents.core.agent import MIN_CELL_SEC, REPORTING_RESERVE_SEC, WORKING_FLOOR_SEC

        assert WORKING_FLOOR_SEC == MIN_CELL_SEC + REPORTING_RESERVE_SEC

    def test_a_node_inside_the_floor_stops_rather_than_sending_a_doomed_cell(self) -> None:
        # Arrange
        from bioagents.core.agent import WORKING_FLOOR_SEC

        sandbox = _Sandbox([_Exec()])
        agent = CodeAgent(_Chat(["```python\nprint(1)\n```"]), sandbox)

        # Act: a node whose whole budget is already inside the floor.
        result = agent.run(_node(), budget=WORKING_FLOOR_SEC - 1.0)

        # Assert: no cell was issued, and the node said why.
        assert sandbox.ran == []
        assert not result.ok
        assert "time" in result.summary.lower()


class TestTheGenomicsNoteNamesWhereSubjectsComeFrom:
    """ "Subjects you can fetch" is only advice if nothing says how to fetch.

    The note already told the genomics role to prefer local alignment over
    the NCBI queue, and task 3 queued anyway for 2,746 of its 3,407
    seconds. It had no route to a subject set: `UniProt.search` reads one
    page by design. `UniProt.sequences("taxonomy_id:10242")` returns all
    1,208 reviewed orthopoxvirus proteins in half a second, and the whole
    search then finishes in 1.6s.
    """

    def test_it_names_the_call_that_returns_a_subject_set(self) -> None:
        note = ROLE_NOTES["genomics"]

        assert "sequences(" in note
        assert "taxonomy_id" in note

    def test_it_still_prefers_alignment_to_the_queue(self) -> None:
        note = ROLE_NOTES["genomics"]

        assert note.index("homology") < note.index("BLAST")


class TestTheCachedPrefixIsTheSameForEveryRole:
    """`instructions` promised a byte-identical system message and then
    appended the role note to it.

    So the prefix varied per role, and the ~22 KB of rules and biokit
    signatures in front of it could only be served from cache within one
    role. Task 4 ran six nodes of six different roles and cached 33% of
    its input, against 75% for runs that repeated a role. The reference
    made this worse the moment it grew: the longer the prefix, the more a
    per-role miss costs.

    The note is an instruction to this agent about this node, which is what
    the user message is.
    """

    def test_two_roles_get_the_same_system_message(self) -> None:
        agent = CodeAgent(_Chat([""]), _Sandbox([_Exec()]))

        left = agent.instructions(_node(role="docking"), "")[0].content
        right = agent.instructions(_node(role="literature"), "")[0].content

        assert left == right

    def test_the_system_message_is_exactly_the_shared_prompt(self) -> None:
        agent = CodeAgent(_Chat([""]), _Sandbox([_Exec()]))

        assert agent.instructions(_node(role="genomics"), "")[0].content == SYSTEM_PROMPT

    def test_the_role_note_still_reaches_the_agent(self) -> None:
        agent = CodeAgent(_Chat([""]), _Sandbox([_Exec()]))

        user = agent.instructions(_node(role="genomics"), "")[1].content

        assert ROLE_NOTES["genomics"] in user

    def test_a_role_without_a_note_says_nothing_extra(self) -> None:
        agent = CodeAgent(_Chat([""]), _Sandbox([_Exec()]))
        role = next(r for r in ALL_ROLES if r not in ROLE_NOTES)

        user = agent.instructions(_node(role=role), "")[1].content

        assert "For this role specifically" not in user

    def test_every_role_note_is_reachable_this_way(self) -> None:
        agent = CodeAgent(_Chat([""]), _Sandbox([_Exec()]))

        for role, note in ROLE_NOTES.items():
            messages = agent.instructions(_node(role=role), "")
            assert messages[0].content == SYSTEM_PROMPT, role
            assert note in messages[1].content, role


class TestAResentCellIsNamedAsOne:
    """The prompt forbids rewriting a whole cell to change one line, twice.

    Task 2's structure node did it seven times running: cells of 21767,
    21659, 21741, 15543, 16333, 22388, 22480 and 17534 characters, with
    consecutive similarities measured from the run record as 0.99, 0.71,
    0.55, 0.59, 0.51, 0.24 and 0.63. 189,881 characters of code in one
    node, most of it the same code. It ran out of steps and was re-queued.

    Those middling ratios are why the rule counts characters rather than
    proportion: half of a 22 KB cell is 11 KB of working code the
    namespace already held, while a whole 1.5 KB cell is worth nothing to
    mention. An earlier version of this docstring quoted the similarities
    from memory as 1.00, 0.98, 0.95, 0.96; the record says otherwise, and
    the record is what the threshold was fitted to.

    Advice the agent has already ignored does not work by being repeated,
    so this is said at the moment it happens, with the thing that makes it
    actionable: the namespace kept everything the last cell bound before
    it failed, so the next cell can start from those names instead of
    rebuilding them.
    """

    @staticmethod
    def _agent(replies: list[str]) -> tuple[CodeAgent, _Sandbox]:
        sandbox = _Sandbox([_Exec(stdout="out")])
        return CodeAgent(_Chat(replies), sandbox), sandbox

    @staticmethod
    def _cell(body: str) -> str:
        return f"```python\n{body}\n```"

    def test_a_near_copy_is_pointed_out(self) -> None:
        # Large enough that resending it actually costs something: the
        # rule is about duplicated volume, not proportion.
        big = "\n".join(
            f"value_{i} = {i} * 2  # keeps this cell honestly large" for i in range(200)
        )
        agent, _ = self._agent([self._cell(big), self._cell(big + "\nextra = 1")])

        agent.run(_node(), budget=600.0)

        third = agent.chat.seen[2][-1].content  # type: ignore[attr-defined]
        assert "copy" in third.lower()
        assert "namespace" in third.lower()

    def test_a_genuinely_new_cell_is_not(self) -> None:
        agent, _ = self._agent(
            [
                self._cell("import pandas\nframe = pandas.DataFrame()"),
                self._cell("from rdkit import Chem\nmol = Chem.MolFromSmiles('CCO')"),
            ]
        )

        agent.run(_node(), budget=600.0)

        third = agent.chat.seen[2][-1].content  # type: ignore[attr-defined]
        assert "copy" not in third.lower()

    def test_the_first_cell_is_never_a_copy(self) -> None:
        agent, _ = self._agent([self._cell("x = 1")])

        agent.run(_node(), budget=600.0)

        second = agent.chat.seen[1][-1].content  # type: ignore[attr-defined]
        assert "copy" not in second.lower()

    def test_a_small_cell_is_left_alone(self) -> None:
        """Resending three lines costs nothing; the warning would be noise."""
        agent, _ = self._agent([self._cell("x = 1"), self._cell("x = 2")])

        agent.run(_node(), budget=600.0)

        third = agent.chat.seen[2][-1].content  # type: ignore[attr-defined]
        assert "copy" not in third.lower()

    def test_it_says_how_much_was_repeated(self) -> None:
        big = "\n".join(
            f"value_{i} = {i} * 2  # keeps this cell honestly large" for i in range(200)
        )
        agent, _ = self._agent([self._cell(big), self._cell(big + "\nextra = 1")])

        agent.run(_node(), budget=600.0)

        third = agent.chat.seen[2][-1].content  # type: ignore[attr-defined]
        # Both units: the proportion says it is a copy, the character count
        # says what that cost.
        assert "%" in third
        assert "characters" in third

    def test_volume_decides_not_proportion(self) -> None:
        """A half-rewritten 22 KB cell counts; a whole small one does not."""
        # Arrange: barely half the lines survive, but half of a large cell
        # is still thousands of characters of working code.
        first = "\n".join(f"alpha_{i} = compute_something({i})" for i in range(400))
        second = "\n".join(
            (f"alpha_{i} = compute_something({i})" if i % 2 else f"beta_{i} = other({i})")
            for i in range(400)
        )
        agent, _ = self._agent([self._cell(first), self._cell(second)])

        agent.run(_node(), budget=600.0)

        third = agent.chat.seen[2][-1].content  # type: ignore[attr-defined]
        assert "characters" in third

    def test_a_small_cell_resent_whole_is_still_left_alone(self) -> None:
        """Identical is not enough; it has to be worth saying."""
        small = "\n".join(f"v{i} = {i}" for i in range(40))
        agent, _ = self._agent([self._cell(small), self._cell(small + "\nx = 1")])

        agent.run(_node(), budget=600.0)

        third = agent.chat.seen[2][-1].content  # type: ignore[attr-defined]
        assert "characters of your last" not in third

    def test_a_resend_is_logged_as_well_as_told(self, caplog: pytest.LogCaptureFixture) -> None:
        """A fix nobody can see firing is a fix nobody can check.

        The warning went only into the message to the model, so the one
        question worth asking afterwards -- did this work? -- could be
        answered only by replaying the run record. The run log is where
        that belongs.
        """
        big = "\n".join(
            f"value_{i} = {i} * 2  # keeps this cell honestly large" for i in range(200)
        )
        agent, _ = self._agent([self._cell(big), self._cell(big + "\nextra = 1")])

        with caplog.at_level("INFO"):
            agent.run(_node(), budget=600.0)

        assert "repeated" in caplog.text.lower()
        assert "characters" in caplog.text.lower()


class TestADeadInterpreterIsNotACodeMistake:
    """The cell-failure message only ever fires for infrastructure faults.

    Code that raises comes back as an ``ExecResult`` with ``Status.ERROR``;
    nothing is thrown. So everything reaching the except branch is the
    sandbox itself failing -- yet the message read as advice about code:
    "take a cheaper route or report what you have", and it mentioned the
    files, which survive, while saying nothing about the namespace, which
    does not.

    Benchmark task 2 is what that costs. The REPL process died mid-node;
    the agent probed it twice with a bare ``print('alive')``, then rewrote
    its entire 20KB script four times -- 82,000 characters, six cells --
    against an interpreter that could not run any of it. Then the node ran
    out of steps and was salvaged. The retry, with a session of its own,
    succeeded immediately.

    A dead interpreter is not something the agent can write its way out of.
    The only move that helps is the one the scheduler already has: stop, and
    let the next attempt open a live session.
    """

    @staticmethod
    def _dead() -> Exception:
        error = RuntimeError("Sandbox REPL closed the connection")
        error.interpreter_lost = True  # type: ignore[attr-defined]
        return error

    def _agent_meeting(self, error: Exception) -> tuple[Any, Any]:
        class _Raises:
            def __init__(self) -> None:
                self.calls = 0

            def execute(self, code: str, **kwargs: Any) -> _Exec:
                self.calls += 1
                if self.calls == 1:
                    raise error
                return _Exec(status="final_answer", value="done")

            @contextlib.contextmanager
            def session(self) -> Iterator[Any]:
                yield self

        sandbox = _Raises()
        chat = _Chat(["```python\nwork()\n```", "```python\nfinal_answer('done')\n```"])
        return CodeAgent(chat, sandbox).run(_node()), sandbox

    def test_the_node_stops_instead_of_writing_another_cell(self) -> None:
        result, sandbox = self._agent_meeting(self._dead())

        assert not result.ok
        assert sandbox.calls == 1, "it kept sending cells into a dead interpreter"

    def test_the_reason_names_the_interpreter(self) -> None:
        # The scheduler replays this into the next attempt's history, which
        # is the only way that attempt learns it was not its own doing.
        result, _ = self._agent_meeting(self._dead())

        assert "interpreter" in result.summary

    def test_a_cell_over_its_budget_is_still_the_agent_s_to_handle(self) -> None:
        # The interpreter is alive; "take a cheaper route" is right here.
        over = RuntimeError("Cell exceeded its 1800s budget while still alive")
        over.interpreter_lost = False  # type: ignore[attr-defined]

        result, sandbox = self._agent_meeting(over)

        assert result.ok
        assert sandbox.calls == 2

    def test_an_unlabelled_failure_keeps_the_old_behaviour(self) -> None:
        # A sandbox may raise anything, and most things are not proof of death.
        result, sandbox = self._agent_meeting(RuntimeError("something went wrong"))

        assert result.ok
        assert sandbox.calls == 2


class TestWhatKilledTheInterpreterIsWorthKeeping:
    """The server's side of a session death is thrown away.

    Twice now a node has lost its REPL session mid-run, and both times the
    cause was unknowable afterwards: the host log holds "Broken pipe",
    which says only that the socket is shut, and the container is torn
    down with the case, taking the server's traceback with it.

    The container can be asked what it printed -- ``Sandbox.logs`` exists
    and is already used to diagnose a start that went wrong. It was simply
    never asked at the one other moment it has something to say.

    The agent holds a REPL session, not the container, so the asking
    belongs to the executor, which holds both. A diagnostic that costs a
    run is not a diagnostic, so nothing here may raise.
    """

    @staticmethod
    def _dies() -> Any:
        class _Dies:
            def __init__(self) -> None:
                self.asked = 0

            def execute(self, code: str, **kwargs: Any) -> _Exec:
                error = RuntimeError("Sandbox REPL closed the connection")
                error.interpreter_lost = True  # type: ignore[attr-defined]
                raise error

            def logs(self, tail: int = 40) -> str:
                self.asked += 1
                return "Traceback (most recent call last):\n  MemoryError"

            @contextlib.contextmanager
            def session(self) -> Iterator[Any]:
                yield self

        return _Dies()

    def test_the_result_says_the_interpreter_was_what_was_lost(self) -> None:
        # The executor cannot tell a dead interpreter from any other
        # unfinished node by reading the summary prose.
        agent = CodeAgent(_Chat(["```python\nwork()\n```"]), self._dies())

        outcome = agent.run(_node())

        assert outcome.interpreter_lost is True

    def test_a_node_that_merely_ran_out_of_turns_is_not_blamed_on_it(self) -> None:
        sandbox = _Sandbox([_Exec(stdout="still going")])
        agent = CodeAgent(_Chat(["```python\nwork()\n```"]), sandbox, max_steps=1)

        outcome = agent.run(_node())

        assert outcome.interpreter_lost is False

    def test_the_container_is_asked_what_it_printed(self, caplog: Any) -> None:
        sandbox = self._dies()

        with caplog.at_level("WARNING"):
            code_executor(_Chat(["```python\nwork()\n```"]), sandbox)(_node(), "", budget=600.0)

        assert sandbox.asked == 1
        assert "MemoryError" in caplog.text

    def test_a_node_that_ended_well_is_not_interrogated(self) -> None:
        sandbox = self._dies()
        sandbox.execute = lambda code, **kw: _Exec(status="final_answer", value=1)  # type: ignore[method-assign]

        code_executor(_Chat(["```python\nfinal_answer(1)\n```"]), sandbox)(
            _node(), "", budget=600.0
        )

        assert sandbox.asked == 0

    def test_a_sandbox_that_cannot_say_is_not_an_error(self) -> None:
        # A stand-in runner in a test is not a container and has no logs.
        class _Mute(_Sandbox):
            pass

        sandbox = _Mute([])
        sandbox.execute = lambda code, **kw: (_ for _ in ()).throw(  # type: ignore[method-assign]
            type("E", (RuntimeError,), {"interpreter_lost": True})("gone")
        )

        outcome = code_executor(_Chat(["```python\nwork()\n```"]), sandbox)(
            _node(), "", budget=600.0
        )

        assert not outcome.ok

    def test_a_container_that_will_not_answer_does_not_fail_the_node(self) -> None:
        sandbox = self._dies()
        sandbox.logs = lambda tail=40: (_ for _ in ()).throw(OSError("docker is gone"))  # type: ignore[method-assign]

        outcome = code_executor(_Chat(["```python\nwork()\n```"]), sandbox)(
            _node(), "", budget=600.0
        )

        assert not outcome.ok
