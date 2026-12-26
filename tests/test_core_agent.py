"""Tests for the code agent.

The model and the sandbox are both stubbed. What is under test is the loop's
economy: one cell can do work that cost the previous system one LLM turn per
datum, observations cannot grow the prompt without limit, and the system
prompt stays byte-identical so a provider can cache it.
"""

from __future__ import annotations

import contextlib
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pytest

from bioagents.core.agent import (
    CONTAINER_LOG_LINES,
    MAX_OBSERVATION_CHARS,
    MIN_CELL_SEC,
    REPORTING_RESERVE_SEC,
    REPORTING_RESERVE_SHARE,
    RESEND_MIN_DUPLICATED_CHARS,
    RESEND_MIN_RATIO,
    ROLE_NOTES,
    SYSTEM_PROMPT,
    WORKING_FLOOR_SEC,
    CodeAgent,
    Resend,
    _resemblance,
    clip,
    code_executor,
    extract_code,
    report_container_output,
    reporting_reserve,
    system_prompt,
    working_floor,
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
            budget = CodeAgent._cell_budget(agent, remaining)  # type: ignore[arg-type]  # test double
            assert remaining - budget >= REPORTING_RESERVE_SEC, remaining

    def test_there_is_a_floor_below_which_no_cell_is_worth_issuing(self) -> None:
        from bioagents.core.agent import MIN_CELL_SEC, REPORTING_RESERVE_SEC, WORKING_FLOOR_SEC

        assert WORKING_FLOOR_SEC == MIN_CELL_SEC + REPORTING_RESERVE_SEC

    def test_a_node_inside_the_floor_stops_rather_than_sending_a_doomed_cell(self) -> None:
        # Arrange: a node whose remaining budget is below its own working floor
        # cannot safely start a cell and stops without burning a model call.
        sandbox = _Sandbox([_Exec()])
        chat = _Chat(["```python\nprint(1)\n```"])
        agent = CodeAgent(chat, sandbox)

        # Act: below MIN_CELL_SEC / (1 - REPORTING_RESERVE_SHARE), the node starts
        # inside its own floor.
        result = agent.run(_node(), budget=MIN_CELL_SEC)

        # Assert: no model call and no cell were issued, and the node said why.
        assert chat.seen == []
        assert sandbox.ran == []
        assert not result.ok
        assert "time" in result.summary.lower()

    def test_a_short_interactive_node_scales_its_reserve_instead_of_locking_itself_out(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A flat 90s reserve made 60s-130s interactive nodes unrunnable.

        In a 300s browser run, fetch_uniprot was funded 130s; with a fixed
        105s floor it only had 25s to work, finished downloading both files at
        25s, and was killed on step 2 with 98.5s still left on its clock.
        """
        # Batch nodes (600s+) keep the full 90s reserve; short nodes scale by 15%.
        assert reporting_reserve(3600.0) == REPORTING_RESERVE_SEC
        assert reporting_reserve(600.0) == REPORTING_RESERVE_SEC
        assert reporting_reserve(130.0) == pytest.approx(130.0 * REPORTING_RESERVE_SHARE)
        assert reporting_reserve(60.0) == pytest.approx(60.0 * REPORTING_RESERVE_SHARE)
        assert reporting_reserve(-5.0) == 0.0
        assert working_floor(600.0) == WORKING_FLOOR_SEC
        assert working_floor(130.0) == pytest.approx(MIN_CELL_SEC + 130.0 * REPORTING_RESERVE_SHARE)

        # Simulate run 7451f62e8a0e: 130s funded, step 1 finishes at 25s,
        # step 2 LLM replies at 31.5s (98.5s remaining < 105s old floor).
        clock = [1000.0]
        monkeypatch.setattr("bioagents.core.agent.time.monotonic", lambda: clock[0])

        class _TimedChat(_Chat):
            def __call__(self, messages: Any, *, model: str, timeout: float = 180.0) -> Reply:
                clock[0] += 10.0 if len(self.seen) == 0 else 6.5
                return super().__call__(messages, model=model, timeout=timeout)

        class _TimedSandbox(_Sandbox):
            def __init__(self) -> None:
                super().__init__(
                    [_Exec(stdout="fetched"), _Exec(status="final_answer", value="ok")]
                )
                self.budgets: list[float] = []

            def execute(self, code: str, **kwargs: Any) -> _Exec:
                self.budgets.append(kwargs["budget"])
                if len(self.ran) == 0:
                    clock[0] += 15.0
                return super().execute(code, **kwargs)

        sandbox = _TimedSandbox()
        chat = _TimedChat(["```python\nfetch()\n```", "```python\nfinal_answer('ok')\n```"])
        result = CodeAgent(chat, sandbox).run(_node(id="fetch_uniprot"), budget=130.0)

        assert result.ok is True
        assert result.steps == 2
        assert len(sandbox.ran) == 2
        # Step 1 (no prior cell) ran at t=10s (120s left) with reserve scaled to 120s -> 102.0s.
        assert sandbox.budgets[0] == pytest.approx(120.0 - reporting_reserve(120.0))
        # Step 2 (after cell 1 ran) keeps the full 130s reserve -> 79.0s.
        assert sandbox.budgets[1] == pytest.approx(98.5 - reporting_reserve(130.0))

        # Step 1 after a slow model call (e.g., 179s of 218s, 39s remaining):
        # no partial work exists yet, so the reserve scales to what remains and
        # the already-generated cell runs rather than being discarded.
        slow_clock = [0.0]
        monkeypatch.setattr("bioagents.core.agent.time.monotonic", lambda: slow_clock[0])

        class _SlowFirstCallChat(_Chat):
            def __call__(self, messages: Any, *, model: str, timeout: float = 180.0) -> Reply:
                slow_clock[0] += 179.0
                return super().__call__(messages, model=model, timeout=timeout)

        slow_sandbox = _TimedSandbox()
        slow_sandbox.results = [_Exec(status="final_answer", value="done")]
        slow_result = CodeAgent(
            _SlowFirstCallChat(["```python\nfinal_answer('done')\n```"]), slow_sandbox
        ).run(_node(id="structure_analysis"), budget=218.0)

        assert slow_result.ok is True
        assert slow_result.steps == 1
        assert slow_sandbox.budgets[0] == pytest.approx(39.0 - reporting_reserve(39.0))

    def test_entering_the_reserve_after_work_ran_salvages_a_summary(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The reporting reserve exists so a timed-out node can report what is on disk."""
        clock = [0.0]
        monkeypatch.setattr("bioagents.core.agent.time.monotonic", lambda: clock[0])

        class _TimeoutSandbox(_Sandbox):
            def execute(self, code: str, **kwargs: Any) -> _Exec:
                self.ran.append(code)
                clock[0] += 810.0
                raise RuntimeError("Cell exceeded its 800s budget")

        chat = _Chat(["```python\nblast()\n```", "Partial BLAST output saved to hits.tsv."])
        sandbox = _TimeoutSandbox([])

        with caplog.at_level(logging.INFO, logger="bioagents.core.agent"):
            result = CodeAgent(chat, sandbox).run(_node(id="blast"), budget=900.0)

        assert result.ok is False
        assert result.steps == 1
        assert len(sandbox.ran) == 1
        assert "hits.tsv" in result.summary
        assert "You are out of time." in chat.seen[-1][-1].content
        assert "node blast ran out of time; salvaged a summary" in caplog.messages

    def test_entering_the_reserve_falls_back_to_stopped_when_salvage_returns_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = [0.0]
        monkeypatch.setattr("bioagents.core.agent.time.monotonic", lambda: clock[0])

        class _SlowSandbox(_Sandbox):
            def execute(self, code: str, **kwargs: Any) -> _Exec:
                self.ran.append(code)
                clock[0] += 810.0
                return _Exec(stdout="partial")

        class _EmptySalvageChat(_Chat):
            def __call__(self, messages: Any, *, model: str, timeout: float = 180.0) -> Reply:
                if len(self.seen) == 0:
                    return super().__call__(messages, model=model, timeout=timeout)
                self.seen.append(list(messages))
                return Reply(text="", model=model)

        result = CodeAgent(_EmptySalvageChat(["```python\nwork()\n```"]), _SlowSandbox([])).run(
            _node(), budget=900.0
        )

        assert result.ok is False
        assert result.steps == 1
        assert result.summary == "node 'dock' ran out of time without calling final_answer"

    def test_the_system_prompt_points_alphafold_lookups_at_the_prediction_api(self) -> None:
        # Hard-coded model_v1..v4 filenames broke once AlphaFold DB moved to v6,
        # and structure/coder nodes fetch AlphaFold models just as often as retrieval.
        assert "alphafold.ebi.ac.uk/api/prediction/" in SYSTEM_PROMPT
        assert "pdbUrl" in SYSTEM_PROMPT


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

        third = agent.chat.seen[2][-1].content  # type: ignore[attr-defined]  # test double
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

        third = agent.chat.seen[2][-1].content  # type: ignore[attr-defined]  # test double
        assert "copy" not in third.lower()

    def test_the_first_cell_is_never_a_copy(self) -> None:
        agent, _ = self._agent([self._cell("x = 1")])

        agent.run(_node(), budget=600.0)

        second = agent.chat.seen[1][-1].content  # type: ignore[attr-defined]  # test double
        assert "copy" not in second.lower()

    def test_a_small_cell_is_left_alone(self) -> None:
        """Resending three lines costs nothing; the warning would be noise."""
        agent, _ = self._agent([self._cell("x = 1"), self._cell("x = 2")])

        agent.run(_node(), budget=600.0)

        third = agent.chat.seen[2][-1].content  # type: ignore[attr-defined]  # test double
        assert "copy" not in third.lower()

    def test_it_says_how_much_was_repeated(self) -> None:
        big = "\n".join(
            f"value_{i} = {i} * 2  # keeps this cell honestly large" for i in range(200)
        )
        agent, _ = self._agent([self._cell(big), self._cell(big + "\nextra = 1")])

        agent.run(_node(), budget=600.0)

        third = agent.chat.seen[2][-1].content  # type: ignore[attr-defined]  # test double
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

        third = agent.chat.seen[2][-1].content  # type: ignore[attr-defined]  # test double
        assert "characters" in third

    def test_a_small_cell_resent_whole_is_still_left_alone(self) -> None:
        """Identical is not enough; it has to be worth saying."""
        small = "\n".join(f"v{i} = {i}" for i in range(40))
        agent, _ = self._agent([self._cell(small), self._cell(small + "\nx = 1")])

        agent.run(_node(), budget=600.0)

        third = agent.chat.seen[2][-1].content  # type: ignore[attr-defined]  # test double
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
        error.interpreter_lost = True  # type: ignore[attr-defined]  # test double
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
        over.interpreter_lost = False  # type: ignore[attr-defined]  # test double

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
                error.interpreter_lost = True  # type: ignore[attr-defined]  # test double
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
        assert "node dock lost its interpreter" in caplog.text
        assert "MemoryError" in caplog.text

    def test_a_node_that_ended_well_is_not_interrogated(self) -> None:
        sandbox = self._dies()
        sandbox.execute = lambda code, **kw: _Exec(status="final_answer", value=1)  # type: ignore[method-assign]  # test double

        code_executor(_Chat(["```python\nfinal_answer(1)\n```"]), sandbox)(
            _node(), "", budget=600.0
        )

        assert sandbox.asked == 0

    def test_a_sandbox_that_cannot_say_is_not_an_error(self) -> None:
        # A stand-in runner in a test is not a container and has no logs.
        class _Mute(_Sandbox):
            pass

        sandbox = _Mute([])
        sandbox.execute = lambda code, **kw: (_ for _ in ()).throw(  # type: ignore[method-assign]  # test double
            type("E", (RuntimeError,), {"interpreter_lost": True})("gone")
        )

        outcome = code_executor(_Chat(["```python\nwork()\n```"]), sandbox)(
            _node(), "", budget=600.0
        )

        assert not outcome.ok

    def test_a_container_that_will_not_answer_does_not_fail_the_node(self) -> None:
        sandbox = self._dies()
        sandbox.logs = lambda tail=40: (_ for _ in ()).throw(OSError("docker is gone"))  # type: ignore[method-assign]  # test double

        outcome = code_executor(_Chat(["```python\nwork()\n```"]), sandbox)(
            _node(), "", budget=600.0
        )

        assert not outcome.ok


class TestAgentDetailsAndEdgeCases:
    """Precise behavioral checks for prompt assembly, clipping, events, budgets, and salvage."""

    def test_system_prompt_prepends_published_tools_header(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("bioagents.core.agent.toolbox.reference", lambda: "my_tool()")
        assert system_prompt() == (
            SYSTEM_PROMPT
            + "\n\n# Tools agents published earlier, already tested. Prefer them to\n"
            + "# writing the same thing again.\n"
            + "my_tool()"
        )

    def test_resend_thresholds_and_autojunk_disabled_on_repetitive_code(self) -> None:
        # Exact boundary is truthy; just below either threshold is falsy.
        assert bool(Resend(ratio=RESEND_MIN_RATIO, characters=RESEND_MIN_DUPLICATED_CHARS)) is True
        assert (
            bool(Resend(ratio=RESEND_MIN_RATIO - 0.01, characters=RESEND_MIN_DUPLICATED_CHARS))
            is False
        )
        assert (
            bool(Resend(ratio=RESEND_MIN_RATIO, characters=RESEND_MIN_DUPLICATED_CHARS - 1))
            is False
        )

        # >200 lines where half are a repeated line interleaved with differing lines:
        # with autojunk=True difflib marks the repeated line as junk (ratio ~0.005);
        # with autojunk=False the true 50% overlap is preserved.
        prev = "".join(f"a_{i}\n" if i % 2 else "x += 1\n" for i in range(210))
        curr = "".join(f"b_{i}\n" if i % 2 else "x += 1\n" for i in range(210))
        assert _resemblance(prev, curr).ratio == pytest.approx(0.5)

    def test_clip_exact_boundaries_and_balanced_head_tail(self) -> None:
        assert clip("") == ""
        assert clip("0123456789", limit=10) == "0123456789"
        assert clip("0123456789ABCDEF", limit=10) == "01234\n... [6 characters omitted] ...\nBCDEF"

    def test_instructions_format_roles_deliverables_and_sections(self) -> None:
        agent = CodeAgent(_Chat([]), _Sandbox([]))
        msgs = agent.instructions(
            _node(role="coder", deliverables=("a.csv", "b.png"), acceptance="table has 10 rows"),
            "upstream fact",
        )
        assert [m.role for m in msgs] == ["system", "user"]
        assert msgs[1].content == (
            "Task: dock the ligands\n\n"
            "You must leave these files in /workspace: a.csv, b.png. "
            "The run is checked against the files, not against your summary.\n\n"
            "It is done when: table has 10 rows\n\n"
            "upstream fact"
        )

    def test_events_payloads_broken_listener_and_chat_timeout(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Frozen clock: a slow runner must not eat into the budgets asserted below.
        monkeypatch.setattr("bioagents.core.agent.time.monotonic", lambda: 100.0)
        # Track chat timeouts and sandbox budgets as well as emitted event payloads.
        timeouts: list[float] = []
        cell_budgets: list[float] = []

        class _SpyChat(_Chat):
            def __call__(self, messages: Any, *, model: str, timeout: float = 180.0) -> Reply:
                timeouts.append(timeout)
                return super().__call__(messages, model=model, timeout=timeout)

        class _SpySandbox(_Sandbox):
            def execute(self, code: str, **kwargs: Any) -> _Exec:
                cell_budgets.append(kwargs["budget"])
                return super().execute(code, **kwargs)

        events: list[tuple[str, dict[str, Any]]] = []
        usage = Usage()
        chat = _SpyChat(["just thinking", "```python\nfinal_answer(None)\n```"])
        sandbox = _SpySandbox([_Exec(status="final_answer", value=None, stdout="from stdout")])
        agent = CodeAgent(
            chat, sandbox, usage=usage, max_steps=4, on_event=lambda k, p: events.append((k, p))
        )

        outcome = agent.run(_node(role="coder"))

        assert outcome.ok is True
        assert outcome.summary == "from stdout"
        assert 0.0 <= outcome.elapsed_sec < 60.0
        assert 0.0 <= usage.sandbox_sec < 60.0
        # Default budget is 900.0 -> chat timeout capped at 180.0, cell budget == 900 - reserve.
        assert timeouts == [180.0, 180.0]
        assert cell_budgets == [900.0 - REPORTING_RESERVE_SEC]
        assert sandbox.ran == ["final_answer(None)"]

        # Smaller budget (<180s) caps chat timeout to remaining budget instead of 180s default.
        short_timeouts: list[float] = []

        class _ShortChat(_Chat):
            def __call__(self, messages: Any, *, model: str, timeout: float = 180.0) -> Reply:
                short_timeouts.append(timeout)
                return super().__call__(messages, model=model, timeout=timeout)

        CodeAgent(
            _ShortChat(["```python\nfinal_answer(1)\n```"]),
            _Sandbox([_Exec(status="final_answer", value=1)]),
        ).run(_node(), budget=100.0)
        assert short_timeouts == [100.0]
        # First reply had no code: assistant message preserved, exact nudge sent, thought emitted.
        assert chat.seen[1][1].content == "Task: dock the ligands"
        assert chat.seen[1][2] == Message("assistant", "just thinking")
        assert chat.seen[1][3] == Message(
            "user",
            "That reply had no code block. Reply with exactly one fenced "
            "Python block, and call final_answer(...) when the task is done.",
        )
        assert events == [
            ("waiting", {"node_id": "dock", "step": 1, "model": "gpt-5.1"}),
            ("waited", {"node_id": "dock", "step": 1, "elapsed_sec": 0.0}),
            ("thought", {"node_id": "dock", "text": "just thinking"}),
            ("waiting", {"node_id": "dock", "step": 2, "model": "gpt-5.1"}),
            ("waited", {"node_id": "dock", "step": 2, "elapsed_sec": 0.0}),
            ("code", {"node_id": "dock", "step": 2, "code": "final_answer(None)"}),
            ("output", {"node_id": "dock", "step": 2, "text": "from stdout"}),
        ]

        # Final answer value longer than 1500 chars is clipped to 1500.
        long_val = "v" * 1501
        long_outcome = CodeAgent(
            _Chat(["```python\nfinal_answer('v'*1501)\n```"]),
            _Sandbox([_Exec(status="final_answer", value=long_val)]),
        ).run(_node())
        assert "1 characters omitted" in long_outcome.summary

        # A failing event listener logs its error without breaking the run.
        def broken(kind: str, payload: dict[str, Any]) -> None:
            raise RuntimeError("socket closed")

        with caplog.at_level(logging.ERROR, logger="bioagents.core.agent"):
            res = CodeAgent(
                _Chat(["```python\nfinal_answer(1)\n```"]),
                _Sandbox([_Exec(status="final_answer", value=1)]),
                on_event=broken,
            ).run(_node())
        assert res.ok is True
        assert any("event listener failed for 'code'" in msg for msg in caplog.messages)

    def test_budget_boundaries_zero_subsecond_and_exact_working_floor(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Budget == 0 stops immediately before any model call with steps=0.
        with caplog.at_level(logging.INFO, logger="bioagents.core.agent"):
            zero = CodeAgent(_Chat([]), _Sandbox([])).run(_node(), budget=0.0)
        assert zero.ok is False
        assert zero.interpreter_lost is False
        assert zero.steps == 0
        assert 0.0 <= zero.elapsed_sec < 60.0
        assert zero.summary == "node 'dock' ran out of time without calling final_answer"
        assert "node dock stopped: ran out of time" in caplog.messages

        # Sub-second budget (0.5s): already below floor, stops before calling the model.
        sub_chat = _Chat(["```python\nx = 1\n```"])
        sub = CodeAgent(sub_chat, _Sandbox([])).run(_node(), budget=0.5)
        assert sub.ok is False
        assert sub.steps == 0
        assert sub.transcript == ()
        assert sub_chat.seen == []
        assert sub.summary == "node 'dock' ran out of time without calling final_answer"

        # Crossing the floor *during* the model call stops without running a doomed cell.
        clock = [100.0]
        monkeypatch.setattr("bioagents.core.agent.time.monotonic", lambda: clock[0])

        class _SlowModelChat(_Chat):
            def __call__(self, messages: Any, *, model: str, timeout: float = 180.0) -> Reply:
                clock[0] += 45.0
                return super().__call__(messages, model=model, timeout=timeout)

        cross_sandbox = _Sandbox([_Exec()])
        crossed = CodeAgent(_SlowModelChat(["```python\nx = 1\n```"]), cross_sandbox).run(
            _node(), budget=60.0
        )
        assert crossed.ok is False
        assert crossed.steps == 1
        assert crossed.transcript == ("x = 1",)
        assert cross_sandbox.ran == []
        assert crossed.summary == "node 'dock' ran out of time without calling final_answer"

        # Exactly working_floor(budget) remaining (pinned clock) executes the cell.
        monkeypatch.setattr("bioagents.core.agent.time.monotonic", lambda: 100.0)
        sandbox = _Sandbox([_Exec(status="final_answer", value="done")])
        exact = CodeAgent(_Chat(["```python\nfinal_answer('done')\n```"]), sandbox).run(
            _node(), budget=WORKING_FLOOR_SEC
        )
        assert exact.ok is True
        assert sandbox.ran == ["final_answer('done')"]

    def test_cell_exception_logs_emits_clips_and_reports_interpreter_loss(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Non-fatal cell exception: clipped at 1000 chars in user prompt, sandbox_sec tracked,
        # warning logged, output event emitted.
        long_err = "E" * 1001

        class _FlakySandbox(_Sandbox):
            def execute(self, code: str, **kwargs: Any) -> _Exec:
                self.ran.append(code)
                if len(self.ran) == 1:
                    raise RuntimeError(long_err)
                return _Exec(status="final_answer", value="recovered")

        events: list[tuple[str, dict[str, Any]]] = []
        usage = Usage()
        chat = _Chat(["```python\nstep1()\n```", "```python\nfinal_answer('recovered')\n```"])
        agent = CodeAgent(
            chat,
            _FlakySandbox([]),
            usage=usage,
            max_steps=4,
            on_event=lambda k, p: events.append((k, p)),
        )

        with caplog.at_level(logging.WARNING, logger="bioagents.core.agent"):
            outcome = agent.run(_node())

        assert outcome.ok is True
        assert 0.0 <= usage.sandbox_sec < 60.0
        assert any(f"cell failed for node dock: {long_err}" in msg for msg in caplog.messages)
        assert events[3] == ("output", {"node_id": "dock", "step": 1, "text": long_err})
        user_feedback = chat.seen[1][-1]
        assert user_feedback.role == "user"
        assert user_feedback.content == (
            f"The cell failed: {clip(long_err, 1000)}\n\nAnything it wrote to "
            "/workspace before it stopped is still there. Do not retry the same "
            "thing: either take a cheaper route or report what you have with "
            "final_answer(...).\n\n[turn 1 of 4]"
        )

        # Fatal interpreter loss reports exact step and reason.
        class _LostSandbox(_Sandbox):
            def execute(self, code: str, **kwargs: Any) -> _Exec:
                err = RuntimeError("broken pipe")
                err.interpreter_lost = True  # dynamic test attribute  # type: ignore[attr-defined]  # test double
                raise err

        lost = CodeAgent(_Chat(["```python\nwork()\n```"]), _LostSandbox([])).run(_node())
        assert lost.ok is False
        assert lost.interpreter_lost is True
        assert lost.steps == 1
        assert (
            lost.summary == "node 'dock' lost the sandbox interpreter without calling final_answer"
        )

    def test_deliverable_nudge_and_resend_notice_combine_without_overwriting(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Both deliverables-exist nudge and resend warning fire on step 2, so `+=`
        # keeps both notices in the same user turn.
        big_cell = "\n".join(f"line_{i:03d} = {i} * 1234567890" for i in range(160))
        assert len(big_cell) >= RESEND_MIN_DUPLICATED_CHARS
        node = _node(deliverables=("out.csv",))

        class _WriterSandbox(_Sandbox):
            def execute(self, code: str, **kwargs: Any) -> _Exec:
                self.ran.append(code)
                if len(self.ran) == 2:
                    (tmp_path / "out.csv").write_text("a,b\n1,2\n", encoding="utf-8")
                    return _Exec(stdout="wrote")
                if len(self.ran) == 3:
                    return _Exec(status="final_answer", value="ok")
                return _Exec(stdout="prep")

        chat = _Chat(
            [
                f"```python\n{big_cell}\n```",
                f"```python\n{big_cell}\n```",
                "```python\nfinal_answer('ok')\n```",
            ]
        )
        agent = CodeAgent(chat, _WriterSandbox([]), max_steps=5, workspace=tmp_path)

        with caplog.at_level(logging.INFO, logger="bioagents.core.agent"):
            outcome = agent.run(node)

        assert outcome.ok is True
        step1_msg = chat.seen[1][-1].content
        assert step1_msg == "prep\n\n[turn 1 of 5]"
        step2_msg = chat.seen[2][-1].content
        expected_chars = round(len(big_cell), -2)
        assert (
            "\n\n[/workspace now holds every file you were asked for. If they "
            "are right, call final_answer(...) with what they say. Keep going "
            "only to finish something the task asked for and these do not "
            "cover — not to cross-check a source that has not failed.]"
        ) in step2_msg
        assert (
            f"\n\n[That cell repeated roughly {expected_chars:,} characters of your last one "
            "(100% of it). The namespace kept everything the previous cell bound before it "
            "stopped, and /workspace kept its files, so send only what changes — not a "
            "corrected copy of work that already ran.]"
        ) in step2_msg
        assert (
            f"node dock step 2 repeated {len(big_cell)} characters (100%) of the previous cell"
            in caplog.messages
        )

    def test_steps_left_closing_warning_and_last_call_paths(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Verify _steps_left at exact closing boundary and at step == max_steps.
        agent = CodeAgent(_Chat([]), _Sandbox([]), max_steps=3)
        assert agent._steps_left(2) == (
            "\n\n[1 turn left. Stop working now: "
            "write what you have to /workspace and call final_answer(...) with a "
            "summary of it. A node that runs out of turns reports nothing.]"
        )
        assert agent._steps_left(3) == ""

        # _last_call succeeds on sub-second remaining budget (0.5s), emits thought,
        # logs salvage, clips summary at 1500 chars, and passes timeout <= 120.0.
        timeouts: list[float] = []
        long_salvage = "S" * 1501

        class _SalvageChat(_Chat):
            def __call__(self, messages: Any, *, model: str, timeout: float = 180.0) -> Reply:
                timeouts.append(timeout)
                return super().__call__(messages, model=model, timeout=timeout)

        events: list[tuple[str, dict[str, Any]]] = []
        chat = _SalvageChat([long_salvage])
        monkeypatch.setattr("bioagents.core.agent.time.monotonic", lambda: 100.0)
        salvage_agent = CodeAgent(
            chat,
            _Sandbox([_Exec(stdout="working")]),
            max_steps=1,
            on_event=lambda k, p: events.append((k, p)),
        )
        with caplog.at_level(logging.INFO, logger="bioagents.core.agent"):
            salvaged = salvage_agent._last_call(
                _node(), [Message("system", "s")], "m", deadline=100.5, started=99.0
            )
        assert salvaged is not None
        assert salvaged.ok is False
        assert salvaged.summary == clip(long_salvage, 1500)
        assert salvaged.elapsed_sec == pytest.approx(1.0)
        assert salvaged.transcript == ()
        assert timeouts == [pytest.approx(0.5)]
        # With >120s remaining, _last_call caps chat timeout at 120.0s.
        timeouts.clear()
        salvage_agent._last_call(
            _node(), [Message("system", "s")], "m", deadline=600.0, started=99.0
        )
        assert timeouts == [pytest.approx(120.0)]
        assert chat.seen[0][-1] == Message(
            "user",
            "You are out of turns. Reply with prose, not code: summarise what you "
            "achieved, name the files you left in /workspace, and say plainly what "
            "is missing. This is the only thing that will be reported.",
        )
        assert ("thought", {"node_id": "dock", "text": clip(long_salvage, 500)}) in events
        assert "node dock ran out of steps; salvaged a summary" in caplog.messages

        # _last_call returns None when remaining == 0.0 (no chat call made).
        no_time_chat = _Chat(["should not be called"])
        assert (
            CodeAgent(no_time_chat, _Sandbox([]), max_steps=1)._last_call(
                _node(), [], "m", deadline=100.0, started=99.0
            )
            is None
        )
        assert no_time_chat.seen == []

        # _last_call returns None when chat returns empty/None text, falling back to _stopped.
        class _EmptyReplyChat(_Chat):
            def __call__(self, messages: Any, *, model: str, timeout: float = 180.0) -> Reply:
                if len(self.seen) == 0:
                    return super().__call__(messages, model=model, timeout=timeout)
                return Reply(text="", model=model)

        stopped = CodeAgent(
            _EmptyReplyChat(["```python\nx = 1\n```"]),
            _Sandbox([_Exec(stdout="ok")]),
            max_steps=1,
        ).run(_node())
        assert stopped.ok is False
        assert stopped.steps == 1
        assert stopped.transcript == ("x = 1",)
        assert stopped.summary == "node 'dock' used all 1 steps without calling final_answer"

        # _last_call catches chat exception and logs error with node id.
        class _FailLastChat(_Chat):
            def __call__(self, messages: Any, *, model: str, timeout: float = 180.0) -> Reply:
                if len(self.seen) == 0:
                    return super().__call__(messages, model=model, timeout=timeout)
                raise RuntimeError("api down")

        with caplog.at_level(logging.ERROR, logger="bioagents.core.agent"):
            fallback = CodeAgent(
                _FailLastChat(["```python\nx = 1\n```"]),
                _Sandbox([_Exec(stdout="ok")]),
                max_steps=1,
            ).run(_node())
        assert fallback.summary == "node 'dock' used all 1 steps without calling final_answer"
        assert any("final-answer turn failed for node dock" in msg for msg in caplog.messages)

    def test_observe_formats_stdout_stderr_traceback_value_and_empty(self) -> None:
        tb = "T" * 2501
        obs_err = CodeAgent._observe(_Exec(stdout="out", stderr="err", traceback=tb))
        assert obs_err == f"out\n\nstderr:\nerr\n\nThe cell raised:\n{clip(tb, 2500)}"

        val = "V" * 1001
        assert CodeAgent._observe(_Exec(value=val)) == f"Value: {clip(val, 1000)}"
        assert CodeAgent._observe(_Exec(value=None)) == "(the cell produced no output)"

    def test_code_executor_wiring_and_report_container_output_diagnostics(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Frozen clock: a slow runner must not eat into the budgets asserted below.
        monkeypatch.setattr("bioagents.core.agent.time.monotonic", lambda: 100.0)
        # Verify code_executor forwards workspace, max_steps, on_event, and budget.
        events: list[tuple[str, dict[str, Any]]] = []
        seen_budgets: list[float] = []

        class _ConfiguredSandbox(_Sandbox):
            def __init__(self) -> None:
                super().__init__([_Exec(stdout="step1"), _Exec(status="final_answer", value="ok")])
                self.config = type("Cfg", (), {"workspace": tmp_path})()

            def execute(self, code: str, **kwargs: Any) -> _Exec:
                seen_budgets.append(kwargs["budget"])
                (tmp_path / "res.csv").write_text("a,b\n1,2\n", encoding="utf-8")
                return super().execute(code, **kwargs)

        chat = _Chat(["```python\nx = 1\n```", "```python\nfinal_answer('ok')\n```"])
        sandbox = _ConfiguredSandbox()
        executor = code_executor(
            chat, sandbox, max_steps=2, on_event=lambda k, p: events.append((k, p))
        )

        result = executor(_node(deliverables=("res.csv",)), "", budget=200.0)

        assert result.ok is True
        assert seen_budgets[0] == 200.0 - reporting_reserve(200.0)
        assert any(k == "code" for k, _ in events)
        # Workspace was wired so the deliverable nudge fired after step 1.
        assert "/workspace now holds every file" in chat.seen[1][-1].content

        # max_steps=1 stops after 1 step.
        chat1 = _Chat(["```python\nx = 1\n```", ""])
        res1 = code_executor(chat1, _Sandbox([_Exec(stdout="a")]), max_steps=1)(
            _node(), "", budget=200.0
        )
        assert res1.ok is False
        assert "used all 1 steps" in res1.summary

        # report_container_output checks tail=CONTAINER_LOG_LINES, warning text,
        # debug log on failure, and None/blank tail safety.
        asked_tails: list[int | None] = []

        class _LogSandbox:
            def __init__(self, reply: Any, exc: Exception | None = None) -> None:
                self.reply = reply
                self.exc = exc

            def logs(self, *, tail: int | None = None) -> Any:
                asked_tails.append(tail)
                if self.exc is not None:
                    raise self.exc
                return self.reply

        with caplog.at_level(logging.WARNING, logger="bioagents.core.agent"):
            report_container_output(_LogSandbox("OOMKilled"), "dock")  # type: ignore[arg-type]  # test double
        assert asked_tails == [CONTAINER_LOG_LINES]
        assert (
            "node dock lost its interpreter; the container last said:\nOOMKilled" in caplog.messages
        )

        # Blank or None tail logs nothing and does not raise.
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="bioagents.core.agent"):
            report_container_output(_LogSandbox(None), "dock")  # type: ignore[arg-type]  # test double
            report_container_output(_LogSandbox("   \n"), "dock")  # type: ignore[arg-type]  # test double
        assert caplog.messages == []

        # Failure to read logs emits debug message naming node_id and error.
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="bioagents.core.agent"):
            report_container_output(
                _LogSandbox("", exc=OSError("daemon down")),
                "dock",  # type: ignore[arg-type]  # test double
            )
        assert "could not read the container's output for dock: daemon down" in caplog.messages


def test_system_prompt_advertises_crossbar_module() -> None:
    """Explicit assertion so mutmut cannot survive removing biokit.data.crossbar."""
    assert "biokit.data.crossbar" in SYSTEM_PROMPT
