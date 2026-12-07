"""Conformance tests for the WebSocket vocabulary.

The client is the contract. `app.js` dispatches on `data.type` in one switch,
and a frame the switch does not name is a frame that vanishes silently — the
browser shows nothing and no error is raised anywhere. So the vocabulary here
is checked against the switch itself, parsed out of the shipped file, rather
than against a copy of it that can drift.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from bioagents.server.events import CLIENT_VOCABULARY, EventTranslator, structured

if TYPE_CHECKING:
    from collections.abc import Iterable

APP_JS = Path("frontend/static/js/app.js")

#: The dispatch switch, located by the function that owns it.
_HANDLER = re.compile(r"function handleMessage\(data\)\s*\{(.*?)\n\}", re.DOTALL)
_CASE = re.compile(r"case '([a-z_]+)':")


def _client_cases() -> set[str]:
    """Every `data.type` app.js actually handles."""
    body = _HANDLER.search(APP_JS.read_text(encoding="utf-8"))
    assert body is not None, "handleMessage switch not found in app.js"
    return set(_CASE.findall(body.group(1)))


def _types(frames: Iterable[dict[str, Any]]) -> list[str]:
    return [f["type"] for f in frames]


# -- the contract itself ------------------------------------------------


def test_the_declared_vocabulary_is_what_the_client_handles() -> None:
    # Drift in either direction is a bug: a frame the client ignores, or a
    # client branch the server can never reach.
    assert _client_cases() == CLIENT_VOCABULARY


def test_every_frame_the_translator_emits_is_in_the_vocabulary() -> None:
    # Arrange: drive it with the whole v2 event stream.
    translator = EventTranslator()
    emitted: list[str] = []
    for kind, payload in _full_run():
        emitted.extend(_types(translator.feed(kind, payload)))

    # Assert
    assert emitted, "the translator emitted nothing for a complete run"
    assert set(emitted) <= CLIENT_VOCABULARY


def test_an_unknown_event_is_dropped_rather_than_guessed_at() -> None:
    # A new scheduler event must not reach the browser as a malformed frame.
    translator = EventTranslator()

    # Act / Assert
    assert translator.feed("some_future_event", {"node_id": "x"}) == []


def _full_run() -> list[tuple[str, dict[str, Any]]]:
    return [
        ("plan_ready", {"plan": {"nodes": []}, "summary": "2 nodes in 1 layers"}),
        ("run_started", {"goal": "dock things", "plan": "2 nodes"}),
        ("node_started", {"node_id": "dock", "role": "docking", "goal": "dock it"}),
        ("thought", {"node_id": "dock", "text": "I will build a box."}),
        ("code", {"node_id": "dock", "step": 1, "code": "import biokit.dock"}),
        ("output", {"node_id": "dock", "step": 1, "text": "ok"}),
        ("node_retry", {"node_id": "dock", "attempt": 2, "reason": "no file"}),
        ("node_finished", {"node_id": "dock", "detail": "best -9.4"}),
        ("node_failed", {"node_id": "rank", "detail": "crashed"}),
        ("node_skipped", {"node_id": "report", "reason": "blocked by rank"}),
        ("run_finished", {"summary": "1/2 nodes completed in 5s", "ok": False}),
        ("answer", {"text": "The best pose scores -9.4 kcal/mol."}),
    ]


# -- per-event translation ----------------------------------------------


def test_a_started_node_becomes_an_agent_update() -> None:
    # Arrange
    translator = EventTranslator(total_nodes=4)

    # Act
    frames = translator.feed(
        "node_started", {"node_id": "dock", "role": "docking", "goal": "dock it"}
    )

    # Assert — the client keys its agent registry off this field.
    assert _types(frames) == ["agent_update"]
    assert frames[0]["agent"] == "docking"


def test_progress_reflects_how_much_of_the_plan_is_done() -> None:
    # Arrange
    translator = EventTranslator(total_nodes=4)
    translator.feed("node_started", {"node_id": "a", "role": "coder", "goal": "g"})

    # Act
    translator.feed("node_finished", {"node_id": "a", "detail": "done"})
    frames = translator.feed("node_started", {"node_id": "b", "role": "ml", "goal": "g"})

    # Assert
    assert frames[0]["progress"] == pytest.approx(25.0)


def test_progress_cannot_exceed_a_full_bar() -> None:
    # A plan can grow a node on a retry; the bar must not run off the end.
    translator = EventTranslator(total_nodes=1)
    for node in ("a", "b", "c"):
        translator.feed("node_started", {"node_id": node, "role": "coder", "goal": "g"})
        translator.feed("node_finished", {"node_id": node, "detail": "done"})
    frames = translator.feed("node_started", {"node_id": "d", "role": "coder", "goal": "g"})

    # Assert
    assert frames[0]["progress"] == 100.0


def test_a_finished_node_reports_what_it_found() -> None:
    # Arrange
    translator = EventTranslator()
    translator.feed("node_started", {"node_id": "dock", "role": "docking", "goal": "g"})

    # Act
    frames = translator.feed("node_finished", {"node_id": "dock", "detail": "best -9.4"})

    # Assert: the status frame first, so the node stops looking busy, then
    # what it found.
    assert _types(frames) == ["node_status", "message"]
    assert frames[0]["state"] == "done"
    assert frames[1]["content"] == "best -9.4"
    assert frames[1]["agent"] == "docking"
    # Prose stays prose: there is nothing to lay out as a table.
    assert "result" not in frames[1]


def test_a_failed_node_becomes_an_error_naming_the_node() -> None:
    # Arrange
    translator = EventTranslator()
    translator.feed("node_started", {"node_id": "dock", "role": "docking", "goal": "g"})

    # Act
    frames = translator.feed("node_failed", {"node_id": "dock", "detail": "crashed"})

    # Assert
    assert _types(frames) == ["node_status", "error"]
    assert frames[0]["state"] == "failed"
    assert "dock" in frames[1]["message"]
    assert "crashed" in frames[1]["message"]


def test_a_skipped_node_is_logged_with_its_cause() -> None:
    # Arrange
    translator = EventTranslator()

    # Act
    frames = translator.feed("node_skipped", {"node_id": "rank", "reason": "blocked by dock"})

    # Assert
    assert _types(frames) == ["log"]
    assert "blocked by dock" in frames[0]["message"]


def test_the_answer_closes_the_run() -> None:
    # Arrange
    translator = EventTranslator()

    # Act
    frames = translator.feed("answer", {"text": "Done."})

    # Assert — the client leaves its working state only on `complete`.
    assert _types(frames) == ["message", "complete"]
    assert frames[0]["content"] == "Done."


def test_a_retry_is_visible_rather_than_silent() -> None:
    # A node quietly running twice is how a run looks stuck.
    translator = EventTranslator()
    translator.feed("node_started", {"node_id": "dock", "role": "docking", "goal": "g"})

    # Act
    frames = translator.feed("node_retry", {"node_id": "dock", "attempt": 2, "reason": "no file"})

    # Assert
    assert _types(frames) == ["log"]
    assert "attempt 2" in frames[0]["message"]


# -- the code panel -----------------------------------------------------


def test_code_and_its_output_build_one_step() -> None:
    # Arrange
    translator = EventTranslator()
    translator.feed("node_started", {"node_id": "dock", "role": "docking", "goal": "g"})
    translator.feed("thought", {"node_id": "dock", "text": "I will build a box."})
    translator.feed("code", {"node_id": "dock", "step": 1, "code": "dock()"})

    # Act
    frames = translator.feed("output", {"node_id": "dock", "step": 1, "text": "-9.4"})

    # Assert
    assert _types(frames) == ["code_execution"]
    step = frames[0]["steps"][-1]
    assert step == {"step": 1, "thought": "I will build a box.", "code": "dock()", "output": "-9.4"}


def test_a_thought_alone_does_not_redraw_the_code_panel() -> None:
    # The panel is per-step; a thought with no code yet is not a step. But it
    # is reasoning, and reasoning you only see once the cell finished is not
    # something you can watch.
    translator = EventTranslator()
    translator.feed("node_started", {"node_id": "dock", "role": "docking", "goal": "g"})

    # Act
    frames = translator.feed("thought", {"node_id": "dock", "text": "thinking"})

    # Assert
    assert _types(frames) == ["reasoning"]
    assert frames[0]["text"] == "thinking"
    assert frames[0]["agent"] == "docking"


def test_an_empty_thought_says_nothing() -> None:
    translator = EventTranslator()
    assert translator.feed("thought", {"node_id": "dock", "text": "  "}) == []


def test_each_step_is_kept_so_the_panel_shows_the_whole_node() -> None:
    # Arrange
    translator = EventTranslator()
    translator.feed("node_started", {"node_id": "dock", "role": "docking", "goal": "g"})

    # Act
    for step in (1, 2, 3):
        translator.feed("code", {"node_id": "dock", "step": step, "code": f"s{step}"})
    frames = translator.feed("output", {"node_id": "dock", "step": 3, "text": "ok"})

    # Assert
    assert [s["step"] for s in frames[0]["steps"]] == [1, 2, 3]


def test_a_second_node_does_not_inherit_the_first_nodes_steps() -> None:
    # Arrange: parallel agents share one panel keyed by agent.
    translator = EventTranslator()
    translator.feed("node_started", {"node_id": "a", "role": "coder", "goal": "g"})
    translator.feed("code", {"node_id": "a", "step": 1, "code": "x"})
    translator.feed("node_started", {"node_id": "b", "role": "ml", "goal": "g"})

    # Act
    frames = translator.feed("code", {"node_id": "b", "step": 1, "code": "y"})

    # Assert
    assert len(frames[0]["steps"]) == 1
    assert frames[0]["agent"] == "ml"


def test_code_from_an_unannounced_node_still_renders() -> None:
    # Events can be dropped on a reconnect; the panel must not lose the code.
    translator = EventTranslator()

    # Act
    frames = translator.feed("code", {"node_id": "ghost", "step": 1, "code": "x"})

    # Assert
    assert _types(frames) == ["code_execution"]
    assert frames[0]["agent"] == "ghost"


def test_the_answer_is_attributed_to_a_real_role() -> None:
    """The UI looks the agent name up in its roster, so it has to be in it."""
    from bioagents.core.plan import ALL_ROLES
    from bioagents.server.events import EventTranslator

    frames = EventTranslator().feed("answer", {"text": "42"})

    message = next(frame for frame in frames if frame["type"] == "message")
    assert message["agent"] in ALL_ROLES


def test_the_client_shows_the_role_the_answer_is_attributed_to() -> None:
    """Outside advanced mode app.js renders only ANSWER_ROLES.

    The server names the role on the `answer` frame. If the two disagree the
    run completes, the artifacts land, and the user sees no answer at all.
    """
    import re
    from pathlib import Path

    from bioagents.server.events import EventTranslator

    source = (Path(__file__).resolve().parents[1] / "frontend/static/js/app.js").read_text()
    match = re.search(r"const ANSWER_ROLES = \[([^\]]*)\]", source)
    assert match, "ANSWER_ROLES is gone from app.js"
    shown = {name.strip().strip("'\"") for name in match.group(1).split(",") if name.strip()}

    frames = EventTranslator().feed("answer", {"text": "42"})
    message = next(frame for frame in frames if frame["type"] == "message")
    assert message["agent"] in shown


def test_every_role_the_scheduler_can_run_has_a_panel_in_the_client() -> None:
    """A role missing from app.js's roster is an agent that never lights up.

    The previous roster listed thirty-one agents, fourteen of which the
    rewrite had removed, and was missing eight that it had added.
    """
    import re
    from pathlib import Path

    from bioagents.core.plan import ALL_ROLES

    source = (Path(__file__).resolve().parents[1] / "frontend/static/js/app.js").read_text()
    block = source[
        source.index("const AGENTS = {") : source.index("\n};", source.index("const AGENTS = {"))
    ]
    known = set(re.findall(r"^\s{4}(\w+):\s*\{", block, re.MULTILINE))

    assert set(ALL_ROLES) <= known, f"no panel for {sorted(set(ALL_ROLES) - known)}"
    assert known <= set(ALL_ROLES), (
        f"panel for a role that does not exist: {sorted(known - set(ALL_ROLES))}"
    )


class TestAResultThatIsDataArrivesAsData:
    """Agents end with ``final_answer({...})`` and the browser got ``str()``.

    So a node's actual findings reached the user as a paragraph of
    ``{'file': '/workspace/p53_alphafold.pdb', 'size_bytes': 254339, ...}``,
    which is a table that has been destroyed rather than rendered.
    """

    def test_a_dict_result_is_parsed_for_the_client(self) -> None:
        # Arrange
        translator = EventTranslator()
        translator.feed("node_started", {"node_id": "fetch", "role": "retrieval", "goal": "g"})
        detail = "{'file': '/workspace/p53.pdb', 'size_bytes': 254339, 'residues': 393}"

        # Act
        frames = translator.feed("node_finished", {"node_id": "fetch", "detail": detail})

        # Assert
        result = frames[1]["result"]
        assert result == {"file": "/workspace/p53.pdb", "size_bytes": 254339, "residues": 393}
        # The text is kept too: the client decides, not the server.
        assert frames[1]["content"] == detail

    def test_prose_is_left_alone(self) -> None:
        assert structured("The best pose scores -9.4 kcal/mol.") is None

    def test_a_result_that_does_not_parse_is_not_guessed_at(self) -> None:
        assert structured("{this is not a literal}") is None

    def test_nothing_in_a_result_is_executed(self) -> None:
        # literal_eval only: a model's output reaches this function, so a
        # call in it must be a parse failure and never a call.
        assert structured("{'x': __import__('os').system('true')}") is None


class TestWhetherANodeLooksAlive:
    """A node waiting on the model and a node that has died looked the same.

    The run that prompted this sat 11.6 minutes at 0.01% CPU, and the only
    way to tell which it was came from outside the application.
    """

    def test_asking_the_model_says_so(self) -> None:
        # Arrange
        translator = EventTranslator()
        translator.feed("node_started", {"node_id": "an", "role": "coder", "goal": "g"})

        # Act
        frames = translator.feed("waiting", {"node_id": "an", "step": 2, "model": "m"})

        # Assert
        assert _types(frames) == ["node_status"]
        assert frames[0]["state"] == "thinking"
        assert frames[0]["step"] == 2

    def test_the_answer_reports_how_long_it_took(self) -> None:
        # Arrange
        translator = EventTranslator()
        translator.feed("node_started", {"node_id": "an", "role": "coder", "goal": "g"})

        # Act
        frames = translator.feed("waited", {"node_id": "an", "step": 2, "elapsed_sec": 94.2})

        # Assert
        assert frames[0]["state"] == "running"
        assert frames[0]["elapsed_sec"] == 94.2


def test_a_code_panel_names_the_node_it_belongs_to() -> None:
    # Two nodes can share a role. The client keyed panels by agent name, so
    # parallel siblings overwrote each other and the panel showed whichever
    # spoke last.
    translator = EventTranslator()
    translator.feed("node_started", {"node_id": "left", "role": "coder", "goal": "g"})
    translator.feed("node_started", {"node_id": "right", "role": "coder", "goal": "g"})

    # Act
    left = translator.feed("code", {"node_id": "left", "step": 1, "code": "a = 1"})
    right = translator.feed("code", {"node_id": "right", "step": 1, "code": "b = 2"})

    # Assert
    assert left[0]["node_id"] == "left"
    assert right[0]["node_id"] == "right"
    assert left[0]["agent"] == right[0]["agent"] == "coder"
