"""The agent's view of the library it extends.

Two things matter and they pull against each other. The agent has to learn
what has already been published, which changes between runs; and the system
prompt has to keep a stable prefix, because every provider caches on one and
the benchmark's cache hit rate is over 60%. So the learned part goes last.
"""

from __future__ import annotations

import pytest

from bioagents.core.agent import SYSTEM_PROMPT, system_prompt
from biokit import toolbox

GOOD = '''
def tidy_scan(rows: list[float]) -> float:
    """Average a scan."""
    return sum(rows) / len(rows)
'''
GOOD_TEST = "from toolbox.scanning import tidy_scan\n\ndef test_it():\n    assert tidy_scan([1.0, 3.0]) == 2.0\n"


@pytest.fixture(autouse=True)
def _a_toolbox_of_our_own(tmp_path, monkeypatch):
    monkeypatch.setenv("BIOAGENTS_TOOLBOX", str(tmp_path / "toolbox"))
    toolbox.forget()
    yield
    toolbox.forget()


def test_the_agent_is_told_how_to_publish() -> None:
    assert "from biokit.toolbox import publish" in system_prompt()


def test_publishing_is_described_as_earning_a_place() -> None:
    """An agent told only "you may publish" publishes everything it writes."""
    prompt = system_prompt()

    assert "test" in prompt.lower()
    assert "fresh interpreter" in prompt or "on its own" in prompt


def test_a_published_tool_is_advertised_with_its_signature() -> None:
    toolbox.publish("scanning", GOOD, GOOD_TEST)

    prompt = system_prompt()

    assert "toolbox.scanning" in prompt
    assert "tidy_scan" in prompt
    assert "Average a scan." in prompt


def test_nothing_published_means_nothing_advertised() -> None:
    assert "toolbox.scanning" not in system_prompt()


def test_the_cached_prefix_does_not_move_when_a_tool_is_published() -> None:
    """The whole reason the learned part is last.

    If publishing a tool changed the front of the prompt, every agent in
    every later run would pay full price for a prefix the provider had
    already cached.
    """
    before = system_prompt()

    toolbox.publish("scanning", GOOD, GOOD_TEST)
    after = system_prompt()

    assert after.startswith(SYSTEM_PROMPT)
    assert before.startswith(SYSTEM_PROMPT)
    assert len(after) > len(before)
