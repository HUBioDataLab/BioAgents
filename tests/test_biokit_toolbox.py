"""Tests for the learned-tool library.

An agent that solves something well should not solve it again from scratch
next week. The benchmark's ESM node called one real biokit function and then
wrote forty lines of boilerplate around it to turn a matrix into a table --
every run, at output-token prices, which are wall-clock prices.

The gate is the whole design. A tool nobody checked is worse than no tool:
it would be advertised in the prompt as something that works.
"""

from __future__ import annotations

import pytest

from biokit import toolbox

GOOD = '''
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b
'''

GOOD_TEST = """
from toolbox.adder import add

def test_add():
    assert add(2, 3) == 5
"""


@pytest.fixture(autouse=True)
def _a_toolbox_of_our_own(tmp_path, monkeypatch):
    monkeypatch.setenv("BIOAGENTS_TOOLBOX", str(tmp_path / "toolbox"))
    toolbox.forget()
    yield
    toolbox.forget()


# -- the gate ------------------------------------------------------------


def test_a_tool_whose_test_passes_is_published() -> None:
    result = toolbox.publish("adder", GOOD, GOOD_TEST)

    assert result.published
    assert "adder" in toolbox.names()


def test_a_tool_whose_test_fails_is_not_published() -> None:
    wrong = GOOD.replace("return a + b", "return a * b")

    result = toolbox.publish("adder", wrong, GOOD_TEST)

    assert not result.published
    assert "adder" not in toolbox.names()
    assert result.detail  # the agent is told why, or it cannot fix it


def test_a_tool_with_no_test_is_not_published() -> None:
    """An untested tool advertised as working is a trap for the next run."""
    assert not toolbox.publish("adder", GOOD, "").published


def test_source_that_does_not_compile_is_rejected() -> None:
    result = toolbox.publish("broken", "def oops(:\n", GOOD_TEST)

    assert not result.published
    assert "syntax" in result.detail.lower()


def test_a_tool_that_needs_the_notebooks_state_is_rejected() -> None:
    """It must stand on its own: the cell that wrote it is gone next run.

    This is the common failure. An agent builds something that works in the
    cell where `df` and `scorer` already exist, and it is useless anywhere
    else.
    """
    leaky = "def summarise():\n    return df.shape\n"
    leaky_test = "from toolbox.leaky import summarise\n\ndef test_it():\n    summarise()\n"

    assert not toolbox.publish("leaky", leaky, leaky_test).published


def test_a_name_that_is_not_an_identifier_is_rejected() -> None:
    assert not toolbox.publish("my tool!", GOOD, GOOD_TEST).published


def test_a_biokit_module_cannot_be_shadowed() -> None:
    """Publishing `chem` would quietly replace the real one for every agent."""
    result = toolbox.publish("chem", GOOD, GOOD_TEST)

    assert not result.published
    assert "chem" in result.detail


def test_a_failed_replacement_leaves_the_working_tool_alone() -> None:
    """A later agent's bad idea must not break what already works."""
    toolbox.publish("adder", GOOD, GOOD_TEST)

    result = toolbox.publish("adder", GOOD.replace("a + b", "a - b"), GOOD_TEST)

    assert not result.published
    assert toolbox.load("adder").add(2, 3) == 5


def test_a_better_version_replaces_the_old_one() -> None:
    toolbox.publish("adder", GOOD, GOOD_TEST)
    improved = GOOD.replace("Add two numbers.", "Add two numbers, now documented properly.")

    assert toolbox.publish("adder", improved, GOOD_TEST).published
    assert "documented properly" in toolbox.reference()


def test_a_published_tool_can_be_removed() -> None:
    toolbox.publish("adder", GOOD, GOOD_TEST)

    assert toolbox.remove("adder")
    assert not toolbox.remove("adder")
    assert "adder" not in toolbox.names()


# -- what the agent is told ----------------------------------------------


def test_published_tools_are_listed_with_their_signatures() -> None:
    toolbox.publish("adder", GOOD, GOOD_TEST)

    listing = toolbox.reference()

    assert "toolbox.adder" in listing
    assert "add(a: int, b: int) -> int" in listing
    assert "Add two numbers." in listing


def test_a_tools_own_test_is_not_itself_a_tool() -> None:
    """It is kept beside the tool, but it is not something to call.

    Listed as one it would be advertised in the prompt, and an agent would
    reasonably try to use `toolbox.test_adder.test_add` as a capability.
    """
    toolbox.publish("adder", GOOD, GOOD_TEST)

    assert toolbox.names() == ("adder",)
    assert "test_adder" not in toolbox.reference()


def test_an_empty_toolbox_lists_nothing() -> None:
    assert toolbox.reference() == ""


def test_published_str_renders_verdict_with_and_without_detail() -> None:
    """The agent reads str(Published) directly to understand what happened."""
    assert str(toolbox.Published("adder", True)) == "adder: published"
    assert str(toolbox.Published("adder", False, "bad syntax")) == "adder: rejected: bad syntax"


def test_names_starting_with_underscore_are_refused() -> None:
    """Private-looking module names must be rejected by _check_name."""
    result = toolbox.publish("_helper", GOOD, GOOD_TEST.replace("toolbox.adder", "toolbox._helper"))
    assert result.published is False
    assert "underscore" in result.detail


def test_a_test_that_never_imports_the_candidate_tool_is_refused() -> None:
    """A vacuous test file that never imports toolbox.<name> cannot verify the tool."""
    result = toolbox.publish("adder", GOOD, "def test_fake():\n    assert 1 == 1\n")
    assert result.published is False
    assert "must import from toolbox.adder" in result.detail


def test_a_hanging_candidate_test_is_rejected_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A test that exceeds TEST_TIMEOUT_SEC must be rejected with a clear timeout message."""
    import subprocess

    def raise_timeout(*_args: object, **_kwargs: object) -> object:
        raise subprocess.TimeoutExpired(cmd="python", timeout=toolbox.TEST_TIMEOUT_SEC)

    monkeypatch.setattr(toolbox.subprocess, "run", raise_timeout)

    result = toolbox.publish("adder", GOOD, GOOD_TEST)

    assert result.published is False
    assert "did not finish" in result.detail


def test_reference_skips_unimportable_and_functionless_tools(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Hand-edited broken files and modules with no public functions must not
    break reference() or appear as empty entries."""
    # Arrange: publish one good tool, then drop a broken module and a constants-only module.
    toolbox.publish("adder", GOOD, GOOD_TEST)
    directory = toolbox.root()
    (directory / "broken.py").write_text("raise RuntimeError('corrupted')\n", encoding="utf-8")
    (directory / "constants_only.py").write_text(
        "VALUE = 42\ndef _private():\n    pass\n", encoding="utf-8"
    )
    toolbox.forget()

    # Act
    with caplog.at_level("WARNING", logger="biokit.toolbox"):
        listing = toolbox.reference()

    # Assert
    assert "toolbox.adder" in listing
    assert "toolbox.broken" not in listing
    assert "toolbox.constants_only" not in listing
    assert "toolbox entry broken does not import" in caplog.text
