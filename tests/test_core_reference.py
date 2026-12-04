"""The biokit API the agent is shown must be the API that exists."""

from __future__ import annotations

import pytest

from bioagents.core.reference import (
    REFERENCED_MODULES,
    api_reference,
    build_api_reference,
)


def test_the_checked_in_reference_matches_the_live_library() -> None:
    """Regenerate with `python -m bioagents.core.reference` when this fails.

    A stale reference is worse than none: the agent trusts it, calls a
    signature that no longer exists, and spends a whole cell finding out.
    """
    assert api_reference() == build_api_reference()


def test_every_module_the_prompt_advertises_is_covered() -> None:
    text = api_reference()

    for module in REFERENCED_MODULES:
        assert module in text, module


def test_the_reference_carries_real_signatures() -> None:
    text = api_reference()

    # Named because it is the one the benchmark got wrong, at a cost of one
    # 25,000-token cell.
    assert "biokit.chem.scaffold_split(" in text
    assert "train_fraction" in text


def test_private_names_are_left_out() -> None:
    assert "._" not in api_reference()


def test_a_summary_line_follows_each_signature() -> None:
    lines = api_reference().splitlines()
    signatures = [i for i, line in enumerate(lines) if line.startswith("biokit.")]

    assert signatures, "no entries at all"
    documented = [i for i in signatures if i + 1 < len(lines) and lines[i + 1].startswith("    ")]
    assert len(documented) / len(signatures) > 0.9


def test_the_reference_is_small_enough_to_prefix_every_prompt() -> None:
    # It sits in the cacheable prefix of every agent in every run, so its size
    # is paid once per cache miss rather than once per turn — but a reference
    # that outgrew the task it describes would still be a bad trade.
    assert len(api_reference()) < 20_000


def test_building_it_twice_gives_the_same_text() -> None:
    assert build_api_reference() == build_api_reference()


def test_a_missing_file_is_an_error_not_an_empty_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    from bioagents.core import reference

    monkeypatch.setattr(reference, "REFERENCE_PATH", Path("/nonexistent/api.txt"))
    reference.api_reference.cache_clear()

    with pytest.raises(FileNotFoundError):
        reference.api_reference()

    reference.api_reference.cache_clear()


def test_the_agent_prompt_carries_the_reference() -> None:
    from bioagents.core.agent import SYSTEM_PROMPT

    assert "biokit.chem.scaffold_split(" in SYSTEM_PROMPT


def test_the_reference_comes_after_the_rules_so_the_prefix_stays_stable() -> None:
    from bioagents.core.agent import SYSTEM_PROMPT

    assert SYSTEM_PROMPT.index("Rules:") < SYSTEM_PROMPT.index("biokit.chem.scaffold_split(")
