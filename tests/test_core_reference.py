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
    """It sits in the cacheable prefix of every agent in every run.

    So its size is paid once per cache miss rather than once per turn, and
    the trade is against what not knowing a signature costs: a turn is a
    model call, roughly two thousand output tokens at several times the
    price of a cached input one, plus half a minute of wall clock. At the
    benchmark's model this reference pays for itself if it saves one turn
    in six calls, and listing a client's methods saves one per node.

    A ceiling all the same: a reference that outgrew the library it
    describes would be describing something else.
    """
    assert len(api_reference()) < 32_000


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


class TestAClassListsItsMethods:
    """A constructor alone is not an API.

    The reference told agents that ``UniProt(cache_dir=None)`` exists and
    nothing about ``get_sequence`` or ``binding_positions``, so a node that
    needed them had no way to learn them but to spend a turn on
    ``dir(obj)`` and ``inspect.signature``. The benchmark's retrieval and
    literature nodes each spent exactly that turn, in a prompt that tells
    them not to probe, because probing was the only route to the answer.
    """

    def test_a_clients_methods_are_in_the_text(self) -> None:
        text = build_api_reference()

        assert "UniProt.get_sequence" in text
        assert "PubMed.summaries" in text
        assert "ClinVar.gene" in text

    def test_a_method_carries_its_real_signature(self) -> None:
        text = build_api_reference()

        line = next(line for line in text.splitlines() if "ClinVar.gene(" in line)
        assert "symbol" in line and "max_records" in line

    def test_a_method_carries_its_summary_line(self) -> None:
        text = build_api_reference()
        lines = text.splitlines()
        index = next(i for i, line in enumerate(lines) if "Blast.submit(" in line)

        assert lines[index + 1].strip()

    def test_private_methods_are_left_out(self) -> None:
        assert "._identified" not in build_api_reference()

    def test_inherited_object_methods_are_left_out(self) -> None:
        """__init__ is the class's own signature and is already shown."""
        text = build_api_reference()

        assert ".__init__(" not in text
        assert ".__eq__(" not in text

    def test_a_dataclasss_properties_are_named(self) -> None:
        """`job.expired` reads like an attribute and is computed; an agent
        that cannot see it writes the computation again."""
        text = build_api_reference()

        assert "BlastJob.expired" in text
        assert "BlastJob.stalled" in text
