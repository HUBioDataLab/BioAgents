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
        assert "symbol" in line
        assert "max_records" in line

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


class TestThePlannerIsToldWhatExists:
    """A plan that names a deliverable the library cannot make costs a node.

    The planner is told "do not plan around tool availability", which keeps
    it from under-planning but also leaves it library-blind. Asked to dock
    ChEMBL actives, it made a 3-D SDF a deliverable; `biokit.dock` builds a
    conformer from SMILES in one call, so the agent spent eight of its
    eleven cells fetching and repairing ChEMBL SDF records it did not need.

    One line per module, not a signature list: what exists is the planner's
    business, how to call it is the executor's.
    """

    def test_every_module_appears_once(self) -> None:
        from bioagents.core.reference import capability_digest

        digest = capability_digest()

        for module in REFERENCED_MODULES:
            assert digest.count(module) == 1, module

    def test_each_line_says_what_the_module_is_for(self) -> None:
        from bioagents.core.reference import capability_digest

        for line in capability_digest().splitlines():
            if not line.startswith("  biokit."):
                continue
            _, _, summary = line.partition(" -- ")
            assert len(summary.strip()) > 20, line

    def test_it_stays_an_index_rather_than_a_second_reference(self) -> None:
        from bioagents.core.reference import api_reference, capability_digest

        assert len(capability_digest()) < len(api_reference()) / 8

    def test_the_planner_prompt_carries_it(self) -> None:
        from bioagents.core.planner import PLANNER_SYSTEM
        from bioagents.core.reference import capability_digest

        assert capability_digest() in PLANNER_SYSTEM

    def test_docking_says_it_starts_from_smiles(self) -> None:
        """The exact fact whose absence cost the benchmark eight cells."""
        from bioagents.core.reference import capability_digest

        line = next(ln for ln in capability_digest().splitlines() if "biokit.dock" in ln)
        assert "SMILES" in line


class TestReferenceGenerationEdgeCases:
    """Edge cases in introspecting modules and regenerating the checked-in file."""

    def test_unannotated_property_omits_return_arrow(self) -> None:
        from bioagents.core.reference import _members

        # Arrange — a class with a property whose getter has no return annotation.
        class Sample:
            @property
            def plain(self):
                """An unannotated property."""
                return 1

        # Act
        lines = _members(Sample, "Sample")

        # Assert
        assert lines[0] == "    Sample.plain  (property)"
        assert lines[1] == "        An unannotated property."

    def test_non_callable_module_attribute_does_not_truncate_later_entries(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A constant or instance defined in a module sorts alphabetically; skipping
        # it must not stop the loop from documenting later functions.
        import types

        from bioagents.core import reference

        # Arrange
        fake_module = types.ModuleType("biokit._fake_mod")

        class _Marker:
            pass

        marker = _Marker()
        marker.__module__ = "biokit._fake_mod"

        def zebra_func(x: int) -> int:
            """Runs after the non-callable attribute."""
            return x

        zebra_func.__module__ = "biokit._fake_mod"
        fake_module.aaa_marker = marker  # type: ignore[attr-defined]  # test double
        fake_module.zebra_func = zebra_func  # type: ignore[attr-defined]  # test double

        monkeypatch.setattr(reference.importlib, "import_module", lambda name: fake_module)

        # Act
        lines = reference._entries("biokit._fake_mod")

        # Assert
        assert any("biokit._fake_mod.zebra_func(" in ln for ln in lines)

    def test_main_writes_the_reference_and_reports_byte_count(
        self,
        tmp_path: pytest.TempPathFactory,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from pathlib import Path

        from bioagents.core import reference

        # Arrange
        out_path = Path(str(tmp_path)) / "biokit_api.txt"
        monkeypatch.setattr(reference, "REFERENCE_PATH", out_path)
        monkeypatch.setattr(reference, "build_api_reference", lambda: "header\nbody\n")

        # Act
        rc = reference.main()

        # Assert
        assert rc == 0
        assert out_path.read_text(encoding="utf-8") == "header\nbody\n"
        captured = capsys.readouterr().out
        assert f"wrote {out_path} ({len('header\nbody\n'):,} bytes)" in captured


def test_crossbar_is_registered_in_reference_and_digest() -> None:
    """Explicit assertion so mutmut cannot survive removing biokit.data.crossbar."""
    from bioagents.core.reference import capability_digest

    assert "biokit.data.crossbar" in REFERENCED_MODULES
    assert "biokit.data.crossbar.Crossbar(" in api_reference()
    assert "biokit.data.crossbar" in capability_digest()
