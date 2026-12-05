"""Tests for model-tier routing.

The models a run uses are configuration, and configuration arrives from
``.env`` at the entry point -- which is after this module is first
imported. Anything resolved at import time therefore cannot see it.
"""

from __future__ import annotations

import pytest

from bioagents.core.llm import model_for, tier_models


class TestTierModelsFollowTheEnvironment:
    """Models must be read when they are used, not when the module loads.

    A table built at import froze the built-in defaults, so a filled-in
    ``.env`` was ignored in silence and the run went to a provider the user
    had never configured: a benchmark re-run died on an OpenAI 401 with a
    working OpenRouter key sitting in the file.
    """

    def test_a_variable_set_after_import_is_honoured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BIOAGENTS_MODEL_STRONG", "openrouter/set/afterwards")
        assert model_for("execute") == "openrouter/set/afterwards"

    def test_each_tier_reads_its_own_variable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BIOAGENTS_MODEL_STRONG", "strong")
        monkeypatch.setenv("BIOAGENTS_MODEL_MID", "mid")
        monkeypatch.setenv("BIOAGENTS_MODEL_CHEAP", "cheap")

        assert model_for("plan") == "strong"
        assert model_for("execute") == "strong"
        assert model_for("report") == "mid"
        assert model_for("retrieve") == "cheap"
        assert model_for("assure") == "cheap"

    def test_an_empty_setting_falls_back_to_the_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A variable exported as "" is an unset variable, not a model name."""
        monkeypatch.setenv("BIOAGENTS_MODEL_STRONG", "")
        assert model_for("execute") != ""

    def test_an_unknown_tier_is_an_error(self) -> None:
        with pytest.raises(KeyError):
            model_for("no-such-tier")

    def test_the_tier_table_reflects_the_current_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The admin UI reads this to show what a run will actually use."""
        monkeypatch.setenv("BIOAGENTS_MODEL_STRONG", "openrouter/shown/in-the-ui")
        assert tier_models()["execute"] == "openrouter/shown/in-the-ui"

    def test_every_tier_is_present(self) -> None:
        assert set(tier_models()) == {"plan", "execute", "report", "retrieve", "assure"}
