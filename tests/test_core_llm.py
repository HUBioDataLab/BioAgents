"""Tests for model-tier routing.

The models a run uses are configuration, and configuration arrives from
``.env`` at the entry point -- which is after this module is first
imported. Anything resolved at import time therefore cannot see it.
"""

from __future__ import annotations

import pytest

from bioagents.core.llm import LitellmChat, model_for, reasoning_options, tier_models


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


class TestReasoningEffortIsCappableFromTheEnvironment:
    """Reasoning is where this system's output budget actually goes.

    Measured on the benchmark's own model: a 66-token prompt returned
    24,842 completion tokens of which 23,344 -- 94% -- were reasoning the
    caller never sees. Across every recorded run, code is 3.5% to 20% of
    output tokens. The provider refuses to turn reasoning off entirely
    ("Reasoning is mandatory"), but it accepts an effort setting, and at
    `low` the same prompt cost 313 tokens instead of 2,355.

    Whether cheaper reasoning is *worse* reasoning is an open question, so
    this is opt-in and off by default: setting nothing must send nothing,
    leaving the request byte-identical to what it is today.
    """

    def test_nothing_is_sent_when_the_variable_is_unset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("BIOAGENTS_REASONING_EFFORT", raising=False)

        assert reasoning_options() == {}

    def test_an_empty_variable_is_an_unset_variable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Exported empty by a shell that meant to unset it.
        monkeypatch.setenv("BIOAGENTS_REASONING_EFFORT", "")

        assert reasoning_options() == {}

    def test_an_effort_is_passed_as_the_provider_expects(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BIOAGENTS_REASONING_EFFORT", "low")

        assert reasoning_options() == {"extra_body": {"reasoning": {"effort": "low"}}}

    def test_case_and_spacing_do_not_matter(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BIOAGENTS_REASONING_EFFORT", "  HIGH ")

        assert reasoning_options() == {"extra_body": {"reasoning": {"effort": "high"}}}

    def test_an_unknown_effort_is_refused_rather_than_sent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Sending a value the provider rejects would fail every call in the
        # run, a long way from the line that set it.
        monkeypatch.setenv("BIOAGENTS_REASONING_EFFORT", "none")

        with pytest.raises(ValueError, match="BIOAGENTS_REASONING_EFFORT"):
            reasoning_options()

    def test_the_client_picks_it_up(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BIOAGENTS_REASONING_EFFORT", "low")

        assert LitellmChat().extra == {"extra_body": {"reasoning": {"effort": "low"}}}

    def test_an_explicit_extra_still_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BIOAGENTS_REASONING_EFFORT", "low")

        chat = LitellmChat(extra={"extra_body": {"reasoning": {"max_tokens": 500}}})

        assert chat.extra == {"extra_body": {"reasoning": {"max_tokens": 500}}}
