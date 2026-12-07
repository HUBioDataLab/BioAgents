"""Tests for model-tier routing.

The models a run uses are configuration, and configuration arrives from
``.env`` at the entry point -- which is after this module is first
imported. Anything resolved at import time therefore cannot see it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from bioagents.core.llm import (
    DEFAULT_TIMEOUT_SEC,
    LitellmChat,
    Message,
    Reply,
    Usage,
    model_for,
    reasoning_options,
    tier_models,
)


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

        with pytest.raises(ValueError, match=r"BIOAGENTS_REASONING_EFFORT.*high, low, medium"):
            reasoning_options()

    def test_the_client_picks_it_up(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BIOAGENTS_REASONING_EFFORT", "low")

        assert LitellmChat().extra == {"extra_body": {"reasoning": {"effort": "low"}}}

    def test_an_explicit_extra_still_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BIOAGENTS_REASONING_EFFORT", "low")

        chat = LitellmChat(extra={"extra_body": {"reasoning": {"max_tokens": 500}}})

        assert chat.extra == {"extra_body": {"reasoning": {"max_tokens": 500}}}


class TestMessageUsageAndLitellmChat:
    """Direct tests for Message serialization, Usage accounting, and LitellmChat."""

    def test_message_as_dict_uses_provider_keys(self) -> None:
        msg = Message(role="user", content="hello")
        assert msg.as_dict() == {"role": "user", "content": "hello"}

    def test_usage_add_passes_all_token_counts_and_accumulates_totals(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Arrange — capture exact arguments forwarded to cost_usd.
        calls: list[tuple[str, int, int, int]] = []

        def fake_cost(
            model: str, prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0
        ) -> float | None:
            calls.append((model, prompt_tokens, completion_tokens, cached_tokens))
            return None if model == "unpriced" else 0.01

        monkeypatch.setattr("bioagents.core.llm.cost_usd", fake_cost)
        usage = Usage()

        # Act
        usage.add(
            Reply(
                text="a",
                model="m1",
                prompt_tokens=100,
                completion_tokens=40,
                cached_tokens=60,
                elapsed_sec=1.5,
            )
        )
        usage.add(
            Reply(
                text="b",
                model="m1",
                prompt_tokens=50,
                completion_tokens=10,
                cached_tokens=20,
                elapsed_sec=0.5,
            )
        )
        usage.add(Reply(text="c", model="unpriced", prompt_tokens=10, completion_tokens=5))
        usage.add(Reply(text="d", model="unpriced", prompt_tokens=10, completion_tokens=5))

        # Assert
        assert calls == [
            ("m1", 100, 40, 60),
            ("m1", 50, 10, 20),
            ("unpriced", 10, 5, 0),
            ("unpriced", 10, 5, 0),
        ]
        assert usage.cached_tokens == 80
        assert usage.by_model == {"m1": 200, "unpriced": 30}
        assert usage.unpriced_calls == 2
        assert usage.cost_usd == pytest.approx(0.02)

    def test_usage_breakdown_handles_subsecond_and_zero_wall_clock(self) -> None:
        # Sub-second wall_sec (0 < wall_sec < 1) verifies `wall_sec > 0` rather
        # than `wall_sec > 1` and division rather than multiplication.
        usage = Usage(model_sec=0.25, sandbox_sec=0.1)

        sub = usage.breakdown(0.5)
        assert sub["model_share"] == pytest.approx(0.5)
        assert sub["sandbox_share"] == pytest.approx(0.2)
        assert sub["other_sec"] == pytest.approx(0.15)

        zero = usage.breakdown(0.0)
        assert zero["model_share"] == 0.0
        assert zero["sandbox_share"] == 0.0
        assert zero["other_sec"] == 0.0

    def test_usage_summary_formatting_with_zero_tokens_and_fully_priced_calls(self) -> None:
        # Zero prompt_tokens omits the cached percentage clause; zero unpriced_calls
        # omits the "+ (N calls unpriced)" suffix.
        empty = Usage()
        assert (
            empty.summary()
            == "0 calls, 0 tokens (0 in / 0 out), $0.0000, 0.0s model / 0.0s sandbox"
        )

        priced = Usage(
            calls=1,
            prompt_tokens=100,
            completion_tokens=20,
            cached_tokens=50,
            cost_usd=0.0123,
            model_sec=1.2,
            sandbox_sec=0.3,
        )
        assert (
            priced.summary()
            == "1 calls, 120 tokens (100 in / 20 out, 50 cached (50%)), $0.0123, 1.2s model / 0.3s sandbox"
        )

    def test_litellm_chat_forwards_arguments_and_parses_usage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm

        # Arrange
        captured: dict[str, object] = {}

        def fake_completion(**kwargs: object) -> object:
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))],
                usage=SimpleNamespace(
                    prompt_tokens=120,
                    completion_tokens=30,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=80),
                ),
            )

        ticks = iter([10.0, 12.25])
        monkeypatch.setattr(litellm, "completion", fake_completion)
        monkeypatch.setattr("bioagents.core.llm.time.monotonic", lambda: next(ticks))

        chat = LitellmChat(api_base="https://proxy.example/v1", extra={"temperature": 0.0})

        # Act
        reply = chat(
            [Message("system", "sys"), Message("user", "hi")],
            model="gpt-test",
            timeout=42.0,
        )

        # Assert
        assert captured == {
            "model": "gpt-test",
            "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            "timeout": 42.0,
            "api_base": "https://proxy.example/v1",
            "temperature": 0.0,
        }
        assert reply == Reply(
            text="answer",
            model="gpt-test",
            prompt_tokens=120,
            completion_tokens=30,
            cached_tokens=80,
            elapsed_sec=pytest.approx(2.25),
        )

    def test_litellm_chat_handles_missing_usage_and_none_content(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm

        # Arrange — provider returns None content and omits usage altogether.
        captured: dict[str, object] = {}

        def fake_completion(**kwargs: object) -> object:
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=None))],
            )

        monkeypatch.setattr(litellm, "completion", fake_completion)
        monkeypatch.delenv("BIOAGENTS_REASONING_EFFORT", raising=False)

        chat = LitellmChat()

        # Act
        reply = chat([Message("user", "ping")], model="gpt-test")

        # Assert
        assert captured["timeout"] == DEFAULT_TIMEOUT_SEC
        assert captured["api_base"] is None
        assert reply.text == ""
        assert reply.prompt_tokens == 0
        assert reply.completion_tokens == 0
        assert reply.cached_tokens == 0

    def test_litellm_chat_handles_none_token_fields(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import litellm

        # Providers occasionally return explicit None for individual usage counters.
        monkeypatch.setattr(
            litellm,
            "completion",
            lambda **kwargs: SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
                usage=SimpleNamespace(
                    prompt_tokens=None,
                    completion_tokens=None,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=None),
                ),
            ),
        )
        monkeypatch.delenv("BIOAGENTS_REASONING_EFFORT", raising=False)

        reply = LitellmChat()([Message("user", "ping")], model="gpt-test")

        assert reply.text == "ok"
        assert reply.prompt_tokens == 0
        assert reply.completion_tokens == 0
        assert reply.cached_tokens == 0
