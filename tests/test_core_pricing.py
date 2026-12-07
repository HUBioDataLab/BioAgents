"""Tests for run pricing.

What matters here is not arithmetic but refusal: a model nobody will price
must come back as unpriced, because a zero in this path becomes a number in
a benchmark table that nobody can stand behind.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from bioagents.core import pricing
from bioagents.core.llm import Reply, Usage

if TYPE_CHECKING:
    from pathlib import Path

FLASH = pricing.Price(input_usd=1.5e-07, output_usd=5e-07, cached_input_usd=3e-08)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No test here may reach OpenRouter; each supplies its own catalogue."""
    pricing.forget_prices()
    monkeypatch.setattr(pricing, "CACHE_PATH", tmp_path / "prices.json")
    monkeypatch.setattr(pricing, "_fetch_openrouter", lambda: None)


# -- the arithmetic that is easy to get wrong ---------------------------


def test_cached_input_is_not_billed_twice() -> None:
    """Providers report cached tokens as a subset of the input, not beside it.

    Adding them as a separate line charges the cached tokens at both rates
    and overstates every cached run.
    """
    priced = FLASH.of(prompt_tokens=1000, completion_tokens=0, cached_tokens=800)
    assert priced == pytest.approx(200 * 1.5e-07 + 800 * 3e-08)


def test_output_is_priced_at_its_own_rate() -> None:
    # Output costs several times input; a single per-token rate understates
    # exactly the runs this project is trying to make cheaper.
    assert FLASH.of(0, 1000) == pytest.approx(1000 * 5e-07)
    assert FLASH.of(1000, 0) == pytest.approx(1000 * 1.5e-07)


def test_more_cache_is_never_more_expensive() -> None:
    cold = FLASH.of(10_000, 1_000, cached_tokens=0)
    warm = FLASH.of(10_000, 1_000, cached_tokens=9_000)
    assert warm < cold


# -- where prices come from ---------------------------------------------


def test_litellm_prices_a_model_it_knows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        pricing,
        "_from_litellm",
        lambda model: pricing.Price(1e-06, 2e-06) if model == "gpt-known" else None,
    )
    assert pricing.price_for("gpt-known") == pricing.Price(1e-06, 2e-06)


class _FakeLitellm:
    """Stands in for the litellm module's price table."""

    def __init__(self, info: dict[str, object]) -> None:
        self.info = info

    def get_model_info(self, model: str) -> dict[str, object]:
        return self.info


def test_a_litellm_entry_priced_at_zero_is_unpriced_not_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """litellm lists some paid models at 0/0 when it has no rate for them.

    Upgrading litellm turned glm-5.3-flash into such an entry, and every run on
    it was billed at $0.00 -- a measured-looking number that was a gap in a
    table. Zero on both sides means "not known", so the lookup must move on.
    """
    # Arrange
    import sys

    monkeypatch.setitem(
        sys.modules,
        "litellm",
        _FakeLitellm({"input_cost_per_token": 0, "output_cost_per_token": 0}),
    )

    # Act / Assert
    assert pricing._from_litellm("openrouter/z-ai/glm-5.3-flash") is None


def test_a_model_published_as_free_stays_free(monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenRouter's ``:free`` variants really do cost nothing."""
    # Arrange
    import sys

    monkeypatch.setitem(
        sys.modules,
        "litellm",
        _FakeLitellm({"input_cost_per_token": 0, "output_cost_per_token": 0}),
    )

    # Act
    price = pricing._from_litellm("openrouter/some/model:free")

    # Assert
    assert price == pricing.Price(input_usd=0.0, output_usd=0.0, cached_input_usd=0.0)


def test_openrouter_prices_what_litellm_has_not_mapped(monkeypatch: pytest.MonkeyPatch) -> None:
    # The project's own default model is in exactly this position.
    monkeypatch.setattr(pricing, "_from_litellm", lambda model: None)
    monkeypatch.setattr(
        pricing,
        "_read_cache",
        lambda: {"z-ai/glm-5.3-flash": {"prompt": "0.00000015", "completion": "0.0000005"}},
    )
    price = pricing.price_for("openrouter/z-ai/glm-5.3-flash")
    assert price is not None
    assert price.input_usd == pytest.approx(1.5e-07)


def test_a_catalogue_entry_without_a_cache_rate_falls_back_to_the_input_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pricing, "_from_litellm", lambda model: None)
    monkeypatch.setattr(
        pricing, "_read_cache", lambda: {"m": {"prompt": "0.000001", "completion": "0.000002"}}
    )
    price = pricing.price_for("m")
    assert price is not None
    assert price.cached_input_usd == price.input_usd


def test_an_unpriceable_model_is_none_not_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pricing, "_from_litellm", lambda model: None)
    monkeypatch.setattr(pricing, "_read_cache", dict)
    assert pricing.price_for("something/private") is None
    assert pricing.cost_usd("something/private", 1000, 1000) is None


def test_a_broken_catalogue_entry_is_skipped_not_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pricing, "_from_litellm", lambda model: None)
    monkeypatch.setattr(
        pricing,
        "_read_cache",
        lambda: {"bad": {"prompt": "free"}, "good": {"prompt": "1e-06", "completion": "2e-06"}},
    )
    assert pricing.price_for("bad") is None
    assert pricing.price_for("good") is not None


# -- what a run reports --------------------------------------------------


def test_a_run_adds_up_what_its_calls_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("bioagents.core.llm.cost_usd", lambda *a, **k: 0.01)
    usage = Usage()
    for _ in range(3):
        usage.add(Reply(text="", model="m", prompt_tokens=10, completion_tokens=5))
    assert usage.cost_usd == pytest.approx(0.03)
    assert usage.unpriced_calls == 0
    assert "$0.0300" in usage.summary()


def test_an_unpriced_call_is_counted_and_declared(monkeypatch: pytest.MonkeyPatch) -> None:
    """The summary must not read like a complete price when it is a floor."""
    monkeypatch.setattr("bioagents.core.llm.cost_usd", lambda *a, **k: None)
    usage = Usage()
    usage.add(Reply(text="", model="private", prompt_tokens=10, completion_tokens=5))
    assert usage.cost_usd == 0.0
    assert usage.unpriced_calls == 1
    assert "unpriced" in usage.summary()
