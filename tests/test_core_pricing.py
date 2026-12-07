"""Tests for run pricing.

What matters here is not arithmetic but refusal: a model nobody will price
must come back as unpriced, because a zero in this path becomes a number in
a benchmark table that nobody can stand behind.
"""

from __future__ import annotations

import io
import json
import logging
import os
import time
import urllib.error
from typing import TYPE_CHECKING

import pytest

from bioagents.core import pricing
from bioagents.core.llm import Reply, Usage

if TYPE_CHECKING:
    from pathlib import Path

FLASH = pricing.Price(input_usd=1.5e-07, output_usd=5e-07, cached_input_usd=3e-08)
_REAL_FETCH_OPENROUTER = pricing._fetch_openrouter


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


# -- edge cases & real pricing backends (offline) ------------------------


def test_cached_tokens_exceeding_prompt_tokens_never_produce_negative_fresh_cost() -> None:
    # Clamping fresh tokens at zero prevents a malformed provider report from
    # subtracting money from the total.
    assert FLASH.of(prompt_tokens=100, completion_tokens=0, cached_tokens=200) == pytest.approx(
        200 * 3e-08
    )


def test_cost_usd_computes_priced_model_with_cached_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pricing, "_from_litellm", lambda model: FLASH)
    cost = pricing.cost_usd("m", prompt_tokens=1000, completion_tokens=500, cached_tokens=400)
    assert cost == pytest.approx(600 * 1.5e-07 + 400 * 3e-08 + 500 * 5e-07)
    # Default cached_tokens is 0, so omitting it bills all prompt tokens as fresh.
    assert pricing.cost_usd("m", prompt_tokens=1000, completion_tokens=500) == pytest.approx(
        1000 * 1.5e-07 + 500 * 5e-07
    )


class TestLitellmPricingLookup:
    def test_reads_input_output_and_cache_rates(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import litellm

        seen: list[str] = []

        def fake_info(model: str) -> dict[str, object]:
            seen.append(model)
            return {
                "input_cost_per_token": 1e-06,
                "output_cost_per_token": 4e-06,
                "cache_read_input_token_cost": 2.5e-07,
            }

        monkeypatch.setattr(litellm, "get_model_info", fake_info)

        price = pricing.price_for("gpt-5.1")

        assert seen == ["gpt-5.1"]
        assert price == pricing.Price(input_usd=1e-06, output_usd=4e-06, cached_input_usd=2.5e-07)

    def test_falls_back_to_input_rate_when_cache_rate_absent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm

        monkeypatch.setattr(
            litellm,
            "get_model_info",
            lambda model: {"input_cost_per_token": 2e-06, "output_cost_per_token": 6e-06},
        )

        price = pricing.price_for("gpt-no-cache")

        assert price == pricing.Price(input_usd=2e-06, output_usd=6e-06, cached_input_usd=2e-06)

    @pytest.mark.parametrize(
        "payload",
        [
            {"input_cost_per_token": None, "output_cost_per_token": 2e-06},
            {"input_cost_per_token": 1e-06, "output_cost_per_token": None},
            {"input_cost_per_token": "free", "output_cost_per_token": 2e-06},
            {},
        ],
    )
    def test_non_numeric_rates_are_treated_as_unpriced(
        self, monkeypatch: pytest.MonkeyPatch, payload: dict[str, object]
    ) -> None:
        import litellm

        monkeypatch.setattr(litellm, "get_model_info", lambda model: payload)
        assert pricing.price_for("broken-model") is None

    def test_litellm_exception_falls_through_to_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import litellm

        def boom(model: str) -> dict[str, object]:
            raise RuntimeError("unknown model")

        monkeypatch.setattr(litellm, "get_model_info", boom)
        assert pricing.price_for("totally-unknown") is None


class TestOpenRouterCacheAndFetch:
    def test_reads_valid_disk_cache_and_memoizes_in_memory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Arrange
        cache_file = tmp_path / "prices.json"
        cache_file.write_text(
            json.dumps(
                {
                    "z-ai/glm": {
                        "prompt": "0.000001",
                        "completion": "0.000003",
                        "input_cache_read": "0.0000002",
                    },
                    "z-ai/bad-cache": {
                        "prompt": "0.000002",
                        "completion": "0.000004",
                        "input_cache_read": "not-a-float",
                    },
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(pricing, "CACHE_PATH", cache_file)
        monkeypatch.setattr(pricing, "_from_litellm", lambda model: None)

        # Act
        price = pricing.price_for("openrouter/z-ai/glm")
        bad_cache_price = pricing.price_for("z-ai/bad-cache")
        # Remove file on disk — second lookup must come from the in-memory catalogue.
        cache_file.unlink()
        cached_again = pricing.price_for("z-ai/glm")

        # Assert
        assert price == pricing.Price(input_usd=1e-06, output_usd=3e-06, cached_input_usd=2e-07)
        assert bad_cache_price == pricing.Price(
            input_usd=2e-06, output_usd=4e-06, cached_input_usd=2e-06
        )
        assert cached_again == price

    def test_expired_disk_cache_is_ignored(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Arrange — write cache and backdate mtime past CACHE_TTL_SEC.
        cache_file = tmp_path / "prices.json"
        cache_file.write_text(
            json.dumps({"m": {"prompt": "1e-6", "completion": "2e-6"}}), encoding="utf-8"
        )
        stale_time = time.time() - pricing.CACHE_TTL_SEC - 10
        os.utime(cache_file, (stale_time, stale_time))
        monkeypatch.setattr(pricing, "CACHE_PATH", cache_file)
        monkeypatch.setattr(pricing, "_from_litellm", lambda model: None)

        # Act / Assert — expired cache triggers fetch (which returns None here).
        assert pricing.price_for("m") is None

    def test_cache_at_exact_ttl_boundary_is_still_valid(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache_file = tmp_path / "prices.json"
        cache_file.write_text(
            json.dumps({"m": {"prompt": "1e-6", "completion": "2e-6"}}), encoding="utf-8"
        )
        now = 1_700_000_000.0
        boundary_mtime = now - pricing.CACHE_TTL_SEC
        os.utime(cache_file, (boundary_mtime, boundary_mtime))
        monkeypatch.setattr(pricing, "CACHE_PATH", cache_file)
        monkeypatch.setattr(pricing.time, "time", lambda: now)

        assert pricing._read_cache() == {"m": {"prompt": "1e-6", "completion": "2e-6"}}

    def test_non_dict_or_corrupt_disk_cache_is_ignored(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache_file = tmp_path / "prices.json"
        monkeypatch.setattr(pricing, "CACHE_PATH", cache_file)
        monkeypatch.setattr(pricing, "_from_litellm", lambda model: None)

        cache_file.write_text("[1, 2, 3]", encoding="utf-8")
        assert pricing._read_cache() is None

        cache_file.write_text("{not json", encoding="utf-8")
        assert pricing._read_cache() is None

    def test_fetch_refuses_non_https_urls(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        # urlopen will happily open file:// and ftp://; the scheme guard must stop it.
        monkeypatch.setattr(pricing, "OPENROUTER_MODELS_URL", "file:///etc/passwd")
        called: list[object] = []
        monkeypatch.setattr(pricing.urllib.request, "urlopen", lambda *a, **k: called.append(a))

        with caplog.at_level(logging.WARNING, logger="bioagents.core.pricing"):
            result = _REAL_FETCH_OPENROUTER()

        assert result is None
        assert called == []
        assert any("refusing to fetch prices over 'file'" in msg for msg in caplog.messages)

    def test_fetch_parses_catalogue_writes_cache_and_skips_malformed_entries(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Arrange — multi-level missing parent ensures parents=True is required,
        # and a second write into the now-existing parent checks exist_ok=True.
        cache_file = tmp_path / "deep" / "nested" / "prices.json"
        monkeypatch.setattr(pricing, "CACHE_PATH", cache_file)
        captured: dict[str, object] = {}

        payload = {
            "data": [
                {"id": "good/model", "pricing": {"prompt": "1e-6", "completion": "2e-6"}},
                {"id": "", "pricing": {"prompt": "1e-6", "completion": "2e-6"}},
                {"id": "no-pricing", "pricing": "bad"},
                "not-a-dict",
            ]
        }

        class _FakeResponse(io.BytesIO):
            def __enter__(self) -> _FakeResponse:
                return self

            def __exit__(self, *args: object) -> None:
                self.close()

        def fake_urlopen(req: object, *, timeout: float) -> _FakeResponse:
            captured["url"] = getattr(req, "full_url", None)
            captured["accept"] = req.get_header("Accept")  # type: ignore[attr-defined]  # test double
            captured["timeout"] = timeout
            return _FakeResponse(json.dumps(payload).encode("utf-8"))

        monkeypatch.setattr(pricing.urllib.request, "urlopen", fake_urlopen)

        # Act
        result = _REAL_FETCH_OPENROUTER()

        # Assert
        assert captured == {
            "url": pricing.OPENROUTER_MODELS_URL,
            "accept": "application/json",
            "timeout": pricing.FETCH_TIMEOUT_SEC,
        }
        assert result == {"good/model": {"prompt": "1e-6", "completion": "2e-6"}}
        assert json.loads(cache_file.read_text(encoding="utf-8")) == result
        # Second fetch into an already-existing parent directory must still
        # overwrite the cache on disk (verifies exist_ok=True).
        payload["data"] = [
            {"id": "updated/model", "pricing": {"prompt": "3e-6", "completion": "4e-6"}}
        ]
        updated = _REAL_FETCH_OPENROUTER()
        assert updated == {"updated/model": {"prompt": "3e-6", "completion": "4e-6"}}
        assert json.loads(cache_file.read_text(encoding="utf-8")) == updated

    def test_fetch_handles_response_without_data_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache_file = tmp_path / "prices.json"
        monkeypatch.setattr(pricing, "CACHE_PATH", cache_file)

        class _FakeResponse(io.BytesIO):
            def __enter__(self) -> _FakeResponse:
                return self

            def __exit__(self, *args: object) -> None:
                self.close()

        monkeypatch.setattr(
            pricing.urllib.request,
            "urlopen",
            lambda req, *, timeout: _FakeResponse(b"{}"),
        )

        assert _REAL_FETCH_OPENROUTER() == {}

    def test_fetch_handles_network_error_gracefully(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        def fail(req: object, *, timeout: float) -> object:
            raise urllib.error.URLError("offline")

        monkeypatch.setattr(pricing.urllib.request, "urlopen", fail)

        with caplog.at_level(logging.INFO, logger="bioagents.core.pricing"):
            result = _REAL_FETCH_OPENROUTER()

        assert result is None
        assert any(
            "could not fetch OpenRouter prices" in msg and "offline" in msg
            for msg in caplog.messages
        )

    def test_fetch_still_returns_prices_when_cache_write_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A directory at CACHE_PATH causes write_text to raise OSError/IsADirectoryError.
        cache_dir = tmp_path / "as_dir"
        cache_dir.mkdir()
        monkeypatch.setattr(pricing, "CACHE_PATH", cache_dir)

        class _FakeResponse(io.BytesIO):
            def __enter__(self) -> _FakeResponse:
                return self

            def __exit__(self, *args: object) -> None:
                self.close()

        payload = {"data": [{"id": "m/1", "pricing": {"prompt": "1e-6", "completion": "2e-6"}}]}
        monkeypatch.setattr(
            pricing.urllib.request,
            "urlopen",
            lambda req, *, timeout: _FakeResponse(json.dumps(payload).encode("utf-8")),
        )

        assert _REAL_FETCH_OPENROUTER() == {"m/1": {"prompt": "1e-6", "completion": "2e-6"}}
