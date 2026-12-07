"""Tests for the pricing catalogue, cache TTL, OpenRouter fetcher, and litellm lookup.

`bioagents/benchmarks/summarise.py` relies on `bioagents.core.pricing` to report
run costs. Kept under the `test_benchmark_*` prefix to avoid editing
`tests/test_core_pricing.py`.
"""

from __future__ import annotations

import io
import json
import urllib.error
from typing import TYPE_CHECKING, Any

import pytest

from bioagents.core import pricing

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _reset_pricing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep every test isolated from the real cache file and the network."""
    pricing.forget_prices()
    monkeypatch.setattr(pricing, "CACHE_PATH", tmp_path / "openrouter-prices.json")


# -- Price arithmetic boundary -------------------------------------------


def test_cached_tokens_exceeding_prompt_tokens_clamps_fresh_tokens_at_zero() -> None:
    """If a provider ever reports cached_tokens > prompt_tokens, fresh input
    must clamp at zero rather than producing a negative charge."""
    # Arrange
    rate = pricing.Price(input_usd=1e-6, output_usd=2e-6, cached_input_usd=1e-7)

    # Act
    cost = rate.of(prompt_tokens=100, completion_tokens=50, cached_tokens=150)

    # Assert: 0 fresh + 150 cached + 50 output
    assert cost == pytest.approx(150 * 1e-7 + 50 * 2e-6)


# -- litellm lookup ------------------------------------------------------


def test_from_litellm_extracts_input_output_and_cache_rates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """litellm model info with all three numeric fields maps to a Price."""
    # Arrange
    import litellm

    monkeypatch.setattr(
        litellm,
        "get_model_info",
        lambda _model: {
            "input_cost_per_token": 2.5e-6,
            "output_cost_per_token": 1.0e-5,
            "cache_read_input_token_cost": 5.0e-7,
        },
    )

    # Act
    found = pricing._from_litellm("gpt-test")

    # Assert
    assert found == pricing.Price(input_usd=2.5e-6, output_usd=1.0e-5, cached_input_usd=5.0e-7)


def test_from_litellm_falls_back_cached_rate_to_input_when_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When litellm omits cache_read_input_token_cost, cached reads cost input_usd."""
    # Arrange
    import litellm

    monkeypatch.setattr(
        litellm,
        "get_model_info",
        lambda _model: {
            "input_cost_per_token": 3.0e-6,
            "output_cost_per_token": 9.0e-6,
            "cache_read_input_token_cost": None,
        },
    )

    # Act
    found = pricing._from_litellm("gpt-no-cache-rate")

    # Assert
    assert found == pricing.Price(input_usd=3.0e-6, output_usd=9.0e-6, cached_input_usd=3.0e-6)


def test_from_litellm_returns_none_when_rates_are_missing_or_non_numeric(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial litellm entries must return None rather than pretending the model is free."""
    # Arrange
    import litellm

    monkeypatch.setattr(
        litellm,
        "get_model_info",
        lambda _model: {"input_cost_per_token": 1.0e-6, "output_cost_per_token": None},
    )

    # Act / Assert
    assert pricing._from_litellm("gpt-partial") is None

    # Unmapped model raising an exception from litellm also yields None.
    monkeypatch.setattr(
        litellm,
        "get_model_info",
        lambda _model: (_ for _ in ()).throw(Exception("unmapped model")),
    )
    assert pricing._from_litellm("unknown/model") is None


# -- on-disk cache -------------------------------------------------------


def test_read_cache_returns_fresh_dict_and_rejects_expired_corrupt_or_non_dict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Expired, corrupt, or non-object cache files must be ignored so stale
    or malformed prices never enter a benchmark table."""
    # Arrange: fresh cache
    cache_file = tmp_path / "openrouter-prices.json"
    cache_file.write_text(
        json.dumps({"m": {"prompt": "1e-6", "completion": "2e-6"}}), encoding="utf-8"
    )
    mtime = cache_file.stat().st_mtime

    # Act / Assert: inside TTL -> returned
    monkeypatch.setattr(pricing.time, "time", lambda: mtime + pricing.CACHE_TTL_SEC - 10)
    assert pricing._read_cache() == {"m": {"prompt": "1e-6", "completion": "2e-6"}}

    # Act / Assert: strictly past TTL -> expired -> None
    monkeypatch.setattr(pricing.time, "time", lambda: mtime + pricing.CACHE_TTL_SEC + 1)
    assert pricing._read_cache() is None

    # Act / Assert: invalid JSON -> None
    monkeypatch.setattr(pricing.time, "time", lambda: mtime)
    cache_file.write_text("{not-json", encoding="utf-8")
    assert pricing._read_cache() is None

    # Act / Assert: valid JSON list instead of dict -> None
    cache_file.write_text(json.dumps(["not", "a", "dict"]), encoding="utf-8")
    assert pricing._read_cache() is None


# -- OpenRouter fetcher --------------------------------------------------


def test_fetch_openrouter_refuses_non_https_urls(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """urlopen accepts file:// and ftp://; non-https URLs must be blocked
    before urlopen is ever called."""
    # Arrange
    called = False

    def fail_if_called(*_a: Any, **_kw: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("urlopen must not be called for non-https URL")

    monkeypatch.setattr(pricing, "OPENROUTER_MODELS_URL", "file:///etc/passwd")
    monkeypatch.setattr(pricing.urllib.request, "urlopen", fail_if_called)

    # Act
    with caplog.at_level("WARNING", logger="bioagents.core.pricing"):
        result = pricing._fetch_openrouter()

    # Assert
    assert result is None
    assert called is False
    assert "refusing to fetch prices over 'file'" in caplog.text


def test_fetch_openrouter_parses_catalogue_filters_malformed_entries_and_caches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Valid OpenRouter model entries are extracted and persisted to CACHE_PATH;
    entries without an id or dict pricing are skipped."""
    # Arrange
    payload = {
        "data": [
            {"id": "vendor/good", "pricing": {"prompt": "1e-6", "completion": "2e-6"}},
            {"id": "", "pricing": {"prompt": "1e-6", "completion": "2e-6"}},
            {"id": "vendor/no-pricing", "pricing": "free"},
            "not-a-dict",
        ]
    }

    class _FakeResponse(io.BytesIO):
        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *_exc: object) -> None:
            self.close()

    monkeypatch.setattr(
        pricing.urllib.request,
        "urlopen",
        lambda _req, timeout=None: _FakeResponse(json.dumps(payload).encode("utf-8")),
    )

    # Act
    prices = pricing._fetch_openrouter()

    # Assert
    expected = {"vendor/good": {"prompt": "1e-6", "completion": "2e-6"}}
    assert prices == expected
    cache_file = tmp_path / "openrouter-prices.json"
    assert json.loads(cache_file.read_text(encoding="utf-8")) == expected


def test_fetch_openrouter_returns_none_on_network_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Network failures degrade cleanly to unpriced runs instead of crashing."""

    # Arrange
    def raise_url_error(*_a: Any, **_kw: Any) -> Any:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(pricing.urllib.request, "urlopen", raise_url_error)

    # Act
    with caplog.at_level("INFO", logger="bioagents.core.pricing"):
        result = pricing._fetch_openrouter()

    # Assert
    assert result is None
    assert "could not fetch OpenRouter prices" in caplog.text


def test_fetch_openrouter_still_returns_prices_when_cache_write_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An unwritable cache directory makes lookup slower, not wrong."""
    # Arrange: make CACHE_PATH a directory so write_text raises IsADirectoryError (OSError).
    unwritable = tmp_path / "is-a-dir"
    unwritable.mkdir()
    monkeypatch.setattr(pricing, "CACHE_PATH", unwritable)

    payload = {"data": [{"id": "vendor/m", "pricing": {"prompt": "1e-6", "completion": "2e-6"}}]}

    class _FakeResponse(io.BytesIO):
        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *_exc: object) -> None:
            self.close()

    monkeypatch.setattr(
        pricing.urllib.request,
        "urlopen",
        lambda _req, timeout=None: _FakeResponse(json.dumps(payload).encode("utf-8")),
    )

    # Act
    prices = pricing._fetch_openrouter()

    # Assert
    assert prices == {"vendor/m": {"prompt": "1e-6", "completion": "2e-6"}}


# -- catalogue loading, cache-rate fallback, and cost_usd ----------------


def test_openrouter_catalogue_fetches_on_cache_miss_and_handles_bad_cache_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a cache miss, _openrouter_catalogue falls back to _fetch_openrouter;
    an unparseable input_cache_read falls back to the prompt rate instead of
    dropping the model, and cost_usd computes the final dollar figure."""
    # Arrange
    fetch_calls = 0

    def fake_fetch() -> dict[str, dict[str, str]]:
        nonlocal fetch_calls
        fetch_calls += 1
        return {
            "vendor/model-x": {
                "prompt": "0.000001",
                "completion": "0.000004",
                "input_cache_read": "not-a-float",
            }
        }

    monkeypatch.setattr(pricing, "_from_litellm", lambda _m: None)
    monkeypatch.setattr(pricing, "_fetch_openrouter", fake_fetch)

    # Act
    first_cost = pricing.cost_usd("openrouter/vendor/model-x", 1000, 500, cached_tokens=200)
    second_price = pricing.price_for("vendor/model-x")

    # Assert: cached_input_usd fell back to prompt (1e-6), so 1000*1e-6 + 500*4e-6 = 0.003
    assert first_cost == pytest.approx(1000 * 1e-6 + 500 * 4e-6)
    assert second_price == pricing.Price(input_usd=1e-6, output_usd=4e-6, cached_input_usd=1e-6)
    assert fetch_calls == 1, "in-process catalogue should only fetch once"
