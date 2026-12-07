"""Shared pytest configuration.

Only the markers and the flags that gate them. The previous version carried
twenty fixtures for the agent graph, its rate limiter and its tool registry;
nothing it defined outlived the rewrite, and a fixture no test uses is a
fixture that quietly rots.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator


def pytest_configure(config: pytest.Config) -> None:
    """Register the markers the suite uses."""
    config.addinivalue_line("markers", "integration: needs a real container or a real model")
    config.addinivalue_line("markers", "live: calls an external service over the network")
    config.addinivalue_line("markers", "slow: takes long enough to notice")
    config.addinivalue_line(
        "markers",
        "e2e: drives the whole system -- server, scheduler, a real sandbox container, "
        "a browser -- with a scripted model in place of the provider",
    )


def pytest_addoption(parser: pytest.Parser) -> None:
    """Gate the expensive markers behind explicit flags.

    Off by default so a plain `pytest` never reaches the network, starts a
    container or spends money.
    """
    parser.addoption("--runslow", action="store_true", default=False, help="run slow tests")
    parser.addoption(
        "--runintegration",
        action="store_true",
        default=False,
        help="run tests that need a real container or model",
    )
    parser.addoption(
        "--runlive", action="store_true", default=False, help="run tests that hit the network"
    )
    parser.addoption(
        "--rune2e",
        action="store_true",
        default=False,
        help="run the end-to-end tests (needs Docker, the sandbox image and Chromium)",
    )


_GATES = (
    ("slow", "--runslow"),
    ("integration", "--runintegration"),
    ("live", "--runlive"),
    ("e2e", "--rune2e"),
)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip the gated tests unless their flag was given."""
    for marker, flag in _GATES:
        if config.getoption(flag):
            continue
        skip = pytest.mark.skip(reason=f"need {flag} option to run")
        for item in items:
            if marker in item.keywords:
                item.add_marker(skip)


@pytest.fixture(autouse=True)
def _forget_the_hosts_gpu_answer() -> None:
    """Reset the process-wide memo that this host refused a GPU.

    The memo exists so a run does not pay for the same refusal once per
    sandbox. Left standing between tests it is leaked state: the test that
    happens to run after a refusal sees a host with no GPU, whatever it set up.
    """
    from bioagents.sandbox.container import forget_gpu_refusal

    forget_gpu_refusal()


@pytest.fixture(autouse=True)
def _pin_the_tier_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route every tier to its documented default, whatever the machine says.

    Models are read from the environment when they are used, so a developer
    with a filled-in ``.env`` otherwise runs the suite against their own
    configuration -- and tests that name a model assert what that developer
    happens to have bought rather than what the code does. A test that wants
    a different model sets one itself; monkeypatch inside the test wins.
    """
    monkeypatch.setenv("BIOAGENTS_MODEL_STRONG", "gpt-5.1")
    monkeypatch.setenv("BIOAGENTS_MODEL_MID", "gpt-5.1-mini")
    monkeypatch.setenv("BIOAGENTS_MODEL_CHEAP", "gpt-5.1-mini")


@pytest.fixture(autouse=True)
def _isolate_pricing_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[None]:
    """Keep every test offline and independent of ``~/.cache/bioagents``.

    On a developer laptop, ``~/.cache/bioagents/openrouter-prices.json`` masks
    pricing lookups for unmapped models; on a fresh CI runner with no cache,
    ``Usage.add()`` falls through to ``_fetch_openrouter()`` and fails under
    ``--disable-socket``. Pointing ``CACHE_PATH`` at an empty file in its own
    temp directory (separate from ``tmp_path``, which tests expect to be empty)
    makes both environments behave identically while letting pricing tests
    delete or replace the file to exercise cache misses and fetches.
    """
    from bioagents.core import pricing

    cache = tmp_path_factory.mktemp("pricing") / "openrouter-prices.json"
    cache.write_text("{}", encoding="utf-8")
    pricing.forget_prices()
    monkeypatch.setattr(pricing, "CACHE_PATH", cache)
    yield
    pricing.forget_prices()
