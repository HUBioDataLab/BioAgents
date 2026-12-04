"""Shared pytest configuration.

Only the markers and the flags that gate them. The previous version carried
twenty fixtures for the agent graph, its rate limiter and its tool registry;
nothing it defined outlived the rewrite, and a fixture no test uses is a
fixture that quietly rots.
"""

from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Register the markers the suite uses."""
    config.addinivalue_line("markers", "integration: needs a real container or a real model")
    config.addinivalue_line("markers", "live: calls an external service over the network")
    config.addinivalue_line("markers", "slow: takes long enough to notice")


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


_GATES = (
    ("slow", "--runslow"),
    ("integration", "--runintegration"),
    ("live", "--runlive"),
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
