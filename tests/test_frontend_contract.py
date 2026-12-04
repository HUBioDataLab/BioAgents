"""Checks on the shipped client that no Python test would otherwise make.

`frontend/static/js/app.js` is not imported by anything on the server, so
nothing here fails when it drifts. These tests parse it as text and pin the
few rules that cost a user something real when they break: a panel that
cannot be closed, a credential field that travels for nothing.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

APP_JS = Path(__file__).resolve().parents[1] / "frontend/static/js/app.js"

#: Every full-screen overlay the client builds. A modal is one of these; the
#: toast rail is the exception, and it says so with `pointer-events-none`.
_OVERLAY = re.compile(r"\.className = '([^']*\bfixed inset-0\b[^']*)'")


@pytest.fixture(scope="module")
def source() -> str:
    return APP_JS.read_text(encoding="utf-8")


def test_every_modal_can_be_closed_with_escape(source: str) -> None:
    """Escape closes `.modal-overlay`, so every modal must carry the class.

    Escape used to name two modals by id. The history, agent-library,
    project-index, tool-registry, sandbox and artifact-preview panels are
    anonymous overlays, so the key did nothing for them and a misplaced click
    left one covering the page with no way out but its close button.
    """
    assert ".modal-overlay" in source, "Escape no longer closes modals by class"
    for overlay in _OVERLAY.findall(source):
        if "pointer-events-none" in overlay:
            continue  # the toast rail: it does not take clicks and is not a modal
        assert "modal-overlay" in overlay, f"overlay Escape cannot close: {overlay}"


def test_the_browser_never_carries_an_api_key(source: str) -> None:
    """The server reads keys from the environment, and has never read these.

    The settings panel used to collect provider keys, keep them in
    localStorage and send them with every query. No server version looked at
    `api_keys`, so the field bought nothing and left credentials somewhere an
    injected script could read them.
    """
    assert "api_keys" not in source
    assert "apiKeyOpenAI" not in source


def test_no_blocking_browser_alert(source: str) -> None:
    """`alert()` is the one panel Escape cannot close, and it blocks the page."""
    assert not re.search(r"(?<![.\w])alert\(", source)
