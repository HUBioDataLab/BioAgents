"""Checks on the shipped client that no Python test would otherwise make.

`frontend/static/js/app.js` is not imported by anything on the server, so
nothing here fails when it drifts. These tests parse it as text and pin the
few rules that cost a user something real when they break: a panel that
cannot be closed, a credential field that travels for nothing.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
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


# -- stylesheets --------------------------------------------------------

INDEX_HTML = APP_JS.parents[2] / "index.html"
RENDER_JS = APP_JS.parent / "render.js"

#: Every class render.js puts on a span, which is nothing without a rule.
_TOKEN_CLASS = re.compile(r'class="(tok-[a-z]+)"')


def _linked_css() -> str:
    """The text of every stylesheet index.html actually loads."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    hrefs = re.findall(r'<link[^>]+href="(static/css/[^"]+)"', html)
    root = INDEX_HTML.parent
    return "\n".join((root / href).read_text(encoding="utf-8") for href in hrefs)


def test_the_highlighter_s_classes_are_styled_by_a_stylesheet_that_loads() -> None:
    """A rule in an unlinked file is not a rule.

    `static/css/main.css` is loaded by nothing: the page's own styles live
    in an inline block and in the sheets linked beside it. Highlighting
    added to main.css therefore did nothing at all, and looked right in the
    diff while the panel stayed one flat colour.
    """
    linked = _linked_css()
    emitted = set(_TOKEN_CLASS.findall(RENDER_JS.read_text(encoding="utf-8")))
    assert emitted, "render.js no longer emits token classes"
    for token in sorted(emitted):
        assert f".{token}" in linked, f"{token} is emitted but styled by no loaded stylesheet"


def test_the_client_loads_render_js_before_it_is_used() -> None:
    # app.js calls into render.js while handling the first frame, and both
    # are plain scripts sharing one global scope, so the order is load-
    # bearing rather than cosmetic.
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert html.index("static/js/render.js") < html.index("static/js/app.js")


# -- quick example chips ------------------------------------------------


class _QuickChipParser(HTMLParser):
    """Collect ``(label, data-query)`` pairs from ``.example-chip`` buttons."""

    def __init__(self) -> None:
        super().__init__()
        self.chips: list[tuple[str, str]] = []
        self._in_chip = False
        self._skip_icon = False
        self._current_query = ""
        self._label_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        classes = (attr_map.get("class") or "").split()
        if tag == "button" and "example-chip" in classes:
            self._in_chip = True
            self._current_query = attr_map.get("data-query") or ""
            self._label_parts = []
        elif self._in_chip and tag == "span" and "material-symbols-outlined" in classes:
            self._skip_icon = True

    def handle_endtag(self, tag: str) -> None:
        if self._skip_icon and tag == "span":
            self._skip_icon = False
        elif self._in_chip and tag == "button":
            label = " ".join("".join(self._label_parts).split())
            self.chips.append((label, self._current_query))
            self._in_chip = False
            self._current_query = ""
            self._label_parts = []

    def handle_data(self, data: str) -> None:
        if self._in_chip and not self._skip_icon:
            self._label_parts.append(data)


def _example_chips() -> list[tuple[str, str]]:
    parser = _QuickChipParser()
    parser.feed(INDEX_HTML.read_text(encoding="utf-8"))
    return parser.chips


def test_every_quick_chip_has_a_non_empty_query() -> None:
    """Clicking a chip fills the composer from `data-query`; empty is a dead button."""
    chips = _example_chips()
    assert chips, "index.html no longer defines .example-chip buttons"
    for label, query in chips:
        assert query.strip(), f"quick chip {label!r} has an empty data-query"


def test_quick_chips_do_not_require_uninstalled_packages_or_missing_csvs() -> None:
    """Built-in examples must run in a fresh sandbox with no uploaded files.

    The sandbox image ships scikit-learn, not xgboost, and runs non-root so
    `pip install` fails. Likewise `/workspace` starts empty, so asking for
    "from a CSV" fails on attempt 1 for every user who clicks the chip.
    """
    chips = _example_chips()
    assert chips, "index.html no longer defines .example-chip buttons"
    for label, query in chips:
        lower = query.lower()
        assert "xgboost" not in lower, f"quick chip {label!r} asks for uninstalled package xgboost"
        assert "from a csv" not in lower, (
            f"quick chip {label!r} assumes an unspecified CSV already exists in /workspace"
        )


def test_structure_viewing_quick_chips_save_to_workspace() -> None:
    """The web UI's NGL 3D viewer auto-renders PDB artifacts saved to `/workspace`.

    Asking the agent to "display" a 3D structure makes it waste turns on
    headless py3Dmol/matplotlib plots instead of writing the file to
    `/workspace` where the viewer picks it up.
    """
    structure_chips = [
        (label, query)
        for label, query in _example_chips()
        if "3d" in label.lower() or "3d structure" in query.lower()
    ]
    assert structure_chips, "index.html no longer defines a 3D structure quick chip"
    for label, query in structure_chips:
        assert "/workspace" in query, (
            f"structure-viewing quick chip {label!r} must instruct saving to /workspace"
        )
        assert "display" not in query.lower(), (
            f"structure-viewing quick chip {label!r} should not ask the headless sandbox to display 3D"
        )


def test_upload_and_clear_artifacts_carry_session_id_and_v2_paths(source: str) -> None:
    """Uploads and clears must scope to the active session and use v2 paths."""
    assert "extract_pdf_text_spacy_layout" not in source
    assert "/api/upload?session_id=${encodeURIComponent(state.currentSessionId)}" in source
    assert "/api/clear-artifacts?session_id=${encodeURIComponent(state.currentSessionId)}" in source
    assert "`${CONFIG.apiBaseUrl}/api/clear-artifacts`" not in source
    assert "/workspace/${relativePath}" in source
