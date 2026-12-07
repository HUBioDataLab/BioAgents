"""The product as a user meets it: a browser, the real server, real runs.

Every layer below has its own tests, and the browser is where their
disagreements surface -- a frame type the client does not handle, an
artifact path the server will not serve back, a script error that leaves
the page dead. So these tests type into the page, click what a user clicks,
and treat any uncaught error, console error or failed same-origin request
as a failure of the whole flow.

The page loads Tailwind, NGL and marked from CDNs. Those are served through
an on-disk cache (``BIOAGENTS_E2E_CDN_CACHE``), fetched once and then
replayed, so a CDN having a bad minute does not fail CI and an unpinned
``marked`` cannot change underneath the suite between two runs of it. Web
fonts are answered with an empty stylesheet: they change how the page looks,
not what it does.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import pytest
from Bio.Seq import Seq
from Bio.SeqUtils import gc_fraction
from playwright.sync_api import expect
from scripted_model import SEQUENCE

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from conftest import LiveServer
    from playwright.sync_api import BrowserContext, ConsoleMessage, Page, Response, Route

pytestmark = [pytest.mark.e2e, pytest.mark.timeout(300)]

#: How long the page may take to show the outcome of a run.
RUN_TIMEOUT_MS = 120_000

LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})
FONT_HOSTS = frozenset({"fonts.googleapis.com", "fonts.gstatic.com"})
CDN_CACHE = Path(
    os.environ.get("BIOAGENTS_E2E_CDN_CACHE") or Path.home() / ".cache" / "bioagents" / "e2e-cdn"
)

GC = round(gc_fraction(Seq(SEQUENCE)), 4)
HAPPY_FILES = ("gc_content.json", "peptide.json", "gc_windows.csv")


@pytest.fixture(scope="session")
def browser_context_args(browser_context_args: dict[str, Any]) -> dict[str, Any]:
    """Desktop width: the artifact and code panels exist only at `lg`."""
    return {
        **browser_context_args,
        "viewport": {"width": 1440, "height": 900},
        "accept_downloads": True,
    }


def _serve_external(route: Route) -> None:
    """Loopback goes to the server; CDNs come from the cache; fonts are empty."""
    url = route.request.url
    host = urlparse(url).hostname or ""
    if host in LOOPBACK:
        route.continue_()
        return
    if host in FONT_HOSTS:
        route.fulfill(status=200, content_type="text/css", body="")
        return
    key = hashlib.sha256(url.encode()).hexdigest()
    body, kind = CDN_CACHE / key, CDN_CACHE / f"{key}.type"
    if body.exists() and kind.exists():
        route.fulfill(status=200, body=body.read_bytes(), content_type=kind.read_text())
        return
    response = route.fetch()
    if response.ok:
        CDN_CACHE.mkdir(parents=True, exist_ok=True)
        body.write_bytes(response.body())
        kind.write_text(response.headers.get("content-type", "application/javascript"))
    route.fulfill(response=response)


@dataclass
class Ui:
    """The page, pointed at a live server, with everything it complained about."""

    page: Page
    server: LiveServer
    problems: list[str] = field(default_factory=list)

    def open(self) -> None:
        self.page.goto(self.server.url)
        # The status line says "Ready" before the socket is open; this is
        # the line written when it actually opens.
        expect(self.page.locator("#reasoningTrace")).to_contain_text("WebSocket connected")

    def ask(self, question: str) -> None:
        self.page.locator("#queryInput").fill(question)
        self.page.locator("#submitBtn").click()

    def answer(self) -> Any:
        return self.page.locator("[data-testid='message'][data-agent='synthesizer']")

    def show_artifacts(self) -> None:
        """Open the Artifacts tab. Code execution switches the panel to Code."""
        self.page.locator(".tab-btn[data-tab='artifacts']").click()

    def artifact(self, name: str) -> Any:
        return self.page.locator(f"[data-testid='artifact'][data-name='{name}']")

    def toasts(self, kind: str) -> Any:
        """Toasts of one kind. They dismiss themselves after four seconds."""
        return self.page.locator(f"[data-testid='toast'][data-kind='{kind}']")

    def errors_logged(self, text: str) -> Any:
        """Errors the page reported, from the trace, which keeps them."""
        return (
            self.page.locator("#reasoningTrace p").filter(has_text="ERROR:").filter(has_text=text)
        )


@pytest.fixture
def ui(
    serve: Callable[[str], LiveServer], page: Page, context: BrowserContext
) -> Iterator[Callable[[str], Ui]]:
    """A page on a live server, failing the test on any error it reports."""
    context.route("**/*", _serve_external)
    opened: list[Ui] = []

    def on_console(message: ConsoleMessage) -> None:
        if message.type == "error":
            opened[0].problems.append(f"console error: {message.text}")

    def on_response(response: Response) -> None:
        if urlparse(response.url).hostname in LOOPBACK and response.status >= 400:
            opened[0].problems.append(f"HTTP {response.status} from {response.url}")

    page.on("console", on_console)
    page.on("pageerror", lambda error: opened[0].problems.append(f"uncaught: {error}"))
    page.on("response", on_response)

    def start(scenario: str) -> Ui:
        session = Ui(page=page, server=serve(scenario))
        opened.append(session)
        session.open()
        return session

    yield start
    for session in opened:
        assert session.problems == [], "the page reported errors:\n" + "\n".join(session.problems)


def _session_of(ui: Ui) -> str:
    """The session the page ran in: the only workspace the server made."""
    (workspace,) = [p for p in ui.server.workspace_root.iterdir() if p.is_dir()]
    return workspace.name


def test_a_question_asked_in_the_browser_is_answered_with_its_files(
    ui: Callable[[str], Ui],
) -> None:
    """Ask, watch the agents work, read the answer, see every file listed."""
    # Arrange
    session = ui("happy")

    # Act
    session.ask("Characterise this ORF")

    # Assert
    expect(session.answer()).to_contain_text(f"is {GC}", timeout=RUN_TIMEOUT_MS)
    page = session.page
    expect(page.locator("#chatMessages")).to_contain_text("Characterise this ORF")
    expect(page.locator("#codeExecutionList")).to_contain_text("Generated Code")
    expect(page.locator("#submitBtn")).to_contain_text("Run Agent")
    session.show_artifacts()
    for name in HAPPY_FILES:
        expect(session.artifact(name)).to_be_visible(timeout=RUN_TIMEOUT_MS)
    expect(session.answer()).to_have_count(1)
    expect(session.errors_logged("")).to_have_count(0)


def test_an_artifact_can_be_previewed_downloaded_and_dismissed_with_escape(
    ui: Callable[[str], Ui],
) -> None:
    """The artifact panel is how results leave the product; it must work."""
    # Arrange
    session = ui("happy")
    page = session.page
    session.ask("Characterise this ORF")
    expect(session.answer()).to_have_count(1, timeout=RUN_TIMEOUT_MS)
    session.show_artifacts()
    expect(session.artifact("gc_windows.csv")).to_be_visible(timeout=RUN_TIMEOUT_MS)
    on_disk = session.server.workspace(_session_of(session)) / "gc_windows.csv"

    # Act -- preview
    session.artifact("gc_windows.csv").click()
    preview = page.get_by_test_id("artifact-preview")

    # Assert -- the preview shows the file's own rows
    expect(preview).to_be_visible()
    expect(preview).to_contain_text("start")
    first_row = on_disk.read_text().splitlines()[1].split(",")
    expect(preview).to_contain_text(first_row[1])

    # Act -- download
    with page.expect_download() as pending:
        preview.get_by_role("button", name=re.compile("Download")).click()
    download = pending.value

    # Assert -- the bytes are the workspace's bytes
    assert download.failure() is None
    assert Path(download.path()).read_bytes() == on_disk.read_bytes()
    assert download.suggested_filename == "gc_windows.csv"

    # Act / Assert -- Escape closes it
    page.keyboard.press("Escape")
    expect(preview).to_have_count(0)


def test_a_partial_run_is_shown_as_partial(ui: Callable[[str], Ui]) -> None:
    """A node that failed is an error on screen, and the answer says so."""
    # Arrange
    session = ui("missing")

    # Act
    session.ask("Score and rank these variants")

    # Assert
    expect(session.answer()).to_contain_text("Incomplete run", timeout=RUN_TIMEOUT_MS)
    expect(session.errors_logged("score_variants failed")).to_have_count(1)
    expect(session.page.locator("#submitBtn")).to_contain_text("Run Agent")


def test_a_crashed_run_shows_the_error_and_the_page_takes_the_next_question(
    ui: Callable[[str], Ui],
) -> None:
    """The provider is down: the user is told, and is not left with a dead page."""
    # Arrange
    session = ui("provider_down")
    page = session.page

    # Act
    session.ask("Characterise this ORF")

    # Assert -- the failure is said, and the page is released
    expect(session.toasts("error").filter(has_text="HTTP 503")).to_be_visible()
    expect(session.errors_logged("HTTP 503")).to_have_count(1)
    expect(page.locator("#submitBtn")).to_contain_text("Run Agent")
    expect(page.locator("#statusText")).to_contain_text("Ready")

    # Act -- and it can be asked again
    session.ask("Try once more")

    # Assert
    expect(session.errors_logged("HTTP 503")).to_have_count(2, timeout=RUN_TIMEOUT_MS)
    assert len(session.server.model.calls_of("plan")) == 2
    expect(page.locator("#chatMessages")).to_contain_text("Try once more")


def test_a_steer_typed_while_agents_work_is_applied_to_the_run(ui: Callable[[str], Ui]) -> None:
    """While a run is going the box steers it; the steer must reach the agents."""
    # Arrange -- gc_content is held by the script, so the run is mid-flight
    session = ui("steerable")
    page = session.page
    gate = session.server.model.scenario.gates["gc_content"]
    note = "Report GC as a percentage, not a fraction."

    try:
        session.ask("Characterise this ORF")
        expect(page.locator("#submitBtn")).to_contain_text("Steer")
        expect(page.locator("#statusText")).to_contain_text("Processing")

        # Act
        session.ask(note)

        # Assert -- acknowledged while the run is still held
        expect(page.get_by_test_id("steering-status")).to_have_text("applied")
    finally:
        gate.set()

    expect(session.answer()).to_contain_text(f"is {GC}", timeout=RUN_TIMEOUT_MS)
    (downstream,) = session.server.model.code_calls("gc_windows")
    assert note in downstream.prompt


def test_the_page_loads_without_errors_and_with_nothing_to_show(ui: Callable[[str], Ui]) -> None:
    """A first visit: empty panels, a connected socket, nothing in the console."""
    # Arrange / Act
    session = ui("happy")

    # Assert
    page = session.page
    expect(page.locator("#welcomeState")).to_be_visible()
    expect(page.locator("#artifactsList")).to_contain_text("No artifacts generated yet")
    expect(page.locator("#reasoningTrace")).to_contain_text("Sandbox image:")
    expect(page).to_have_title(re.compile(r"^BioAgents"))


def test_without_a_socket_the_page_falls_back_to_rest_and_still_answers(
    serve: Callable[[str], LiveServer], page: Page, context: BrowserContext
) -> None:
    """A proxy that drops websockets must not leave the user with no answer.

    Every socket the page opens is closed at once, so it posts the query to
    /api/query instead. The question must arrive as the question, and the
    answer and files must come back onto the page.
    """
    # Arrange
    context.route("**/*", _serve_external)
    page.route_web_socket("**/ws", lambda socket: socket.close())
    problems: list[str] = []
    page.on("pageerror", lambda error: problems.append(f"uncaught: {error}"))
    page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
    server = serve("happy")
    session = Ui(page=page, server=server)
    page.goto(server.url)
    expect(page.locator("#reasoningTrace")).to_contain_text("WebSocket disconnected")

    # Act
    session.ask("Characterise this ORF")

    # Assert
    expect(session.answer()).to_contain_text(f"is {GC}", timeout=RUN_TIMEOUT_MS)
    (plan,) = server.model.calls_of("plan")
    assert plan.prompt.startswith("Characterise this ORF")
    session.show_artifacts()
    for name in HAPPY_FILES:
        expect(session.artifact(name)).to_be_visible()
    expect(page.locator("#submitBtn")).to_contain_text("Run Agent")
    assert problems == []
