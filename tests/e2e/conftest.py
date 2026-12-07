"""Fixtures for the end-to-end tests: a sandbox image, a live server, a clean host.

Everything here is real except the model. The container is the image agents
run in, the server is uvicorn on a loopback port, the browser is Chromium.
What these fixtures add is isolation -- every run writes into the test's own
temporary directory and nothing into the developer's caches -- and one rule
about absence: without ``--rune2e`` a missing Docker daemon or image skips,
with it the same absence fails, because a CI job that asked for the
end-to-end suite and quietly ran none of it has proved nothing.
"""

from __future__ import annotations

import contextlib
import os
import socket
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

# tests/e2e has no __init__.py, so pytest puts this directory on sys.path.
from scripted_model import SCENARIOS, ScriptedModel

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    import uvicorn

#: The image the sandbox runs. CI builds it under this name; locally, point
#: the variable at whichever tag you have (``bioagents-sandbox:v2-cpu``).
IMAGE_VARIABLE = "BIOAGENTS_E2E_IMAGE"
DEFAULT_E2E_IMAGE = "bioagents-sandbox"

#: How long the live server gets to start listening.
SERVER_START_SEC = 20.0


def e2e_image() -> str:
    return os.environ.get(IMAGE_VARIABLE) or DEFAULT_E2E_IMAGE


def _absent(config: pytest.Config, reason: str) -> None:
    """Skip when the suite was not asked for; fail when it was."""
    if config.getoption("--rune2e"):
        pytest.fail(f"--rune2e was given but {reason}", pytrace=False)
    # Only skipped when --rune2e was not passed; --rune2e fails above.
    pytest.skip(reason)


@pytest.fixture(scope="session")
def sandbox_image(pytestconfig: pytest.Config) -> str:
    """The sandbox image, verified to exist on a reachable Docker daemon."""
    from docker.errors import DockerException, ImageNotFound

    import docker

    image = e2e_image()
    try:
        client = docker.from_env()
        client.ping()
    except DockerException as exc:
        _absent(pytestconfig, f"the Docker daemon is not reachable ({exc})")
    try:
        client.images.get(image)
    except ImageNotFound:
        _absent(
            pytestconfig,
            f"the sandbox image {image!r} is not built. Build it with "
            f"`docker build -f docker/coder.Dockerfile -t {image} .` or set {IMAGE_VARIABLE}",
        )
    finally:
        client.close()
    return image


@pytest.fixture(autouse=True)
def _isolated_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep runs out of the developer's caches and off their GPU.

    The sandbox mounts a model cache and the agents' toolbox from the host.
    Left at their defaults, a test run would write into ``~/.cache`` and read
    whatever tools a developer's own runs had published into every prompt.
    The GPU is off so a run means the same thing on a laptop and a CI box.
    """
    from bioagents.sandbox import container

    toolbox = tmp_path / "host" / "toolbox"
    models = tmp_path / "host" / "models"
    monkeypatch.setattr(container, "DEFAULT_TOOLBOX", toolbox)
    monkeypatch.setattr(container, "DEFAULT_MODEL_CACHE", models)
    monkeypatch.setenv("BIOAGENTS_TOOLBOX", str(toolbox))
    monkeypatch.setenv("BIOAGENTS_GPUS", "off")


def containers_mounting(directory: Path) -> list[str]:
    """Ids of every container, running or not, that bind-mounts *directory*.

    A run's container is the only one that mounts its workspace, so this
    finds exactly the containers a test started, whatever else the host is
    running.
    """
    import docker

    client = docker.from_env()
    try:
        found = client.containers.list(all=True, filters={"volume": str(directory.resolve())})
        return [c.id for c in found]
    finally:
        client.close()


# -- a live server --------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass
class LiveServer:
    """The app, listening on a loopback port, running a scripted model."""

    url: str
    model: ScriptedModel
    workspace_root: Path

    @property
    def ws_url(self) -> str:
        return self.url.replace("http://", "ws://", 1) + "/ws"

    def workspace(self, session_id: str) -> Path:
        return self.workspace_root / session_id


@contextlib.contextmanager
def _serving(server: uvicorn.Server) -> Iterator[None]:
    thread = threading.Thread(target=server.run, name="e2e-uvicorn", daemon=True)
    thread.start()
    deadline = time.monotonic() + SERVER_START_SEC
    while not server.started:
        if not thread.is_alive():
            raise RuntimeError("the server thread exited before it started listening")
        if time.monotonic() > deadline:
            raise RuntimeError(f"the server did not start within {SERVER_START_SEC:.0f}s")
        # Polling a flag uvicorn sets; there is no event to wait on.
        time.sleep(0.02)
    try:
        yield
    finally:
        server.should_exit = True
        thread.join(timeout=30)


@pytest.fixture
def serve(
    sandbox_image: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[[str], LiveServer]]:
    """Start the real app on a free port with the named scenario's model.

    Called at most once per test. The server runs the image the suite was
    given, writes sessions under the test's temporary directory, and is shut
    down -- with every container it started checked for -- when the test ends.
    """
    import uvicorn

    from bioagents.server import app as app_module
    from bioagents.server.__main__ import WS_PROTOCOL

    root = tmp_path / "sessions"
    monkeypatch.setattr(app_module, "WORKSPACE_ROOT", root)
    stack = contextlib.ExitStack()

    def start(scenario: str) -> LiveServer:
        model = ScriptedModel(SCENARIOS[scenario]())
        port = _free_port()
        config = uvicorn.Config(
            app_module.create_app(chat=model, image=sandbox_image),
            host="127.0.0.1",
            port=port,
            log_level="warning",
            # As the real entry point serves it, so the socket under test
            # is the socket users get.
            ws=WS_PROTOCOL,
        )
        stack.enter_context(_serving(uvicorn.Server(config)))
        return LiveServer(url=f"http://127.0.0.1:{port}", model=model, workspace_root=root)

    with stack:
        yield start

    if root.exists():
        leaked = [
            cid
            for session_dir in root.iterdir()
            if session_dir.is_dir()
            for cid in containers_mounting(session_dir)
        ]
        assert leaked == [], f"the server left sandbox container(s) behind: {leaked}"
