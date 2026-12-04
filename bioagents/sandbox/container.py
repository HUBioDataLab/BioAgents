"""Start a sandbox container and talk to the REPL inside it.

This replaces a 662-line executor built on smolagents' ``DockerExecutor`` and a
hand-rolled Jupyter kernel-gateway client. That client was the single largest
defect the benchmark exposed: it could not distinguish a cell that was working
from one whose kernel had gone, so a workload that finishes in about a second
sat for 606.6 seconds before anything noticed.

What is here instead is deliberately small. Docker starts the container,
:class:`~bioagents.sandbox.repl.client.ReplClient` runs code in it, and the
liveness question is answered by the protocol's heartbeat rather than by
guessing from timing.
"""

from __future__ import annotations

import contextlib
import logging
import os
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bioagents.sandbox.repl.client import ReplClient, ReplError

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from bioagents.sandbox.repl.client import ExecResult

logger = logging.getLogger(__name__)

DEFAULT_IMAGE = "bioagents-sandbox:v2"

#: Where the shared workspace is mounted inside the container. Every agent sees
#: the same directory: files are how specialists hand work to one another, and
#: a per-agent copy is what made the previous system's handoffs silently stale.
WORKSPACE_MOUNT = "/workspace"

#: The port the in-container REPL listens on.
REPL_PORT = 8899

#: How long to wait for the container's ``REPL_READY`` line before giving up.
STARTUP_TIMEOUT_SEC = 120.0


class SandboxError(RuntimeError):
    """The sandbox container could not be started or reached."""


def free_port() -> int:
    """Reserve an ephemeral port from the OS and return it.

    Asking the kernel beats scanning upwards from a fixed number: two sandboxes
    started at the same moment cannot be handed the same port.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass
class SandboxConfig:
    """How to start one sandbox container."""

    image: str = DEFAULT_IMAGE
    workspace: Path | None = None
    memory_limit: str = "8g"
    cpu_count: float = 4.0
    network: str = "bridge"
    environment: dict[str, str] = field(default_factory=dict)
    gpus: bool = False
    #: Run as this uid:gid. Defaults to the caller's, so files the agent
    #: writes into the mounted workspace belong to the person who started the
    #: run. Left at the image's default (root), every artifact comes back
    #: root-owned and the user cannot delete their own results without sudo.
    user: str | None = None

    def runtime_user(self) -> str:
        """The uid:gid the container runs as."""
        if self.user is not None:
            return self.user
        return f"{os.getuid()}:{os.getgid()}"

    def host_config(self, host_port: int) -> dict[str, Any]:
        """Arguments for ``docker.containers.run``."""
        volumes: dict[str, dict[str, str]] = {}
        if self.workspace is not None:
            workspace = Path(self.workspace).resolve()
            workspace.mkdir(parents=True, exist_ok=True)
            volumes[str(workspace)] = {"bind": WORKSPACE_MOUNT, "mode": "rw"}

        options: dict[str, Any] = {
            "detach": True,
            "auto_remove": False,
            # Published to loopback only. Binding 0.0.0.0 would expose an
            # unauthenticated code-execution endpoint to the whole network.
            "ports": {f"{REPL_PORT}/tcp": ("127.0.0.1", host_port)},
            "volumes": volumes,
            "working_dir": WORKSPACE_MOUNT,
            "mem_limit": self.memory_limit,
            "nano_cpus": int(self.cpu_count * 1e9),
            "network_mode": self.network,
            "environment": dict(self.environment),
            "user": self.runtime_user(),
        }
        if self.gpus:
            options["device_requests"] = [
                {"Driver": "nvidia", "Count": -1, "Capabilities": [["gpu"]]}
            ]
        return options


class Sandbox:
    """A running sandbox container with a live REPL.

    Usage::

        with Sandbox(SandboxConfig(workspace=Path("runs/task1"))) as box:
            result = box.execute("import biokit.chem as chem; chem.properties('CCO')")
    """

    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig()
        self.host_port = free_port()
        self.container: Any = None
        self.repl: ReplClient | None = None

    # -- lifecycle ------------------------------------------------------

    def start(self) -> None:
        """Start the container and wait for the REPL to announce itself."""
        if self.container is not None:
            return
        from docker.errors import DockerException, ImageNotFound

        import docker

        try:
            client = docker.from_env()
        except DockerException as exc:
            raise SandboxError(f"Docker is not reachable: {exc}. Is the daemon running?") from exc

        try:
            self.container = client.containers.run(
                self.config.image, **self.config.host_config(self.host_port)
            )
        except ImageNotFound as exc:
            raise SandboxError(
                f"image {self.config.image!r} is not built. Build it with:\n"
                f"  docker build -f docker/coder.Dockerfile -t {self.config.image} ."
            ) from exc
        except DockerException as exc:
            raise SandboxError(f"could not start the sandbox container: {exc}") from exc

        try:
            self._await_ready()
            self.repl = ReplClient(port=self.host_port)
            self.repl.connect()
        except Exception:
            # A container left running with no client is a leak that outlives
            # the process; the previous executor leaked one per failed start.
            self.close()
            raise

    def _await_ready(self) -> None:
        """Block until the container prints ``REPL_READY``, or fail loudly."""
        deadline = time.monotonic() + STARTUP_TIMEOUT_SEC
        while time.monotonic() < deadline:
            self.container.reload()
            status = self.container.status
            if status in {"exited", "dead"}:
                raise SandboxError(
                    f"the sandbox container exited during startup "
                    f"({status}). Last output:\n{self.logs(tail=40)}"
                )
            if "REPL_READY" in self.logs(tail=20):
                logger.info("sandbox ready on 127.0.0.1:%d", self.host_port)
                return
            time.sleep(0.25)
        raise SandboxError(
            f"the sandbox did not become ready within {STARTUP_TIMEOUT_SEC:.0f}s. "
            f"Last output:\n{self.logs(tail=40)}"
        )

    def logs(self, *, tail: int = 100) -> str:
        """Container stdout/stderr, for diagnosing a start that went wrong."""
        if self.container is None:
            return ""
        with contextlib.suppress(Exception):
            return str(self.container.logs(tail=tail).decode("utf-8", errors="replace"))
        return ""

    def close(self) -> None:
        """Disconnect and remove the container. Safe to call twice."""
        if self.repl is not None:
            with contextlib.suppress(Exception):
                self.repl.close()
            self.repl = None
        if self.container is not None:
            with contextlib.suppress(Exception):
                self.container.stop(timeout=5)
            with contextlib.suppress(Exception):
                self.container.remove(force=True)
            self.container = None

    def __enter__(self) -> Sandbox:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # -- execution ------------------------------------------------------

    def execute(self, code: str, **kwargs: Any) -> ExecResult:
        """Run *code* in the container's persistent namespace.

        Keyword arguments are passed to
        :meth:`~bioagents.sandbox.repl.client.ReplClient.execute`, notably
        ``budget`` and ``on_output``.

        Raises:
            SandboxError: when the sandbox was never started.
        """
        if self.repl is None:
            raise SandboxError("the sandbox is not running; call start() first")
        return self.repl.execute(code, **kwargs)

    @contextlib.contextmanager
    def session(self) -> Iterator[ReplClient]:
        """A REPL connection of this node's own, closed on the way out.

        One container, one workspace, but a namespace per caller. The
        scheduler runs several nodes at once; handing them all the same
        connection interleaved their frames on one socket and handed a node
        its neighbour's output, marked ok.

        Raises:
            SandboxError: when the sandbox was never started.
        """
        if self.container is None:
            raise SandboxError("the sandbox is not running; call start() first")
        client = ReplClient(port=self.host_port)
        client.connect()
        try:
            yield client
        finally:
            client.close()

    def alive(self) -> bool:
        """True when the REPL answers a ping."""
        if self.repl is None:
            return False
        try:
            return self.repl.ping()
        except ReplError:
            return False

    def reset(self) -> None:
        """Clear the REPL namespace without restarting the container.

        Cheaper than a restart by two orders of magnitude, and the workspace
        files survive — which is the point: a specialist that failed can be
        retried without losing what earlier ones produced.
        """
        if self.repl is None:
            raise SandboxError("the sandbox is not running; call start() first")
        self.repl.reset()


@contextlib.contextmanager
def sandbox(
    workspace: Path | str | None = None,
    *,
    image: str = DEFAULT_IMAGE,
    environment: Mapping[str, str] | None = None,
    **kwargs: Any,
) -> Iterator[Sandbox]:
    """Convenience context manager around :class:`Sandbox`."""
    config = SandboxConfig(
        image=image,
        workspace=Path(workspace) if workspace is not None else None,
        environment=dict(environment or {}),
        **kwargs,
    )
    box = Sandbox(config)
    box.start()
    try:
        yield box
    finally:
        box.close()
