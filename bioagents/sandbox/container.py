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

DEFAULT_IMAGE = "bioagents-sandbox"

#: Where the shared workspace is mounted inside the container. Every agent sees
#: the same directory: files are how specialists hand work to one another, and
#: a per-agent copy is what made the previous system's handoffs silently stale.
WORKSPACE_MOUNT = "/workspace"

#: Where downloaded model weights are mounted. ESM-1b is 2.5GB and Boltz-2
#: about 1GB; without a mount each lives inside the container and dies with
#: it, so every single run paid the download again. On the benchmark that was
#: minutes per compute-heavy case, spent on bytes the host already had.
MODEL_CACHE_MOUNT = "/models"

#: The host directory those weights are kept in, shared by every run.
DEFAULT_MODEL_CACHE = Path(
    os.environ.get("BIOAGENTS_MODEL_CACHE") or Path.home() / ".cache" / "bioagents" / "models"
)

#: Where each library looks for its weights, pointed at the mount. Set in the
#: container rather than the image so a caller can still override them.
MODEL_CACHE_ENVIRONMENT = {
    "HF_HOME": f"{MODEL_CACHE_MOUNT}/huggingface",
    "BOLTZ_CACHE": f"{MODEL_CACHE_MOUNT}/boltz",
    "TORCH_HOME": f"{MODEL_CACHE_MOUNT}/torch",
}

#: Where the agents' own library is mounted. Its parent goes on PYTHONPATH,
#: so a tool published during a run imports as ``toolbox.<name>`` -- and,
#: because the directory lives on the host, so does the next run's.
TOOLBOX_MOUNT = "/opt/toolbox/toolbox"

#: Where the host-side read-only CROssBAR Unix socket directory is mounted.
CROSSBAR_SOCKET_MOUNT = "/run/bioagents-crossbar"
CROSSBAR_SOCKET_PATH = f"{CROSSBAR_SOCKET_MOUNT}/crossbar.sock"

#: The host directory holding it, shared by every run.
DEFAULT_TOOLBOX = Path(
    os.environ.get("BIOAGENTS_TOOLBOX") or Path.home() / ".cache" / "bioagents" / "toolbox"
)

#: The port the in-container REPL listens on.
REPL_PORT = 8899

#: How long to wait for the container's ``REPL_READY`` line before giving up.
STARTUP_TIMEOUT_SEC = 120.0

#: What ``BIOAGENTS_GPUS`` may say. ``auto`` asks for the GPU and carries on
#: without one if the host refuses; ``on`` treats the refusal as an error,
#: which is what you want on a machine that is supposed to have one.
GPU_MODES = ("auto", "on", "off")

#: Docker's message when the host has no NVIDIA container toolkit. Matched so
#: that "this host cannot do GPUs" is told apart from a real failure to start.
_NO_GPU_SIGNS = ("gpu", "nvidia", "cdi")

#: Where the image records what its torch turned out to be. Written at
#: build time, because by run time the answer needs a GPU to discover and
#: the whole point is to learn it without one.
TORCH_BUILD_PATH = "/opt/torch_build.txt"


@dataclass(frozen=True)
class TorchBuild:
    """What an image's torch can do, as the build recorded it.

    ``TORCH_INDEX_URL`` defaults to the CPU wheel index, which is the right
    portable default and an easy thing to forget. The resulting image
    installs cleanly, starts every container, and accepts a GPU from
    Docker; only an agent calling ``torch.cuda.is_available()`` ever finds
    out, by which point a co-folding job has spent a quarter of an hour on
    the CPU.
    """

    version: str = ""
    cuda: str = ""
    architectures: tuple[str, ...] = ()

    @property
    def is_cuda(self) -> bool:
        """Whether this torch can use a GPU at all."""
        return bool(self.cuda) and bool(self.architectures)

    def supports(self, capability: str) -> bool:
        """Whether it carries kernels for a card, e.g. ``sm_120``.

        A wheel built before an architecture existed installs cleanly and
        reports CUDA available, then fails on the first kernel launch, so
        ``is_cuda`` alone is not enough to promise anything.
        """
        return capability in self.architectures

    def render(self) -> str:
        """One line for a log, saying plainly what is wrong when something is."""
        if not self.version:
            return "sandbox torch: unknown (image predates this record)"
        if not self.is_cuda:
            return f"sandbox torch: {self.version} -- CPU only, no GPU work can run"
        return f"sandbox torch: {self.version} (CUDA {self.cuda}, {', '.join(self.architectures)})"


#: Images whose torch has already been reported in this process. The answer
#: is a property of the image, and a run creates a sandbox per node.
_torch_reported: set[str] = set()


def forget_torch_reports() -> None:
    """Report again on the next sandbox. For tests, and for a rebuilt image."""
    _torch_reported.clear()


def report_torch_build(container: Any, image: str) -> None:
    """Log once what *image*'s torch can do, reading it from a live container.

    Every failure is swallowed. An image built before the record existed
    has no such file, a container can die between ready and read, and a
    docker client can refuse the exec -- none of which is a reason to fail
    a run that is otherwise fine. A diagnostic that costs a run is not a
    diagnostic.
    """
    if image in _torch_reported:
        return
    _torch_reported.add(image)
    try:
        result = container.exec_run(["cat", TORCH_BUILD_PATH])
        if getattr(result, "exit_code", 1) != 0:
            return
        raw = getattr(result, "output", b"") or b""
        text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    except Exception as exc:  # a diagnostic, never a reason to fail  # noqa: BLE001
        logger.debug("could not read %s from %s: %s", TORCH_BUILD_PATH, image, exc)
        return
    logger.info("%s", describe_torch_build(text).render())


def describe_torch_build(text: str) -> TorchBuild:
    """Parse the record the image wrote, tolerating an image without one."""
    fields: dict[str, str] = {}
    for line in (text or "").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            fields[key.strip()] = value.strip()
    arches = tuple(a for a in (fields.get("arch") or "").split(";") if a)
    return TorchBuild(
        version=fields.get("version", ""), cuda=fields.get("cuda", ""), architectures=arches
    )


#: Set once this process has seen Docker refuse a GPU. The refusal costs a
#: container create, a failed start and a remove, and it is a property of the
#: host, not of the container — so every sandbox after the first in a run was
#: paying for the same answer and logging the same warning again.
_gpu_refused = False


def forget_gpu_refusal() -> None:
    """Ask again on the next sandbox. For tests, and for a host that changed."""
    global _gpu_refused  # process-wide memo  # noqa: PLW0603
    _gpu_refused = False


def _remember_gpu_refusal() -> None:
    global _gpu_refused  # process-wide memo  # noqa: PLW0603
    _gpu_refused = True


def gpu_mode() -> str:
    """How this process was told to treat GPUs."""
    value = os.environ.get("BIOAGENTS_GPUS", "").strip().lower()
    return value if value in GPU_MODES else "auto"


def _create_and_start(client: Any, image: str, options: dict[str, Any]) -> Any:
    """Create a container and start it, removing it if the start fails.

    ``containers.run`` creates and then starts, and when the start is what
    fails — as it is on a host asked for a GPU it cannot provide — the created
    container is left behind. One per attempt, and nothing ever collects them.
    Splitting the two steps is the only way to hold the handle needed to
    clean up.
    """
    create_options = {k: v for k, v in options.items() if k != "detach"}
    container = client.containers.create(image, **create_options)
    try:
        container.start()
    except Exception:
        with contextlib.suppress(Exception):
            container.remove(force=True)
        raise
    return container


def _looks_like_a_missing_gpu(error: Exception) -> bool:
    """Whether *error* is Docker saying it cannot provide a GPU."""
    message = str(error).lower()
    return any(sign in message for sign in _NO_GPU_SIGNS)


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
    #: Shared memory. Docker's default is 64 MiB and that is not enough:
    #: PyTorch's DataLoader passes tensors between its worker processes
    #: through /dev/shm, and when it runs out it does not fail, it parks --
    #: every thread on a futex, the GPU at idle power, nothing on stdout and
    #: no timeout to end it. A 329-residue co-fold sat like that for
    #: seventeen minutes and finished in 85 seconds once this was raised,
    #: same image and same weights. Any agent that writes a training loop
    #: with workers hits it, which is most of what this sandbox runs.
    shm_size: str = "8g"
    cpu_count: float = 4.0
    network: str = "bridge"
    environment: dict[str, str] = field(default_factory=dict)
    #: Host directory for downloaded model weights, shared across runs and
    #: mounted at :data:`MODEL_CACHE_MOUNT`. ``None`` uses
    #: :data:`DEFAULT_MODEL_CACHE`; pass a path to isolate a run's downloads.
    model_cache: Path | str | None = None

    #: Host directory of the library the agents write for themselves,
    #: mounted at :data:`TOOLBOX_MOUNT`. ``None`` uses
    #: :data:`DEFAULT_TOOLBOX`.
    toolbox: Path | str | None = None
    #: ``"auto"``, ``"on"``, ``"off"``, or a bool for either end. Default
    #: ``None`` reads ``BIOAGENTS_GPUS``, which defaults to ``auto``.
    #:
    #: The previous default was a plain ``False``, so every run of a torch,
    #: ESM or Boltz workload went to the CPU on a machine with a GPU sitting
    #: idle — and that, not the agent graph, is most of why the compute-heavy
    #: benchmark cases took as long as they did.
    gpus: bool | str | None = None
    #: Run as this uid:gid. Defaults to the caller's, so files the agent
    #: writes into the mounted workspace belong to the person who started the
    #: run. Left at the image's default (root), every artifact comes back
    #: root-owned and the user cannot delete their own results without sudo.
    user: str | None = None
    #: Host directory holding the read-only CROssBAR Unix socket proxy, when
    #: enabled. Mounted into the container so ``CROSSBAR_API_KEY`` stays on
    #: the host.
    crossbar_socket_dir: Path | str | None = None

    def gpu_choice(self) -> str:
        """This sandbox's GPU mode, resolved."""
        if self.gpus is None:
            return gpu_mode()
        if isinstance(self.gpus, bool):
            return "on" if self.gpus else "off"
        choice = self.gpus.strip().lower()
        return choice if choice in GPU_MODES else "auto"

    def _toolbox_environment(self) -> dict[str, str]:
        """Point the sandbox at the mounted toolbox and make it importable."""
        parent = str(Path(TOOLBOX_MOUNT).parent)
        existing = self.environment.get("PYTHONPATH", "/app:/opt/biokit")
        return {
            "BIOAGENTS_TOOLBOX": TOOLBOX_MOUNT,
            "PYTHONPATH": f"{parent}:{existing}" if parent not in existing else existing,
        }

    def toolbox_dir(self) -> Path:
        """The host directory for published tools, created if need be.

        Made here rather than left to Docker, which would create a missing
        bind source owned by root while the container runs as the caller.
        """
        directory = Path(self.toolbox or DEFAULT_TOOLBOX).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def model_cache_dir(self) -> Path:
        """The host directory weights are cached in, created if missing.

        The subdirectories are made here too: the container runs as the
        caller's uid, and a directory Docker creates for a bind mount belongs
        to root, which the container could then not write to.
        """
        cache = Path(self.model_cache or DEFAULT_MODEL_CACHE).expanduser().resolve()
        for inside in MODEL_CACHE_ENVIRONMENT.values():
            (cache / Path(inside).relative_to(MODEL_CACHE_MOUNT)).mkdir(parents=True, exist_ok=True)
        return cache

    def runtime_user(self) -> str:
        """The uid:gid the container runs as."""
        if self.user is not None:
            return self.user
        return f"{os.getuid()}:{os.getgid()}"

    def effective_cpu_count(self) -> float:
        """CPU limit capped to what this host actually has.

        Docker rejects ``nano_cpus`` above the host's CPU count with HTTP 400
        ("range of CPUs is from 0.01 to 2.00"), so the 4-CPU default refused to
        start any container on a 2-CPU VM or CI runner.
        """
        available = os.cpu_count()
        if available is None:
            return self.cpu_count
        return min(self.cpu_count, float(available))

    def host_config(self, host_port: int) -> dict[str, Any]:
        """Arguments for ``docker.containers.run``."""
        volumes: dict[str, dict[str, str]] = {}
        if self.workspace is not None:
            workspace = Path(self.workspace).resolve()
            workspace.mkdir(parents=True, exist_ok=True)
            volumes[str(workspace)] = {"bind": WORKSPACE_MOUNT, "mode": "rw"}
        cache = self.model_cache_dir()
        volumes[str(cache)] = {"bind": MODEL_CACHE_MOUNT, "mode": "rw"}
        tools = self.toolbox_dir()
        volumes[str(tools)] = {"bind": TOOLBOX_MOUNT, "mode": "rw"}
        crossbar_env: dict[str, str] = {}
        if self.crossbar_socket_dir is not None:
            sock_dir = Path(self.crossbar_socket_dir).resolve()
            volumes[str(sock_dir)] = {"bind": CROSSBAR_SOCKET_MOUNT, "mode": "rw"}
            crossbar_env["CROSSBAR_SOCKET"] = CROSSBAR_SOCKET_PATH

        options: dict[str, Any] = {
            "detach": True,
            "auto_remove": False,
            # Published to loopback only. Binding 0.0.0.0 would expose an
            # unauthenticated code-execution endpoint to the whole network.
            "ports": {f"{REPL_PORT}/tcp": ("127.0.0.1", host_port)},
            "volumes": volumes,
            "working_dir": WORKSPACE_MOUNT,
            "mem_limit": self.memory_limit,
            "shm_size": self.shm_size,
            "nano_cpus": int(self.effective_cpu_count() * 1e9),
            "network_mode": self.network,
            "environment": {
                **MODEL_CACHE_ENVIRONMENT,
                **self._toolbox_environment(),
                **crossbar_env,
                **self.environment,
            },
            "user": self.runtime_user(),
        }
        if self.gpu_choice() != "off":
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
        #: Whether this container got the GPU it asked for. False once the
        #: host has refused, so a run can say which device it used.
        self.gpu_in_use = self.config.gpu_choice() != "off"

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

        options = self.config.host_config(self.host_port)
        try:
            self.container = self._run(client, options)
        except ImageNotFound as exc:
            raise SandboxError(
                f"image {self.config.image!r} is not built. Build it with:\n"
                f"  docker build -f docker/coder.Dockerfile -t {self.config.image} ."
            ) from exc
        except DockerException as exc:
            raise SandboxError(f"could not start the sandbox container: {exc}") from exc

        try:
            self._await_ready()
            self._connect_repl()
        except Exception:
            # A container left running with no client is a leak that outlives
            # the process; the previous executor leaked one per failed start.
            self.close()
            raise

    def _run(self, client: Any, options: dict[str, Any]) -> Any:
        """Start the container, giving up the GPU rather than the run.

        A host without the NVIDIA container toolkit refuses any container
        that asks for a device, so asking unconditionally would break every
        machine that does not have one. Asking and coping with the refusal
        beats probing the daemon first: a probe and a run can disagree, a
        refusal cannot.
        """
        from docker.errors import DockerException

        choice = self.config.gpu_choice()
        if choice == "auto" and _gpu_refused and "device_requests" in options:
            self.gpu_in_use = False
            return _create_and_start(
                client,
                self.config.image,
                {k: v for k, v in options.items() if k != "device_requests"},
            )
        try:
            return _create_and_start(client, self.config.image, options)
        except DockerException as exc:
            if choice != "auto" or "device_requests" not in options:
                if choice == "on" and _looks_like_a_missing_gpu(exc):
                    raise SandboxError(
                        f"a GPU was required (BIOAGENTS_GPUS=on) and Docker refused: {exc}. "
                        "Install the NVIDIA container toolkit, or set BIOAGENTS_GPUS=off."
                    ) from exc
                raise
            if not _looks_like_a_missing_gpu(exc):
                raise
            logger.warning(
                "this host cannot give a container a GPU (%s); running without a GPU. "
                "Install the NVIDIA container toolkit to use it, or set "
                "BIOAGENTS_GPUS=off to stop asking.",
                exc,
            )
            _remember_gpu_refusal()
            self.gpu_in_use = False
            return _create_and_start(
                client,
                self.config.image,
                {k: v for k, v in options.items() if k != "device_requests"},
            )

    def _connect_repl(self) -> None:
        """Open the first REPL connection."""
        self.repl = ReplClient(port=self.host_port)
        self.repl.connect()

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
                report_torch_build(self.container, self.config.image)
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
