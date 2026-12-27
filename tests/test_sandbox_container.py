"""Tests for the sandbox container manager.

Docker is stubbed. What is under test is the startup contract — in particular
that a container which dies during startup is reported as dead rather than
waited on, which is the failure the previous executor turned into ten minutes
of silence.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from bioagents.sandbox import container as mod
from bioagents.sandbox.container import (
    TOOLBOX_MOUNT,
    Sandbox,
    SandboxConfig,
    SandboxError,
    free_port,
)


class _FakeContainer:
    def __init__(self, log_lines: list[str], statuses: list[str] | None = None) -> None:
        self._log = "\n".join(log_lines)
        self._statuses = statuses or ["running"]
        self.status = self._statuses[0]
        self.stopped = False
        self.removed = False
        self._reloads = 0

    def reload(self) -> None:
        index = min(self._reloads, len(self._statuses) - 1)
        self.status = self._statuses[index]
        self._reloads += 1

    def logs(self, tail: int = 100) -> bytes:
        return self._log.encode()

    def start(self) -> None:
        self.started = True

    def stop(self, timeout: int = 5) -> None:
        self.stopped = True

    def remove(self, force: bool = False) -> None:
        self.removed = True


class _FakeDocker:
    def __init__(self, container: Any, error: Exception | None = None) -> None:
        self.container = container
        self.error = error
        self.run_kwargs: dict[str, Any] = {}
        self.image: str | None = None

    def from_env(self) -> _FakeDocker:
        return self

    @property
    def containers(self) -> _FakeDocker:
        return self

    def create(self, image: str, **kwargs: Any) -> Any:
        if self.error is not None:
            raise self.error
        self.image = image
        self.run_kwargs = kwargs
        return self.container


class _FakeRepl:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.connected = False
        self.closed = False
        self.executed: list[str] = []
        self.was_reset = False

    def connect(self, **_: Any) -> None:
        self.connected = True

    def close(self) -> None:
        self.closed = True

    def execute(self, code: str, **_: Any) -> str:
        self.executed.append(code)
        return "result"

    def ping(self, timeout: float = 5.0) -> bool:
        return True

    def reset(self) -> None:
        self.was_reset = True


def _install(
    monkeypatch: pytest.MonkeyPatch, container: Any, error: Exception | None = None
) -> _FakeDocker:
    fake = _FakeDocker(container, error)
    errors = type(
        "errors", (), {"DockerException": RuntimeError, "ImageNotFound": FileNotFoundError}
    )
    monkeypatch.setitem(sys.modules, "docker", fake)
    monkeypatch.setitem(sys.modules, "docker.errors", errors)
    monkeypatch.setattr(mod, "ReplClient", _FakeRepl)
    monkeypatch.setattr(mod, "STARTUP_TIMEOUT_SEC", 1.0)
    return fake


# -- ports --------------------------------------------------------------


def test_a_free_port_is_a_real_unused_port() -> None:
    # Asking the kernel beats scanning upward: two sandboxes started at the
    # same moment cannot be handed the same number.
    assert 1024 < free_port() < 65536


def test_two_sandboxes_do_not_share_a_port() -> None:
    assert Sandbox().host_port != Sandbox().host_port


# -- startup ------------------------------------------------------------


def test_a_ready_container_connects_the_repl(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    _install(monkeypatch, _FakeContainer(["REPL_READY 0.0.0.0:8899"]))
    box = Sandbox()

    # Act
    box.start()

    # Assert
    assert box.repl is not None
    assert box.repl.connected is True


def test_a_container_that_dies_during_startup_is_reported_not_waited_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The old executor could not tell a dead kernel from a slow one and waited
    # 606 seconds on a workload that takes about one.
    _install(monkeypatch, _FakeContainer(["Traceback: boom"], statuses=["exited"]))

    with pytest.raises(SandboxError, match="exited during startup"):
        Sandbox().start()


def test_the_startup_failure_includes_the_container_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, _FakeContainer(["ModuleNotFoundError: no biokit"], statuses=["exited"]))
    with pytest.raises(SandboxError, match="no biokit"):
        Sandbox().start()


def test_a_container_that_never_announces_itself_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, _FakeContainer(["still booting"]))
    with pytest.raises(SandboxError, match="did not become ready"):
        Sandbox().start()


def test_a_failed_start_does_not_leak_the_container(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange: a leaked container outlives the process.
    stuck = _FakeContainer(["still booting"])
    _install(monkeypatch, stuck)

    # Act
    with pytest.raises(SandboxError):
        Sandbox().start()

    # Assert
    assert stuck.removed is True


def test_a_missing_image_says_how_to_build_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, None, error=FileNotFoundError("no such image"))
    with pytest.raises(SandboxError, match=re.escape("docker build -f docker/coder.Dockerfile")):
        Sandbox().start()


def test_an_unreachable_daemon_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install(monkeypatch, None)

    def explode() -> None:
        raise RuntimeError("connection refused")

    monkeypatch.setattr(fake, "from_env", explode)
    with pytest.raises(SandboxError, match="Docker is not reachable"):
        Sandbox().start()


def test_starting_twice_is_a_no_op(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install(monkeypatch, _FakeContainer(["REPL_READY"]))
    box = Sandbox()
    box.start()
    first = box.repl
    box.start()
    assert box.repl is first
    assert fake.image is not None


# -- configuration ------------------------------------------------------


def test_the_repl_port_is_published_to_loopback_only(monkeypatch: pytest.MonkeyPatch) -> None:
    # Binding 0.0.0.0 would expose unauthenticated code execution to the LAN.
    fake = _install(monkeypatch, _FakeContainer(["REPL_READY"]))
    box = Sandbox()
    box.start()

    published = fake.run_kwargs["ports"]["8899/tcp"]
    assert published[0] == "127.0.0.1"
    assert published[1] == box.host_port


def test_the_workspace_is_mounted_read_write(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Act
    fake = _install(monkeypatch, _FakeContainer(["REPL_READY"]))
    Sandbox(SandboxConfig(workspace=tmp_path / "work")).start()

    # Assert — one shared directory is how specialists hand work over.
    mount = fake.run_kwargs["volumes"][str((tmp_path / "work").resolve())]
    assert mount == {"bind": "/workspace", "mode": "rw"}


def test_the_workspace_is_created_if_it_does_not_exist(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install(monkeypatch, _FakeContainer(["REPL_READY"]))
    target = tmp_path / "fresh" / "nested"
    Sandbox(SandboxConfig(workspace=target)).start()
    assert target.is_dir()


def test_no_workspace_means_no_workspace_mount(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install(monkeypatch, _FakeContainer(["REPL_READY"]))
    Sandbox(SandboxConfig(model_cache=tmp_path)).start()
    binds = {v["bind"] for v in fake.run_kwargs["volumes"].values()}
    assert binds == {mod.MODEL_CACHE_MOUNT, mod.TOOLBOX_MOUNT}


def test_model_weights_are_cached_on_the_host(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ESM-1b is 2.5GB and Boltz-2 about 1GB.

    Kept inside the container they die with it, so every run downloaded them
    again — minutes per compute-heavy benchmark case, spent on bytes the host
    already had.
    """
    fake = _install(monkeypatch, _FakeContainer(["REPL_READY"]))
    Sandbox(SandboxConfig(model_cache=tmp_path)).start()

    assert fake.run_kwargs["volumes"][str(tmp_path)] == {
        "bind": mod.MODEL_CACHE_MOUNT,
        "mode": "rw",
    }
    environment = fake.run_kwargs["environment"]
    assert environment["HF_HOME"] == f"{mod.MODEL_CACHE_MOUNT}/huggingface"
    assert environment["BOLTZ_CACHE"] == f"{mod.MODEL_CACHE_MOUNT}/boltz"
    # Docker would create a missing bind source as root, and the container
    # runs as the caller, so the directories have to exist first.
    assert (tmp_path / "huggingface").is_dir()
    assert (tmp_path / "boltz").is_dir()


def test_a_caller_can_override_a_cache_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install(monkeypatch, _FakeContainer(["REPL_READY"]))
    Sandbox(SandboxConfig(model_cache=tmp_path, environment={"HF_HOME": "/elsewhere"})).start()
    assert fake.run_kwargs["environment"]["HF_HOME"] == "/elsewhere"


def test_resource_limits_are_passed_through(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install(monkeypatch, _FakeContainer(["REPL_READY"]))
    Sandbox(SandboxConfig(memory_limit="2g", cpu_count=1.5)).start()
    assert fake.run_kwargs["mem_limit"] == "2g"
    assert fake.run_kwargs["nano_cpus"] == 1_500_000_000


def test_the_gpu_is_asked_for_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default asks, and the start copes if the host says no.

    It used to default to not asking, so every torch, ESM and Boltz workload
    ran on the CPU of a machine whose GPU was sitting idle. Asking costs
    nothing on a host without one: Docker refuses, and the sandbox starts
    again without the request.
    """
    fake = _install(monkeypatch, _FakeContainer(["REPL_READY"]))
    Sandbox(SandboxConfig(gpus=True)).start()
    assert fake.run_kwargs["device_requests"]
    assert "device_requests" in SandboxConfig().host_config(1234)
    assert "device_requests" not in SandboxConfig(gpus="off").host_config(1234)


def test_the_container_is_not_auto_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    # Auto-remove destroys the logs needed to explain a crash.
    fake = _install(monkeypatch, _FakeContainer(["REPL_READY"]))
    Sandbox().start()
    assert fake.run_kwargs["auto_remove"] is False


# -- running and stopping -----------------------------------------------


def test_executing_before_starting_is_refused() -> None:
    with pytest.raises(SandboxError, match="not running"):
        Sandbox().execute("print(1)")


def test_resetting_before_starting_is_refused() -> None:
    with pytest.raises(SandboxError, match="not running"):
        Sandbox().reset()


def test_code_reaches_the_repl(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _FakeContainer(["REPL_READY"]))
    box = Sandbox()
    box.start()
    box.execute("import biokit")
    assert box.repl.executed == ["import biokit"]


def test_reset_clears_the_namespace_without_restarting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Keeping the container means the workspace files survive a retry.
    _install(monkeypatch, _FakeContainer(["REPL_READY"]))
    box = Sandbox()
    box.start()
    container = box.container
    box.reset()
    assert box.repl.was_reset is True
    assert box.container is container


def test_a_stopped_sandbox_is_not_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _FakeContainer(["REPL_READY"]))
    box = Sandbox()
    box.start()
    assert box.alive() is True
    box.close()
    assert box.alive() is False


def test_closing_stops_and_removes_the_container(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_container = _FakeContainer(["REPL_READY"])
    _install(monkeypatch, fake_container)
    box = Sandbox()
    box.start()
    box.close()
    assert fake_container.stopped is True
    assert fake_container.removed is True


def test_closing_twice_is_harmless(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _FakeContainer(["REPL_READY"]))
    box = Sandbox()
    box.start()
    box.close()
    box.close()


def test_the_context_manager_cleans_up_on_an_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    fake_container = _FakeContainer(["REPL_READY"])
    _install(monkeypatch, fake_container)

    # Act
    def _enter_and_fail() -> None:
        with Sandbox() as box:
            assert box.alive()
            raise ZeroDivisionError

    with pytest.raises(ZeroDivisionError):
        _enter_and_fail()

    # Assert
    assert fake_container.removed is True


def test_the_convenience_helper_wires_up_a_workspace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = _install(monkeypatch, _FakeContainer(["REPL_READY"]))
    with mod.sandbox(tmp_path, image="custom:tag", environment={"K": "v"}):
        pass
    assert fake.image == "custom:tag"
    assert fake.run_kwargs["environment"]["K"] == "v"


# -- file ownership -----------------------------------------------------


def test_the_container_runs_as_the_calling_user_by_default() -> None:
    # Left at the image's default the container runs as root, and every file
    # the agent writes into the mounted workspace comes back root-owned — the
    # person who started the run then cannot delete their own results.
    config = SandboxConfig()

    # Act
    options = config.host_config(host_port=9000)

    # Assert
    assert options["user"] == f"{os.getuid()}:{os.getgid()}"


def test_an_explicit_user_is_honoured() -> None:
    # Arrange
    config = SandboxConfig(user="1000:1000")

    # Act / Assert
    assert config.host_config(host_port=9000)["user"] == "1000:1000"


class TestToolboxMount:
    """The library the agents extend must outlive the container.

    A tool published during a run is written inside the sandbox. Without a
    mount it dies with the container, so the next run re-derives it -- which
    is the cost the toolbox exists to remove.
    """

    def test_the_toolbox_is_mounted_writable(self, tmp_path: Path) -> None:
        config = SandboxConfig(toolbox=tmp_path / "toolbox")

        volumes = config.host_config(host_port=1)["volumes"]

        assert volumes[str((tmp_path / "toolbox").resolve())] == {
            "bind": TOOLBOX_MOUNT,
            "mode": "rw",
        }

    def test_the_toolbox_is_importable_inside(self, tmp_path: Path) -> None:
        """Its parent goes on PYTHONPATH, so `import toolbox.x` resolves."""
        config = SandboxConfig(toolbox=tmp_path / "toolbox")

        environment = config.host_config(host_port=1)["environment"]

        assert TOOLBOX_MOUNT in environment["BIOAGENTS_TOOLBOX"]
        assert str(Path(TOOLBOX_MOUNT).parent) in environment["PYTHONPATH"]

    def test_the_directory_is_made_on_the_host(self, tmp_path: Path) -> None:
        """Docker would create a bind source as root; the container is not."""
        config = SandboxConfig(toolbox=tmp_path / "toolbox")

        config.host_config(host_port=1)

        assert (tmp_path / "toolbox").is_dir()


class TestSharedMemory:
    """Docker gives a container 64 MiB of /dev/shm and the sandbox took it.

    PyTorch's DataLoader passes tensors between its worker processes through
    shared memory, and at 64 MiB it does not fail: it parks. Every thread on
    a futex, the GPU at idle power, no error, no timeout, nothing on stdout.
    A 329-residue co-fold sat like that for seventeen minutes, and finished
    in 85 seconds once this was raised -- same image, same kernels, same
    weights, one flag.

    It is not a Boltz problem. Any agent that writes a training loop with
    workers hits it, which is most of what this sandbox exists to run.
    """

    def test_the_container_gets_more_than_dockers_default(self) -> None:
        options = SandboxConfig().host_config(host_port=9000)

        assert "shm_size" in options
        assert _bytes(options["shm_size"]) > _bytes("64m")

    def test_it_can_be_raised_for_a_bigger_workload(self) -> None:
        options = SandboxConfig(shm_size="16g").host_config(host_port=9000)

        assert options["shm_size"] == "16g"


def _bytes(size: str) -> int:
    units = {"b": 1, "k": 1024, "m": 1024**2, "g": 1024**3}
    return int(size[:-1]) * units[size[-1].lower()]


# -- session isolation, logs, ping failure, and non-GPU Docker errors ---


def test_describe_torch_build_ignores_lines_without_equals() -> None:
    """Blank or comment lines in /etc/bioagents-torch-build must not break parsing."""
    # Act
    build = mod.describe_torch_build("# header\n\nversion=2.6.0\ncuda=12.4\narch=sm_80;sm_90\n")

    # Assert
    assert build.version == "2.6.0"
    assert build.cuda == "12.4"
    assert build.architectures == ("sm_80", "sm_90")


def test_non_gpu_docker_errors_are_wrapped_as_sandbox_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Docker start error unrelated to GPUs must not be mistaken for a
    missing-GPU refusal, whether GPUs are auto or off."""
    # Arrange: auto mode with a non-GPU DockerException
    mod.forget_gpu_refusal()
    _install(monkeypatch, _FakeContainer([]), error=RuntimeError("port already allocated"))
    monkeypatch.setenv("BIOAGENTS_GPUS", "auto")

    # Act / Assert
    with pytest.raises(SandboxError, match="could not start the sandbox container"):
        Sandbox().start()

    # Arrange: off mode with any DockerException
    monkeypatch.setenv("BIOAGENTS_GPUS", "off")
    with pytest.raises(SandboxError, match="port already allocated"):
        Sandbox().start()


def test_logs_returns_empty_before_start_and_when_docker_logs_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Diagnosing a broken container must never raise out of logs()."""
    # Arrange / Act / Assert: before start
    box = Sandbox()
    assert box.logs() == ""

    # Arrange: container.logs raises
    class _UnreadableLogsContainer(_FakeContainer):
        def logs(self, tail: int = 100) -> bytes:
            raise OSError("container gone")

    box.container = _UnreadableLogsContainer([])
    assert box.logs() == ""


def test_session_requires_a_running_sandbox_and_closes_its_own_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each node gets an isolated ReplClient via session(), which closes on exit."""
    # Act / Assert: calling session() before start() fails loudly
    unstarted = Sandbox()
    with pytest.raises(SandboxError, match="not running"), unstarted.session():
        pass

    # Arrange: started sandbox
    _install(monkeypatch, _FakeContainer(["REPL_READY"]))
    box = Sandbox()
    box.start()

    # Act
    with box.session() as client:
        assert client is not box.repl
        assert client.connected is True
        assert client.closed is False

    # Assert: session client was closed on exit, main repl stays open
    assert client.closed is True
    assert box.repl is not None
    assert box.repl.closed is False
    box.close()


def test_alive_returns_false_when_repl_ping_raises_repl_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dead REPL connection raising ReplError must report alive() == False."""
    from bioagents.sandbox.repl.client import ReplError

    # Arrange
    _install(monkeypatch, _FakeContainer(["REPL_READY"]))
    box = Sandbox()
    box.start()
    assert box.repl is not None
    monkeypatch.setattr(box.repl, "ping", lambda: (_ for _ in ()).throw(ReplError("closed")))

    # Act / Assert
    assert box.alive() is False
    box.close()


def test_host_config_clamps_nano_cpus_to_host_cpu_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Docker refuses nano_cpus above the host's core count (HTTP 400 on 2-CPU runners)."""
    # Fewer host CPUs than requested -> clamped to host count.
    monkeypatch.setattr(mod.os, "cpu_count", lambda: 2)
    cfg_small = SandboxConfig(
        cpu_count=4.0, model_cache=tmp_path / "m", toolbox=tmp_path / "t"
    ).host_config(10000)
    assert cfg_small["nano_cpus"] == 2_000_000_000

    # More host CPUs than requested -> keeps requested cpu_count.
    monkeypatch.setattr(mod.os, "cpu_count", lambda: 8)
    cfg_large = SandboxConfig(
        cpu_count=4.0, model_cache=tmp_path / "m", toolbox=tmp_path / "t"
    ).host_config(10000)
    assert cfg_large["nano_cpus"] == 4_000_000_000

    # Unknown host CPU count -> falls back to requested cpu_count.
    monkeypatch.setattr(mod.os, "cpu_count", lambda: None)
    cfg_unknown = SandboxConfig(
        cpu_count=3.5, model_cache=tmp_path / "m", toolbox=tmp_path / "t"
    ).host_config(10000)
    assert cfg_unknown["nano_cpus"] == 3_500_000_000


def test_host_config_mounts_crossbar_socket_dir_when_configured(tmp_path: Path) -> None:
    sock_dir = tmp_path / "cb_sock"
    sock_dir.mkdir()

    with_proxy = SandboxConfig(
        model_cache=tmp_path / "m",
        toolbox=tmp_path / "t",
        crossbar_socket_dir=sock_dir,
    ).host_config(10000)
    assert with_proxy["volumes"][str(sock_dir.resolve())] == {
        "bind": mod.CROSSBAR_SOCKET_MOUNT,
        "mode": "rw",
    }
    assert with_proxy["environment"]["CROSSBAR_SOCKET"] == mod.CROSSBAR_SOCKET_PATH

    without_proxy = SandboxConfig(
        model_cache=tmp_path / "m",
        toolbox=tmp_path / "t",
    ).host_config(10000)
    assert "CROSSBAR_SOCKET" not in without_proxy["environment"]
    assert str(sock_dir.resolve()) not in without_proxy["volumes"]
