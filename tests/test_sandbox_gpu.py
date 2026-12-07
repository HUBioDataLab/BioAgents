"""Asking for the GPU, and coping when the host cannot give one."""

from __future__ import annotations

from typing import Any

import pytest

from bioagents.sandbox.container import GPU_MODES, Sandbox, SandboxConfig, gpu_mode


def test_the_default_is_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BIOAGENTS_GPUS", raising=False)

    assert gpu_mode() == "auto"


@pytest.mark.parametrize("value", ["on", "off", "auto", "ON", " Auto "])
def test_the_environment_chooses_the_mode(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BIOAGENTS_GPUS", value)

    assert gpu_mode() in GPU_MODES


def test_an_unknown_mode_falls_back_to_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BIOAGENTS_GPUS", "yes-please")

    assert gpu_mode() == "auto"


def test_off_asks_for_no_device() -> None:
    options = SandboxConfig(gpus="off").host_config(1234)

    assert "device_requests" not in options


def test_on_asks_for_every_device() -> None:
    options = SandboxConfig(gpus="on").host_config(1234)

    assert options["device_requests"][0]["Count"] == -1


def test_auto_asks_too_and_lets_the_start_decide() -> None:
    # Asking and coping with the refusal beats probing the daemon: the probe
    # and the run can disagree, the refusal cannot.
    assert "device_requests" in SandboxConfig(gpus="auto").host_config(1234)


def test_true_and_false_still_work() -> None:
    assert "device_requests" in SandboxConfig(gpus=True).host_config(1)
    assert "device_requests" not in SandboxConfig(gpus=False).host_config(1)


class _Container:
    """A container whose start fails the way a GPU-less host's does."""

    def __init__(self, owner: _Containers, asked_for_gpu: bool) -> None:
        self.owner = owner
        self.asked_for_gpu = asked_for_gpu
        self.removed = False

    def start(self) -> None:
        from docker.errors import DockerException

        if self.owner.refuse_gpu and self.asked_for_gpu:
            raise DockerException("failed to discover GPU vendor from CDI: no known GPU vendor")

    def remove(self, force: bool = False) -> None:
        self.removed = True
        self.owner.removed.append(self)


class _Containers:
    """A Docker that refuses GPUs the way a host without the toolkit does."""

    def __init__(self, *, refuse_gpu: bool) -> None:
        self.refuse_gpu = refuse_gpu
        self.calls: list[dict[str, Any]] = []
        self.removed: list[_Container] = []

    def create(self, image: str, **options: Any) -> Any:
        self.calls.append(options)
        return _Container(self, "device_requests" in options)


def _sandbox(monkeypatch: pytest.MonkeyPatch, containers: _Containers, mode: str) -> Sandbox:
    import docker

    class _Client:
        containers = None

    client = _Client()
    client.containers = containers  # type: ignore[assignment]  # test double
    monkeypatch.setattr(docker, "from_env", lambda: client)

    box = Sandbox(SandboxConfig(gpus=mode))
    monkeypatch.setattr(box, "_await_ready", lambda: None)
    monkeypatch.setattr(box, "_connect_repl", lambda: None)
    return box


def test_auto_retries_without_the_gpu_when_the_host_refuses(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    containers = _Containers(refuse_gpu=True)
    box = _sandbox(monkeypatch, containers, "auto")

    box.start()

    assert len(containers.calls) == 2
    assert "device_requests" in containers.calls[0]
    assert "device_requests" not in containers.calls[1]
    assert "without a GPU" in caplog.text


def test_on_does_not_retry_because_the_caller_meant_it(monkeypatch: pytest.MonkeyPatch) -> None:
    from bioagents.sandbox.container import SandboxError

    containers = _Containers(refuse_gpu=True)
    box = _sandbox(monkeypatch, containers, "on")

    with pytest.raises(SandboxError, match="GPU"):
        box.start()

    assert len(containers.calls) == 1


def test_a_host_that_has_a_gpu_keeps_it(monkeypatch: pytest.MonkeyPatch) -> None:
    containers = _Containers(refuse_gpu=False)
    box = _sandbox(monkeypatch, containers, "auto")

    box.start()

    assert len(containers.calls) == 1
    assert "device_requests" in containers.calls[0]


def test_a_host_is_only_asked_for_a_gpu_it_does_not_have_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The refusal costs a create, a failed start and a remove — per sandbox.

    Whether the host can hand over a device is a property of the host, so a
    plan with six nodes was paying for the same answer six times and logging
    the same warning six times.
    """
    containers = _Containers(refuse_gpu=True)
    _sandbox(monkeypatch, containers, "auto").start()
    _sandbox(monkeypatch, containers, "auto").start()

    # One refused attempt in total, not one per sandbox.
    assert [c.asked_for_gpu for c in containers.removed] == [True]
    # Three creates: the refused one, its fallback, and the second sandbox —
    # which did not ask at all.
    assert ["device_requests" in call for call in containers.calls] == [True, False, False]


def test_the_container_left_by_a_refused_gpu_is_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Docker creates before it starts, so a failed start leaks a container."""
    containers = _Containers(refuse_gpu=True)
    box = _sandbox(monkeypatch, containers, "auto")

    box.start()

    assert [c.asked_for_gpu for c in containers.removed] == [True]
