"""What an image's torch can actually do, recorded at build time.

A sandbox image built without ``TORCH_INDEX_URL`` gets the CPU wheel --
the documented, portable default. It installs cleanly, every container
starts, Docker hands over the GPU when asked, and nothing says a word
until an agent calls ``torch.cuda.is_available()`` and gets False. On the
run that motivated this, that was 813 seconds and a co-folding job that
fell back to CPU, against 219 seconds for the same case on the image
before it.

The existing GPU handling answers a different question -- whether Docker
will *grant* a GPU -- and answers it well. This is about whether the image
could use one if it got it.
"""

from __future__ import annotations

import pytest

from bioagents.sandbox.container import (
    TorchBuild,
    describe_torch_build,
    forget_torch_reports,
    report_torch_build,
)


class TestReadingWhatTheImageRecorded:
    def test_a_cuda_build_is_reported_as_usable(self) -> None:
        build = describe_torch_build("version=2.14.1+cu130\ncuda=13.0\narch=sm_90;sm_120\n")

        assert build.version == "2.14.1+cu130"
        assert build.cuda == "13.0"
        assert build.is_cuda
        assert "sm_120" in build.architectures

    def test_a_cpu_build_is_reported_as_not_usable(self) -> None:
        build = describe_torch_build("version=2.14.1+cpu\ncuda=\narch=\n")

        assert not build.is_cuda
        assert build.architectures == ()

    def test_a_missing_record_is_unknown_not_a_crash(self) -> None:
        # Images built before this was recorded must still run.
        build = describe_torch_build("")

        assert build.version == ""
        assert not build.is_cuda
        assert "unknown" in build.render().lower()

    def test_render_names_the_problem_for_a_cpu_image(self) -> None:
        build = describe_torch_build("version=2.14.1+cpu\ncuda=\narch=\n")

        rendered = build.render()

        assert "2.14.1+cpu" in rendered
        assert "no GPU" in rendered or "CPU" in rendered

    def test_render_names_the_architectures_for_a_cuda_image(self) -> None:
        build = describe_torch_build("version=2.14.1+cu130\ncuda=13.0\narch=sm_120\n")

        assert "sm_120" in build.render()

    def test_unknown_keys_are_ignored(self) -> None:
        # The file may gain fields; an older reader must not fall over.
        build = describe_torch_build("version=2.1+cu130\ncuda=13.0\narch=sm_120\nextra=x\n")

        assert build.is_cuda

    @pytest.mark.parametrize("capability", ["sm_120", "sm_90"])
    def test_supports_says_whether_a_card_is_covered(self, capability: str) -> None:
        build = describe_torch_build("version=2.14.1+cu130\ncuda=13.0\narch=sm_90;sm_120\n")

        assert build.supports(capability)

    def test_a_wheel_predating_the_card_does_not_support_it(self) -> None:
        # The failure the README warns about: installs cleanly, reports
        # cuda available, dies on the first kernel launch.
        build = describe_torch_build("version=2.4.0+cu121\ncuda=12.1\narch=sm_80;sm_90\n")

        assert build.is_cuda
        assert not build.supports("sm_120")


class TestTorchBuildIsPlainData:
    def test_it_can_be_built_directly(self) -> None:
        build = TorchBuild(version="2.14.1+cu130", cuda="13.0", architectures=("sm_120",))

        assert build.is_cuda
        assert build.supports("sm_120")


class _FakeExec:
    def __init__(self, output: bytes, exit_code: int = 0, boom: bool = False) -> None:
        self.output, self.exit_code, self.boom = output, exit_code, boom
        self.calls = 0

    def exec_run(self, cmd: object) -> object:
        self.calls += 1
        if self.boom:
            raise RuntimeError("container went away")
        return type("R", (), {"exit_code": self.exit_code, "output": self.output})()


class TestReportingItOncePerImage:
    """A diagnostic that costs a run is not a diagnostic.

    It is read from the container that is already up, logged once per
    image per process, and every failure is swallowed: an image without
    the file, a container that died, a docker client that refuses. None of
    those are reasons to fail a run that is otherwise fine.
    """

    def setup_method(self) -> None:
        forget_torch_reports()

    def test_it_logs_what_the_image_recorded(self, caplog: pytest.LogCaptureFixture) -> None:
        container = _FakeExec(b"version=2.14.1+cu130\ncuda=13.0\narch=sm_120\n")

        with caplog.at_level("INFO"):
            report_torch_build(container, "img:v2")

        assert "2.14.1+cu130" in caplog.text
        assert "sm_120" in caplog.text

    def test_a_cpu_image_is_called_out(self, caplog: pytest.LogCaptureFixture) -> None:
        container = _FakeExec(b"version=2.14.1+cpu\ncuda=\narch=\n")

        with caplog.at_level("INFO"):
            report_torch_build(container, "img:v2")

        assert "CPU only" in caplog.text

    def test_the_same_image_is_only_read_once(self) -> None:
        container = _FakeExec(b"version=2.14.1+cu130\ncuda=13.0\narch=sm_120\n")

        report_torch_build(container, "img:v2")
        report_torch_build(container, "img:v2")
        report_torch_build(container, "img:v2")

        assert container.calls == 1

    def test_a_different_image_is_read_again(self) -> None:
        container = _FakeExec(b"version=2.14.1+cu130\ncuda=13.0\narch=sm_120\n")

        report_torch_build(container, "img:v2")
        report_torch_build(container, "other:v3")

        assert container.calls == 2

    def test_a_container_that_fails_does_not_raise(self) -> None:
        report_torch_build(_FakeExec(b"", boom=True), "img:v2")

    def test_a_nonzero_exit_is_ignored(self) -> None:
        # An image built before the record existed has no such file.
        report_torch_build(_FakeExec(b"cat: not found", exit_code=1), "img:v2")
