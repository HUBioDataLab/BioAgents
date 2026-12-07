"""Tests for the in-container REPL server's protocol handling and plumbing.

``test_sandbox_repl.py`` drives the server through a real client, which covers
the happy paths. What it does not cover is what the server does when the host
sends something it did not expect, and the stream plumbing underneath -- which
is the part that once delivered one node's prints to another node.

The handler is exercised through a pair of in-memory pipes rather than a socket,
so these cases cost nothing and do not depend on timing.
"""

from __future__ import annotations

import io
import json
import socketserver
import sys
import threading
from typing import TYPE_CHECKING, Any, ClassVar

import pytest

from bioagents.sandbox.repl import server as srv
from bioagents.sandbox.repl.protocol import Frame, Op, Status, encode

if TYPE_CHECKING:
    from collections.abc import Iterator


def _run_handler(*requests: dict[str, Any]) -> list[dict[str, Any]]:
    """Feed *requests* to one handler over in-memory files; return its frames.

    ``_Handler`` reads from ``self.rfile`` and writes to ``self.wfile``, so a
    pair of BytesIO objects is a complete stand-in for a connection -- without
    a socket, a port, or a thread to join.
    """
    handler = srv._Handler.__new__(srv._Handler)
    handler.rfile = io.BytesIO(b"".join(encode(request) for request in requests))
    handler.wfile = io.BytesIO()
    handler.server = type("FakeServer", (), {"shutdown_requested": False})()  # type: ignore[assignment]  # test double
    handler.session = srv.ReplSession()
    handler.handle()
    handler.wfile.seek(0)
    return [json.loads(line) for line in handler.wfile.read().splitlines() if line.strip()]


def _results(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [frame for frame in frames if frame.get("type") == Frame.RESULT]


@pytest.fixture(autouse=True)
def _streams_are_handed_back() -> Iterator[None]:
    """Any test here may install the routers; none may leave them installed.

    They replace ``sys.stdout`` process-wide, and a leaked router would eat
    the output of every later test in the session.
    """
    out, err = sys.stdout, sys.stderr
    try:
        yield
    finally:
        srv.uninstall_routers()
        sys.stdout, sys.stderr = out, err


# --------------------------------------------------------------------------
# Requests the host should not send, and what comes back
# --------------------------------------------------------------------------


def test_a_malformed_request_is_answered_rather_than_dropping_the_connection() -> None:
    """A dropped connection costs the namespace. A bad line costs one frame."""
    # Arrange
    handler = srv._Handler.__new__(srv._Handler)
    handler.rfile = io.BytesIO(b"{not json\n" + encode({"op": Op.PING, "id": "after"}))
    handler.wfile = io.BytesIO()
    handler.server = type("FakeServer", (), {"shutdown_requested": False})()  # type: ignore[assignment]  # test double
    handler.session = srv.ReplSession()

    # Act
    handler.handle()
    handler.wfile.seek(0)
    frames = [json.loads(line) for line in handler.wfile.read().splitlines() if line.strip()]

    # Assert
    assert frames[0]["status"] == Status.ERROR
    assert "Malformed request frame" in frames[0]["traceback"]
    assert frames[1] == {"type": Frame.PONG, "id": "after"}, "the connection survives"


def test_a_blank_line_is_skipped_without_an_answer() -> None:
    """Keepalive newlines must not each produce an error frame."""
    # Arrange
    handler = srv._Handler.__new__(srv._Handler)
    handler.rfile = io.BytesIO(b"\n  \n" + encode({"op": Op.PING, "id": "x"}))
    handler.wfile = io.BytesIO()
    handler.server = type("FakeServer", (), {"shutdown_requested": False})()  # type: ignore[assignment]  # test double
    handler.session = srv.ReplSession()

    # Act
    handler.handle()
    handler.wfile.seek(0)
    frames = [json.loads(line) for line in handler.wfile.read().splitlines() if line.strip()]

    # Assert
    assert frames == [{"type": Frame.PONG, "id": "x"}]


def test_an_unknown_op_is_refused_by_name_and_keeps_the_id() -> None:
    """Without the id the client cannot match the error to its request, and
    waits out its whole budget for a result that already came back."""
    # Act
    frames = _run_handler({"op": "evaluate", "id": "req-1"})

    # Assert
    assert frames == [
        {
            "type": Frame.RESULT,
            "id": "req-1",
            "status": Status.ERROR,
            "traceback": "Unknown op: 'evaluate'",
        }
    ]


def test_a_request_with_no_op_at_all_is_refused_rather_than_executed() -> None:
    """Defaulting a missing op to exec would run whatever happened to be in
    the frame."""
    # Act
    frames = _run_handler({"id": "req-1", "code": "raise SystemExit(1)"})

    # Assert
    assert _results(frames)[0]["status"] == Status.ERROR
    assert "Unknown op: None" in _results(frames)[0]["traceback"]


def test_a_shutdown_request_is_acknowledged_and_then_asked_for() -> None:
    """The host needs the acknowledgement before the server stops reading."""
    # Arrange
    handler = srv._Handler.__new__(srv._Handler)
    handler.rfile = io.BytesIO(
        encode({"op": Op.SHUTDOWN, "id": "bye"}) + encode({"op": Op.PING, "id": "late"})
    )
    handler.wfile = io.BytesIO()
    server = type("FakeServer", (), {"shutdown_requested": False})()
    handler.server = server  # type: ignore[assignment]  # test double
    handler.session = srv.ReplSession()

    # Act
    handler.handle()
    handler.wfile.seek(0)
    frames = [json.loads(line) for line in handler.wfile.read().splitlines() if line.strip()]

    # Assert
    assert frames == [{"type": Frame.RESULT, "id": "bye", "status": Status.OK}]
    assert server.shutdown_requested is True
    assert len(frames) == 1, "nothing is served after the shutdown is acknowledged"


def test_an_exec_with_no_code_runs_an_empty_cell_rather_than_failing() -> None:
    """An empty cell is a legal cell; it must not look like a crash."""
    # Act
    frames = _run_handler({"op": Op.EXEC, "id": "e1"})

    # Assert
    result = _results(frames)[0]
    assert result["status"] == Status.OK
    assert result["value"] is None
    assert result["id"] == "e1"
    assert result["elapsed"] >= 0


def test_a_result_frame_always_carries_the_id_of_the_request_it_answers() -> None:
    """The client refuses a result addressed to somebody else; an unlabelled
    one would be refused the same way."""
    # Act
    frames = _run_handler({"op": Op.EXEC, "id": "e1", "code": "print('hi')\n1 + 1"})

    # Assert
    assert all(frame["id"] == "e1" for frame in frames)
    assert _results(frames)[0]["value"] == 2


def test_a_write_to_a_closed_client_is_swallowed_rather_than_killing_the_cell() -> None:
    """The host may walk away mid-cell. The cell's own work is unaffected and
    must not be ended by a broken pipe on the way out."""

    # Arrange
    class BrokenPipe(io.BytesIO):
        def write(self, data: Any) -> int:
            raise BrokenPipeError("host went away")

    handler = srv._Handler.__new__(srv._Handler)
    handler.rfile = io.BytesIO(encode({"op": Op.PING, "id": "x"}))
    handler.wfile = BrokenPipe()
    handler.server = type("FakeServer", (), {"shutdown_requested": False})()  # type: ignore[assignment]  # test double
    handler.session = srv.ReplSession()

    # Act / Assert — no exception escapes.
    handler.handle()


# --------------------------------------------------------------------------
# The session: what a cell may and may not do
# --------------------------------------------------------------------------


def test_a_cell_that_calls_sys_exit_is_reported_rather_than_killing_the_server() -> None:
    """SystemExit is a BaseException. Catching only Exception would let one
    agent's stray exit() take down the interpreter and the namespace."""
    # Arrange
    session = srv.ReplSession()

    # Act
    result = session.execute("raise SystemExit(3)", lambda _frame: None)

    # Assert
    assert result["status"] == Status.ERROR
    assert "SystemExit" in result["traceback"]


def test_a_cell_that_raises_keyboard_interrupt_is_also_contained() -> None:
    """Same reason: a BaseException from user code is still user code."""
    # Arrange
    session = srv.ReplSession()

    # Act
    result = session.execute("raise KeyboardInterrupt()", lambda _frame: None)

    # Assert
    assert result["status"] == Status.ERROR


def test_resetting_restores_the_final_answer_helper_along_with_the_namespace() -> None:
    """A reset that cleared the builtins would leave the next cell unable to
    answer at all."""
    # Arrange
    session = srv.ReplSession()
    session.execute("x = 1", lambda _frame: None)

    # Act
    session.reset()

    # Assert
    assert "x" not in session.namespace
    assert callable(session.namespace["final_answer"])
    assert session.namespace["__name__"] == "__sandbox__"


def test_an_empty_cell_evaluates_to_nothing_without_touching_the_namespace() -> None:
    """``tree.body`` is empty, so there is no trailing expression to evaluate."""
    # Arrange
    session = srv.ReplSession()
    before = dict(session.namespace)

    # Act
    result = session.execute("# just a comment\n", lambda _frame: None)

    # Assert
    assert result["status"] == Status.OK
    assert result["value"] is None
    assert session.namespace.keys() == before.keys()


def test_a_trailing_expression_sees_the_statements_above_it() -> None:
    """The notebook contract: the head runs, then the tail is evaluated."""
    # Arrange
    session = srv.ReplSession()

    # Act
    result = session.execute("a = 2\nb = 3\na * b", lambda _frame: None)

    # Assert
    assert result["value"] == 6


def test_a_final_answer_ends_the_cell_with_its_value() -> None:
    # Arrange
    session = srv.ReplSession()

    # Act
    result = session.execute("final_answer({'score': -9.4})", lambda _frame: None)

    # Assert
    assert result["status"] == Status.FINAL_ANSWER
    assert result["value"] == {"score": -9.4}


# --------------------------------------------------------------------------
# Stream routing
# --------------------------------------------------------------------------


def test_a_forwarder_emits_nothing_for_an_empty_write() -> None:
    """``print()`` writes the empty string separately; a frame per empty write
    doubles the frame count of every chatty cell."""
    # Arrange
    emitted: list[dict[str, Any]] = []
    forwarder = srv._StreamForwarder(emitted.append, Frame.STDOUT)

    # Act
    written = forwarder.write("")

    # Assert
    assert emitted == []
    assert written == 0


def test_a_forwarder_reports_itself_writable_and_flushable() -> None:
    """``print`` checks both; a stream that denies them is not usable as one."""
    # Arrange
    forwarder = srv._StreamForwarder(lambda _frame: None, Frame.STDOUT)

    # Act / Assert
    assert forwarder.writable() is True
    assert forwarder.flush() is None


def test_a_write_from_a_thread_with_no_cell_falls_through_to_the_real_stream() -> None:
    """A background thread started by user code must not have its prints
    attributed to whichever node happens to be executing."""
    # Arrange
    fallback = io.StringIO()
    router = srv._ThreadRoutedStream(fallback)

    # Act
    written = router.write("stray output\n")

    # Assert
    assert fallback.getvalue() == "stray output\n"
    assert written == len("stray output\n")


def test_a_router_reports_itself_writable_and_flushable() -> None:
    # Arrange
    router = srv._ThreadRoutedStream(io.StringIO())

    # Act / Assert
    assert router.writable() is True
    assert router.flush() is None


def test_each_thread_keeps_its_own_cell_even_while_another_is_printing() -> None:
    """The bug this design replaced: ``redirect_stdout`` is process-wide, so
    two cells each installed a forwarder and the last one won."""
    # Arrange
    fallback = io.StringIO()
    router = srv._ThreadRoutedStream(fallback)
    first: list[dict[str, Any]] = []
    second: list[dict[str, Any]] = []
    both_routed = threading.Barrier(2)

    def run(collected: list[dict[str, Any]], text: str) -> None:
        forwarder = srv._StreamForwarder(collected.append, Frame.STDOUT)
        with router.routed_to(forwarder):
            both_routed.wait(timeout=5)
            router.write(text)

    # Act
    threads = [
        threading.Thread(target=run, args=(first, "node one")),
        threading.Thread(target=run, args=(second, "node two")),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    # Assert
    assert [frame["data"] for frame in first] == ["node one"]
    assert [frame["data"] for frame in second] == ["node two"]
    assert fallback.getvalue() == ""


def test_routing_is_restored_when_a_cell_ends() -> None:
    """Nested or sequential cells must not leave the previous one installed."""
    # Arrange
    fallback = io.StringIO()
    router = srv._ThreadRoutedStream(fallback)
    collected: list[dict[str, Any]] = []

    # Act
    with router.routed_to(srv._StreamForwarder(collected.append, Frame.STDOUT)):
        router.write("inside")
    router.write("outside")

    # Assert
    assert [frame["data"] for frame in collected] == ["inside"]
    assert fallback.getvalue() == "outside"


def test_installing_the_routers_is_idempotent_and_keeps_the_real_stream() -> None:
    """It is called again before every cell, because anything in the process
    may have replaced the streams since."""
    # Arrange
    original = sys.stdout

    # Act
    srv.install_routers()
    first_fallback = srv.STDOUT_ROUTER._fallback
    srv.install_routers()

    # Assert
    assert sys.stdout is srv.STDOUT_ROUTER
    assert sys.stderr is srv.STDERR_ROUTER
    assert first_fallback is original
    assert srv.STDOUT_ROUTER._fallback is original, "a second install must not nest the router"


def test_uninstalling_hands_the_process_streams_back() -> None:
    """A leaked router eats the output of everything that runs afterwards."""
    # Arrange
    original_out, original_err = sys.stdout, sys.stderr
    srv.install_routers()

    # Act
    srv.uninstall_routers()

    # Assert
    assert sys.stdout is original_out
    assert sys.stderr is original_err


def test_uninstalling_when_nothing_was_installed_is_harmless() -> None:
    """Called from ``server_close``, which also runs on a failed startup."""
    # Arrange
    original = sys.stdout
    srv.uninstall_routers()

    # Act
    srv.uninstall_routers()

    # Assert
    assert sys.stdout is original


# --------------------------------------------------------------------------
# The command-line entrypoint
# --------------------------------------------------------------------------


class _ImmediateServer:
    """Stands in for ReplServer: records its address, then returns at once."""

    instances: ClassVar[list[_ImmediateServer]] = []

    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port
        self.poll_intervals: list[float] = []
        self.closed = False
        self.raise_on_serve: BaseException | None = None
        _ImmediateServer.instances.append(self)

    def serve_forever(self, poll_interval: float = 0.5) -> None:
        self.poll_intervals.append(poll_interval)
        if self.raise_on_serve is not None:
            raise self.raise_on_serve

    def server_close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_server(monkeypatch: pytest.MonkeyPatch) -> list[_ImmediateServer]:
    _ImmediateServer.instances = []
    monkeypatch.setattr(srv, "ReplServer", _ImmediateServer)
    return _ImmediateServer.instances


def test_the_entrypoint_announces_readiness_on_a_line_the_host_can_wait_for(
    fake_server: list[_ImmediateServer], capsys: pytest.CaptureFixture[str]
) -> None:
    """The host waits for this line instead of polling the port, which is how
    a container start stopped costing a fixed sleep."""
    # Act
    exit_code = srv.main(["--host", "127.0.0.1", "--port", "9100"])

    # Assert
    assert exit_code == 0
    assert "REPL_READY 127.0.0.1:9100" in capsys.readouterr().out
    assert fake_server[0].host == "127.0.0.1"
    assert fake_server[0].port == 9100


def test_the_entrypoint_defaults_to_every_interface_on_the_documented_port(
    fake_server: list[_ImmediateServer], capsys: pytest.CaptureFixture[str]
) -> None:
    """It listens inside its own container; the runtime publishes the port to
    the host loopback only. A default of 127.0.0.1 would be unreachable."""
    # Act
    srv.main([])

    # Assert
    assert fake_server[0].host == "0.0.0.0"
    assert fake_server[0].port == 8899
    capsys.readouterr()


def test_the_entrypoint_closes_the_server_on_the_way_out(
    fake_server: list[_ImmediateServer], capsys: pytest.CaptureFixture[str]
) -> None:
    """Otherwise the port stays bound and the next container cannot start."""
    # Act
    srv.main([])

    # Assert
    assert fake_server[0].closed is True
    capsys.readouterr()


def test_a_ctrl_c_shuts_the_server_down_cleanly_rather_than_tracebacking(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Running it by hand is the documented way to debug the image."""

    # Arrange
    class Interrupting(_ImmediateServer):
        def serve_forever(self, poll_interval: float = 0.5) -> None:
            raise KeyboardInterrupt

    monkeypatch.setattr(srv, "ReplServer", Interrupting)
    _ImmediateServer.instances = []

    # Act
    exit_code = srv.main([])

    # Assert
    assert exit_code == 0
    assert _ImmediateServer.instances[0].closed is True
    capsys.readouterr()


def test_a_failure_while_closing_does_not_mask_the_exit_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The port may already be gone with the container; that is not an error
    worth failing the process over."""

    # Arrange
    class UncloseableServer(_ImmediateServer):
        def server_close(self) -> None:
            raise OSError("socket already gone")

    monkeypatch.setattr(srv, "ReplServer", UncloseableServer)

    # Act / Assert
    assert srv.main([]) == 0
    capsys.readouterr()


def test_the_server_is_threaded_so_one_wedged_cell_cannot_block_another() -> None:
    """Nodes run concurrently; a serialising server would make the
    scheduler's parallelism a queue."""
    # Act / Assert
    assert issubclass(srv.ReplServer, socketserver.ThreadingTCPServer)
    assert srv.ReplServer.daemon_threads is True
    assert srv.ReplServer.allow_reuse_address is True


def test_the_server_still_imports_when_copied_beside_protocol_py_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sandbox image copies ``server.py`` and ``protocol.py`` in on their
    own, without installing ``bioagents``. If the fallback import broke, the
    image would build happily and no container would ever start a REPL.
    """
    # Arrange: make the package import fail the way it does inside the image,
    # and offer a bare top-level ``protocol`` the way the copy does.
    import importlib.util

    from bioagents.sandbox.repl import protocol as real_protocol

    monkeypatch.setitem(sys.modules, "bioagents.sandbox.repl.protocol", None)
    monkeypatch.setitem(sys.modules, "protocol", real_protocol)
    spec = importlib.util.spec_from_file_location("repl_server_copied", srv.__file__)
    assert spec is not None
    assert spec.loader is not None
    copied = importlib.util.module_from_spec(spec)

    # Act
    spec.loader.exec_module(copied)

    # Assert
    assert copied.Status.OK == Status.OK
    assert copied.ReplSession().execute("1 + 1", lambda _frame: None)["value"] == 2
