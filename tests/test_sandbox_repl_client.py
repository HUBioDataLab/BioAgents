"""Transport-level tests for the host side of the sandbox REPL.

``test_sandbox_repl.py`` drives a real server over a real socket, which is the
right way to test the liveness contract and costs a few seconds a case. This
file covers the paths a healthy server never produces -- a half-written frame,
a connection that dies mid-cell, a result addressed to somebody else -- against
a scripted socket, so they cost nothing and are deterministic.

The failures here are the ones that corrupted results silently: a RESULT frame
belonging to another request, if accepted, hands one node another node's answer.
"""

from __future__ import annotations

import json
import re
import socket
from typing import Any

import pytest

from bioagents.sandbox.repl.client import (
    ReplBusy,
    ReplClient,
    ReplError,
    ReplSilenceTimeout,
)
from bioagents.sandbox.repl.protocol import Frame, Op, Status, encode


class FakeSocket:
    """A socket that serves scripted bytes and then goes quiet.

    Exhausting the script raises ``TimeoutError``, which is what a real socket
    does once ``settimeout`` expires -- so a test ends in silence rather than
    in an invented error.
    """

    def __init__(self, *chunks: bytes | Exception) -> None:
        self.chunks: list[bytes | Exception] = list(chunks)
        self.sent: list[bytes] = []
        self.timeouts: list[float] = []
        self.closed = False

    def sendall(self, data: bytes) -> None:
        self.sent.append(data)

    def settimeout(self, value: float) -> None:
        self.timeouts.append(value)

    def recv(self, _size: int) -> bytes:
        if not self.chunks:
            raise TimeoutError
        item = self.chunks.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self) -> None:
        self.closed = True

    @property
    def requests(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self.sent]


def _client(*chunks: bytes | Exception, silence_timeout: float = 0.05) -> ReplClient:
    client = ReplClient("127.0.0.1", 8899, silence_timeout=silence_timeout)
    client._sock = FakeSocket(*chunks)  # type: ignore[assignment]  # test double
    return client


def _sock(client: ReplClient) -> FakeSocket:
    return client._sock  # type: ignore[return-value]  # test double


def _frames(*frames: dict[str, Any]) -> bytes:
    return b"".join(encode(frame) for frame in frames)


# --------------------------------------------------------------------------
# Connecting
# --------------------------------------------------------------------------


def test_connecting_retries_while_the_container_is_still_coming_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The server is started with the container; the first few attempts
    legitimately fail, and giving up on them would fail every cold start."""
    # Arrange
    attempts: list[int] = []
    opened = FakeSocket()

    def flaky(address: tuple[str, int], timeout: float) -> FakeSocket:
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionRefusedError("not up yet")
        return opened

    monkeypatch.setattr(socket, "create_connection", flaky)
    monkeypatch.setattr("bioagents.sandbox.repl.client.time.sleep", lambda _: None)
    client = ReplClient("127.0.0.1", 8899)

    # Act
    client.connect()

    # Assert
    assert len(attempts) == 3
    assert client._sock is opened


def test_giving_up_on_the_connection_names_the_address_and_the_last_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """'Could not connect' without the port sends an operator to the logs of
    the wrong container."""
    # Arrange
    slept: list[float] = []
    monkeypatch.setattr(
        socket,
        "create_connection",
        lambda *_a, **_k: (_ for _ in ()).throw(ConnectionRefusedError("refused")),
    )
    monkeypatch.setattr("bioagents.sandbox.repl.client.time.sleep", slept.append)
    client = ReplClient("127.0.0.1", 9999)

    # Act / Assert
    with pytest.raises(
        ReplError, match=re.escape("Could not reach the REPL at 127.0.0.1:9999")
    ) as error:
        client.connect(retries=4, retry_delay=0.25)

    assert "refused" in str(error.value)
    assert slept == [0.25] * 4


def test_a_lost_connection_is_reported_as_having_taken_the_namespace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller's next move depends entirely on this flag: a lost
    interpreter means nothing it writes can help."""
    # Arrange
    monkeypatch.setattr(
        socket,
        "create_connection",
        lambda *_a, **_k: (_ for _ in ()).throw(ConnectionRefusedError("refused")),
    )
    monkeypatch.setattr("bioagents.sandbox.repl.client.time.sleep", lambda _: None)

    # Act / Assert
    with pytest.raises(ReplError) as error:
        ReplClient().connect(retries=1)

    assert error.value.interpreter_lost is True


def test_entering_the_context_manager_connects_once_and_exiting_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client reused across cells must not open a second connection: the
    server serialises per connection, and two would deadlock on each other."""
    # Arrange
    opened: list[FakeSocket] = []

    def connect(*_a: Any, **_k: Any) -> FakeSocket:
        opened.append(FakeSocket())
        return opened[-1]

    monkeypatch.setattr(socket, "create_connection", connect)

    # Act
    with ReplClient() as client, client:
        pass

    # Assert
    assert len(opened) == 1
    assert opened[0].closed is True


def test_closing_twice_is_harmless() -> None:
    """Teardown runs on both the happy and the failing path."""
    # Arrange
    client = _client()
    sock = _sock(client)

    # Act
    client.close()
    client.close()

    # Assert
    assert sock.closed is True
    assert client._sock is None


def test_using_a_client_that_was_never_connected_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Better than an AttributeError on None three frames later."""
    # Arrange
    client = ReplClient()

    # Act / Assert
    with pytest.raises(ReplError, match="not connected"):
        client.execute("print(1)")


def test_reading_from_a_client_that_was_closed_says_so() -> None:
    # Arrange
    client = _client()
    client.close()

    # Act / Assert
    with pytest.raises(ReplError, match="not connected"):
        client._next_frame(deadline=0.0)


# --------------------------------------------------------------------------
# Framing
# --------------------------------------------------------------------------


def test_blank_lines_between_frames_are_ignored() -> None:
    """A server flushing an empty write must not look like a protocol error."""
    # Arrange
    client = _client(b"\n   \n" + _frames({"type": Frame.PONG, "id": "a"}))

    # Act
    frame = client._next_frame(deadline=_deadline())

    # Assert
    assert frame == {"type": Frame.PONG, "id": "a"}


def test_a_frame_split_across_two_reads_is_reassembled() -> None:
    """TCP does not preserve message boundaries; a client that assumed it did
    would fail on exactly the large outputs it most needs to carry."""
    # Arrange
    payload = _frames({"type": Frame.STDOUT, "id": "a", "data": "x" * 100})
    client = _client(payload[:30], payload[30:])

    # Act
    frame = client._next_frame(deadline=_deadline())

    # Assert
    assert frame is not None
    assert frame["data"] == "x" * 100


def test_a_frame_that_is_not_json_is_reported_as_malformed() -> None:
    """Silently dropping it would leave the caller waiting for a result that
    was already sent and discarded."""
    # Arrange
    client = _client(b"not json at all\n")

    # Act / Assert
    with pytest.raises(ReplError, match="Malformed frame from the sandbox"):
        client._next_frame(deadline=_deadline())


def test_a_json_frame_that_is_not_an_object_is_reported_as_malformed() -> None:
    """``decode`` refuses a bare list; the client must turn that into its own
    error rather than letting a ValueError escape as something else."""
    # Arrange
    client = _client(b'["not", "an", "object"]\n')

    # Act / Assert
    with pytest.raises(ReplError, match="Malformed frame"):
        client._next_frame(deadline=_deadline())


def test_a_connection_that_drops_mid_cell_is_reported_not_treated_as_silence() -> None:
    """Silence means 'wedged, try something smaller'. A dropped connection
    means the interpreter is gone; the two deserve opposite responses."""
    # Arrange
    client = _client(ConnectionResetError("peer reset"))

    # Act / Assert
    with pytest.raises(ReplError, match="Sandbox REPL connection failed") as error:
        client._next_frame(deadline=_deadline())

    assert "peer reset" in str(error.value)


def test_a_server_that_closes_the_connection_is_reported_as_closed() -> None:
    """An empty read is EOF, not a frame boundary."""
    # Arrange
    client = _client(b"")

    # Act / Assert
    with pytest.raises(ReplError, match="Sandbox REPL closed the connection"):
        client._next_frame(deadline=_deadline())


def test_a_read_that_passes_its_deadline_returns_nothing_rather_than_raising() -> None:
    """``None`` is how the caller learns to apply its own timeout policy."""
    # Arrange
    client = _client()

    # Act / Assert
    assert client._next_frame(deadline=0.0) is None


def test_sending_on_a_broken_socket_is_reported_as_a_repl_failure() -> None:
    """A raw BrokenPipeError out of here is not something a caller can map
    onto 'the interpreter is gone'."""

    # Arrange
    class BrokenSocket(FakeSocket):
        def sendall(self, data: bytes) -> None:
            raise BrokenPipeError("pipe is gone")

    client = ReplClient()
    client._sock = BrokenSocket()  # type: ignore[assignment]  # test double

    # Act / Assert
    with pytest.raises(ReplError, match="Could not send to the sandbox REPL") as error:
        client.execute("print(1)")

    assert "pipe is gone" in str(error.value)


# --------------------------------------------------------------------------
# ping / reset
# --------------------------------------------------------------------------


def test_a_ping_that_is_answered_returns_true() -> None:
    # Arrange
    client = _client(_frames({"type": Frame.PONG, "id": "x"}))

    # Act / Assert
    assert client.ping(timeout=0.05) is True
    assert _sock(client).requests[0]["op"] == Op.PING


def test_a_ping_that_goes_unanswered_returns_false_rather_than_raising() -> None:
    """Callers use ping as a readiness check; it has to be safe to ask."""
    # Arrange
    client = _client()

    # Act / Assert
    assert client.ping(timeout=0.01) is False


def test_a_ping_answered_with_something_else_returns_false() -> None:
    """A heartbeat from an in-flight cell is not an answer to a ping."""
    # Arrange
    client = _client(_frames({"type": Frame.HEARTBEAT, "id": "other"}))

    # Act / Assert
    assert client.ping(timeout=0.05) is False


def test_a_ping_on_a_dead_connection_returns_false_rather_than_raising() -> None:
    """The one place a transport error is swallowed on purpose."""
    # Arrange
    client = _client(ConnectionResetError("gone"))

    # Act / Assert
    assert client.ping(timeout=0.05) is False


def test_a_reset_returns_once_the_server_confirms_it() -> None:
    # Arrange
    client = _client(_frames({"type": Frame.RESULT, "id": "r", "status": Status.OK}))

    # Act
    client.reset()

    # Assert
    assert _sock(client).requests[0]["op"] == Op.RESET


def test_a_reset_that_is_never_confirmed_gives_up_at_the_silence_timeout() -> None:
    """Blocking forever here would wedge a scheduler that is only tidying up."""
    # Arrange
    client = _client(_frames({"type": Frame.HEARTBEAT, "id": "r"}), silence_timeout=0.05)

    # Act / Assert — returns rather than hanging or raising.
    client.reset()


# --------------------------------------------------------------------------
# execute: frames that belong to somebody else
# --------------------------------------------------------------------------


def _request_id(client: ReplClient) -> str:
    return str(_sock(client).requests[-1]["id"])


class _ScriptedSocket(FakeSocket):
    """Answers each request with frames built from that request's own id."""

    def __init__(self, reply: Any) -> None:
        super().__init__()
        self._reply = reply

    def sendall(self, data: bytes) -> None:
        super().sendall(data)
        request = json.loads(data)
        self.chunks.extend(self._reply(request))


def test_a_result_for_another_request_is_refused_rather_than_returned() -> None:
    """This is the failure that silently swapped two nodes' answers. One
    connection serves one caller; a foreign RESULT means that rule broke."""
    # Arrange
    client = ReplClient(silence_timeout=0.05)
    client._sock = _ScriptedSocket(  # type: ignore[assignment]  # test double
        lambda _request: [_frames({"type": Frame.RESULT, "id": "somebody-else", "status": "ok"})]
    )

    # Act / Assert
    with pytest.raises(ReplError, match="result for another request") as error:
        client.execute("print(1)", budget=1.0)

    assert "open a session per node" in str(error.value)


def test_a_non_terminal_frame_for_another_request_is_ignored() -> None:
    """Stray heartbeats are noise, not a protocol violation, and must not be
    mistaken for this cell's output."""
    # Arrange
    client = ReplClient(silence_timeout=0.5)

    def reply(request: dict[str, Any]) -> list[bytes]:
        return [
            _frames(
                {"type": Frame.HEARTBEAT, "id": "stranger"},
                {"type": Frame.STDOUT, "id": "stranger", "data": "not ours"},
                {"type": Frame.STDOUT, "id": request["id"], "data": "ours"},
                {"type": Frame.RESULT, "id": request["id"], "status": Status.OK, "value": 7},
            )
        ]

    client._sock = _ScriptedSocket(reply)  # type: ignore[assignment]  # test double

    # Act
    result = client.execute("print(1)", budget=1.0)

    # Assert
    assert result.stdout == "ours"
    assert result.value == 7
    assert result.heartbeats == 0, "a stranger's heartbeat is not proof our cell is alive"


def test_an_abandoned_cells_result_frees_the_sandbox_for_the_next_cell() -> None:
    """A cell given up on keeps running over there; the sandbox does not read
    the next request until it ends. Its RESULT is what says it has."""
    # Arrange
    client = ReplClient(silence_timeout=0.5)
    client._abandoned = {"ghost"}
    client._sock = _ScriptedSocket(  # type: ignore[assignment]  # test double
        lambda request: [_frames({"type": Frame.RESULT, "id": request["id"], "status": "ok"})]
    )
    _sock(client).chunks.append(
        _frames(
            {"type": Frame.STDOUT, "id": "ghost", "data": "from the abandoned cell"},
            {"type": Frame.RESULT, "id": "ghost", "status": Status.OK},
        )
    )

    # Act
    result = client.execute("print('fresh')", budget=1.0)

    # Assert
    assert client._abandoned == set()
    assert result.stdout == "", "the abandoned cell's output is not this cell's"


def test_frames_from_a_cell_still_listed_as_abandoned_are_never_returned() -> None:
    """Defensive: ``_drain_abandoned`` normally empties the set before this
    loop runs, so this guard is what stops a stale id -- from a future caller
    or a partially drained set -- handing one cell another's output.

    The drain is stubbed out so the state it guards against can be reached.
    """
    # Arrange
    client = ReplClient(silence_timeout=0.5)
    client._abandoned = {"ghost"}
    client._drain_abandoned = lambda _budget: None  # type: ignore[method-assign]  # test double

    def reply(request: dict[str, Any]) -> list[bytes]:
        return [
            _frames(
                {"type": Frame.STDOUT, "id": "ghost", "data": "from the abandoned cell"},
                {"type": Frame.RESULT, "id": "ghost", "status": Status.OK},
                {"type": Frame.STDOUT, "id": request["id"], "data": "fresh"},
                {"type": Frame.RESULT, "id": request["id"], "status": Status.OK},
            )
        ]

    client._sock = _ScriptedSocket(reply)  # type: ignore[assignment]  # test double

    # Act
    result = client.execute("print('fresh')", budget=1.0)

    # Assert
    assert result.stdout == "fresh"
    assert client._abandoned == set(), "its RESULT means the sandbox is free again"


def test_a_sandbox_still_busy_at_the_budget_says_so_without_blaming_the_new_cell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Heartbeats keep arriving, so the sandbox is busy rather than silent.
    Letting the new cell expire instead would report its own failure for work
    it never got to start."""
    # Arrange: a clock that advances a tenth of a second per reading, so the
    # budget runs out after a fixed number of frames rather than by wall time.
    ticks = iter([n * 0.1 for n in range(10_000)])
    monkeypatch.setattr("bioagents.sandbox.repl.client.time.monotonic", lambda: next(ticks))
    client = ReplClient(silence_timeout=60.0)
    client._abandoned = {"ghost"}
    client._sock = FakeSocket(  # type: ignore[assignment]  # test double
        *[_frames({"type": Frame.HEARTBEAT, "id": "ghost"})] * 200
    )

    # Act / Assert
    with pytest.raises(ReplBusy, match="still running a cell that was given up on") as error:
        client.execute("print(1)", budget=2.0)

    assert error.value.interpreter_lost is False
    assert "runs one cell at a time" in str(error.value)
    assert "2s this one was given" in str(error.value)


def test_a_cell_abandoned_in_silence_is_assumed_dead_and_forgotten() -> None:
    """A live cell heartbeats, so total silence means the abandoned one is
    gone and its result with it. Holding its id would block every later cell
    behind a cell that will never finish."""
    # Arrange
    client = _client(silence_timeout=0.02)
    client._abandoned = {"ghost"}

    # Act / Assert: the drain gives up quietly, then this cell hits its own
    # silence -- so the only id left behind is this cell's.
    with pytest.raises(ReplSilenceTimeout):
        client.execute("print(1)", budget=5.0)

    assert client._abandoned == {_request_id(client)}
    assert "ghost" not in client._abandoned


def test_a_frame_of_an_unknown_kind_is_ignored_rather_than_ending_the_cell() -> None:
    """The protocol may grow a frame kind. An older client must keep waiting
    for the RESULT instead of treating the newcomer as terminal."""
    # Arrange
    client = ReplClient(silence_timeout=0.5)

    def reply(request: dict[str, Any]) -> list[bytes]:
        return [
            _frames(
                {"type": "progress", "id": request["id"], "percent": 40},
                {"type": Frame.RESULT, "id": request["id"], "status": Status.OK, "value": 1},
            )
        ]

    client._sock = _ScriptedSocket(reply)  # type: ignore[assignment]  # test double

    # Act
    result = client.execute("print(1)", budget=1.0)

    # Assert
    assert result.value == 1
    assert result.ok is True


def test_an_execution_that_never_answers_reports_silence_and_keeps_the_cell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The id is remembered so the next cell waits for this one rather than
    reading its frames as its own."""
    # Arrange
    client = _client(silence_timeout=0.02)

    # Act / Assert
    with pytest.raises(ReplSilenceTimeout, match="interpreter is unresponsive") as error:
        client.execute("print(1)", budget=5.0)

    assert "0.02s" in str(error.value)
    assert client._abandoned == {_request_id(client)}
    assert error.value.interpreter_lost is True


def test_a_result_without_an_elapsed_time_is_timed_by_the_client() -> None:
    """A RESULT is terminal whatever else it is missing; refusing one for a
    missing field would turn a finished cell into a hang."""
    # Arrange
    client = ReplClient(silence_timeout=0.5)
    client._sock = _ScriptedSocket(  # type: ignore[assignment]  # test double
        lambda request: [_frames({"type": Frame.RESULT, "id": request["id"]})]
    )

    # Act
    result = client.execute("print(1)", budget=1.0)

    # Assert
    assert result.status == Status.ERROR, "a RESULT with no status is not a success"
    assert result.elapsed >= 0.0
    assert result.ok is False


def test_streamed_output_is_handed_to_the_callback_as_it_arrives() -> None:
    """A long cell shows progress instead of going dark until it finishes."""
    # Arrange
    seen: list[tuple[str, str]] = []
    client = ReplClient(silence_timeout=0.5)

    def reply(request: dict[str, Any]) -> list[bytes]:
        return [
            _frames(
                {"type": Frame.STDOUT, "id": request["id"], "data": "one"},
                {"type": Frame.STDERR, "id": request["id"], "data": "two"},
                {"type": Frame.RESULT, "id": request["id"], "status": Status.OK},
            )
        ]

    client._sock = _ScriptedSocket(reply)  # type: ignore[assignment]  # test double

    # Act
    result = client.execute("print(1)", budget=1.0, on_output=lambda k, t: seen.append((k, t)))

    # Assert
    assert seen == [(Frame.STDOUT, "one"), (Frame.STDERR, "two")]
    assert result.stdout == "one"
    assert result.stderr == "two"


def _deadline() -> float:
    import time

    return time.monotonic() + 1.0
