"""Tests for the sandbox REPL substrate.

The behavioural core is `test_a_slow_but_live_cell_is_never_killed` together
with `test_a_wedged_interpreter_is_detected_quickly`: the previous executor
could not tell those two cases apart and killed the first one, which cost 34.5%
of a benchmark sweep. Everything else here protects that distinction.
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

from bioagents.sandbox.repl import (
    ExecResult,
    ReplBudgetExceeded,
    ReplClient,
    ReplSilenceTimeout,
    Status,
)
from bioagents.sandbox.repl.server import ReplServer, ReplSession


@pytest.fixture
def repl() -> Iterator[ReplClient]:
    """A live server on an ephemeral port, with a connected client."""
    server = ReplServer("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    thread.daemon = True
    thread.start()

    client = ReplClient("127.0.0.1", port, silence_timeout=5.0)
    client.connect()
    try:
        yield client
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# -- the central guarantee ----------------------------------------------


def test_a_slow_but_live_cell_is_never_killed(repl: ReplClient) -> None:
    """A cell slower than the silence timeout still completes.

    This is the regression that mattered: sleeping for longer than
    ``silence_timeout`` must succeed, because heartbeats prove liveness.
    """
    # Arrange: silence_timeout is 5s; the cell takes ~8s.
    repl.silence_timeout = 2.0

    # Act
    result = repl.execute("import time; time.sleep(5); print('done')", budget=60)

    # Assert
    assert result.ok
    assert "done" in result.stdout
    assert result.heartbeats >= 3, "heartbeats are what keep a slow cell alive"


def test_silence_timeout_fires_when_no_frames_arrive() -> None:
    """Silence, not slowness, is what gets a cell killed.

    A server that accepts the connection but never speaks is declared dead
    promptly — the counterpart to the slow-but-live case above.
    """
    import socket as _socket

    listener = _socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]

    accepted: list[_socket.socket] = []

    def accept_and_go_silent() -> None:
        conn, _ = listener.accept()
        accepted.append(conn)  # held open, never written to

    thread = threading.Thread(target=accept_and_go_silent, daemon=True)
    thread.start()

    client = ReplClient("127.0.0.1", port, silence_timeout=1.0)
    client.connect()
    try:
        # Act / Assert
        started = time.monotonic()
        with pytest.raises(ReplSilenceTimeout):
            client.execute("1 + 1", budget=60)
        assert time.monotonic() - started < 5, "silence must be detected promptly"
    finally:
        client.close()
        for conn in accepted:
            conn.close()
        listener.close()


def test_budget_is_the_only_thing_that_cuts_short_a_live_cell(repl: ReplClient) -> None:
    # Arrange: heartbeats keep arriving, so only the hard cap can stop this.
    repl.silence_timeout = 10.0

    # Act / Assert
    with pytest.raises(ReplBudgetExceeded):
        repl.execute("import time; time.sleep(30)", budget=2)


# -- execution semantics ------------------------------------------------


def test_returns_the_value_of_a_trailing_expression(repl: ReplClient) -> None:
    # Act
    result = repl.execute("2 + 3")

    # Assert
    assert result.status == Status.OK
    assert result.value == 5


def test_statements_without_a_trailing_expression_return_none(repl: ReplClient) -> None:
    # Act
    result = repl.execute("x = 10")

    # Assert
    assert result.ok
    assert result.value is None


def test_namespace_persists_across_cells(repl: ReplClient) -> None:
    # Arrange
    repl.execute("counter = 41")

    # Act
    result = repl.execute("counter + 1")

    # Assert
    assert result.value == 42


def test_reset_clears_the_namespace(repl: ReplClient) -> None:
    # Arrange
    repl.execute("marker = 'present'")

    # Act
    repl.reset()
    result = repl.execute("'marker' in dir()")

    # Assert
    assert result.value is False


def test_stdout_is_captured_and_streamed(repl: ReplClient) -> None:
    # Arrange
    chunks: list[tuple[str, str]] = []

    # Act
    result = repl.execute(
        "for i in range(3):\n    print('line', i)",
        on_output=lambda kind, text: chunks.append((kind, text)),
    )

    # Assert
    assert "line 0" in result.stdout
    assert "line 2" in result.stdout
    assert chunks, "output should stream, not only arrive at the end"


def test_stderr_is_captured_separately(repl: ReplClient) -> None:
    # Act
    result = repl.execute("import sys; sys.stderr.write('oops')")

    # Assert
    assert "oops" in result.stderr
    assert "oops" not in result.stdout


# -- failure is data, not a transport error -----------------------------


def test_a_raising_cell_returns_an_error_result_rather_than_hanging(
    repl: ReplClient,
) -> None:
    # Act
    result = repl.execute("raise ValueError('boom')")

    # Assert
    assert result.status == Status.ERROR
    assert result.traceback is not None
    assert "ValueError: boom" in result.traceback
    assert not result.ok


def test_a_syntax_error_returns_an_error_result(repl: ReplClient) -> None:
    # Act
    result = repl.execute("def broken(:")

    # Assert
    assert result.status == Status.ERROR
    assert "SyntaxError" in (result.traceback or "")


def test_output_printed_before_a_failure_is_preserved(repl: ReplClient) -> None:
    # The old executor discarded this, so a failing cell lost its progress.
    # Act
    result = repl.execute("print('before'); raise RuntimeError('after')")

    # Assert
    assert "before" in result.stdout
    assert result.status == Status.ERROR


# -- final answer -------------------------------------------------------


def test_final_answer_is_a_distinct_terminal_status(repl: ReplClient) -> None:
    # Act
    result = repl.execute("final_answer({'rmsd': 1.13})")

    # Assert
    assert result.is_final_answer
    assert result.value == {"rmsd": 1.13}
    assert result.ok


def test_final_answer_is_available_without_an_import(repl: ReplClient) -> None:
    # The benchmark prompt tells agents not to import it, so it must be a builtin
    # of the namespace.
    # Act
    result = repl.execute("'final_answer' in dir()")

    # Assert
    assert result.value is True


# -- liveness and session unit tests ------------------------------------


def test_ping_round_trips(repl: ReplClient) -> None:
    assert repl.ping() is True


def test_heartbeats_arrive_about_once_a_second(repl: ReplClient) -> None:
    # Act
    result = repl.execute("import time; time.sleep(3)", budget=30)

    # Assert — allow slack for scheduling, but it must be roughly per-second.
    assert 2 <= result.heartbeats <= 6


def test_session_executes_without_a_socket() -> None:
    # Arrange
    session = ReplSession()
    emitted: list[dict[str, object]] = []

    # Act
    frame = session.execute("print('hello')", emitted.append)

    # Assert
    assert frame["status"] == Status.OK
    assert any("hello" in str(item.get("data", "")) for item in emitted)


def test_exec_result_ok_covers_both_success_statuses() -> None:
    assert ExecResult(status=Status.OK).ok
    assert ExecResult(status=Status.FINAL_ANSWER).ok
    assert not ExecResult(status=Status.ERROR).ok
