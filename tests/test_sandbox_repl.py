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
    ReplBusy,
    ReplClient,
    ReplError,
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


# -- one session per node -----------------------------------------------
#
# The scheduler runs up to six nodes at once, and every one of them used to
# share a single connection into this server. Frames from two cells in flight
# interleaved on that one socket, and `execute` returned whichever RESULT
# arrived first: node A was handed node B's stdout and B's return value, both
# marked ok. Nothing detected it, so an agent reasoned about output its code
# had not produced, and retried — which is how a run with fewer tokens than
# its competitor still took three times as long.


@pytest.fixture
def server() -> Iterator[ReplServer]:
    """A live server, for tests that need more than one client on it."""
    server = ReplServer("127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    thread.daemon = True
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def connected(server: ReplServer) -> ReplClient:
    client = ReplClient("127.0.0.1", server.server_address[1], silence_timeout=10.0)
    client.connect()
    return client


def test_two_concurrent_sessions_each_get_their_own_result(server: ReplServer) -> None:
    # Arrange — A is slow so the two cells genuinely overlap.
    slow, quick = connected(server), connected(server)
    results: dict[str, object] = {}

    def run(name: str, client: ReplClient, code: str) -> None:
        results[name] = client.execute(code, budget=30)

    threads = [
        threading.Thread(
            target=run,
            args=(
                "A",
                slow,
                "import time\nfor _ in range(4):\n    time.sleep(0.2)\nprint('AAA')\n'resultA'",
            ),
        ),
        threading.Thread(target=run, args=("B", quick, "print('BBB')\n'resultB'")),
    ]

    # Act
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=45)

    # Assert — each caller gets back what it asked for, not its neighbour's.
    try:
        assert results["A"].stdout == "AAA\n"  # type: ignore[union-attr]  # test double
        assert results["A"].value == "resultA"  # type: ignore[union-attr]  # test double
        assert results["B"].stdout == "BBB\n"  # type: ignore[union-attr]  # test double
        assert results["B"].value == "resultB"  # type: ignore[union-attr]  # test double
    finally:
        slow.close()
        quick.close()


def test_one_nodes_variables_are_invisible_to_another(server: ReplServer) -> None:
    # A shared namespace let a later node read — and silently overwrite — the
    # state of one running beside it. Nodes hand work over through files in
    # the workspace, which is checked on disk, not through each other's locals.
    # Arrange
    first, second = connected(server), connected(server)
    try:
        # Act
        first.execute("model = 'private to the first node'", budget=10)
        result = second.execute("print('model' in dir())", budget=10)

        # Assert
        assert result.stdout.strip() == "False"
    finally:
        first.close()
        second.close()


def test_a_reset_in_one_session_leaves_the_other_alone(server: ReplServer) -> None:
    # Arrange
    first, second = connected(server), connected(server)
    try:
        first.execute("kept = 1", budget=10)
        second.execute("also_kept = 2", budget=10)

        # Act
        second.reset()

        # Assert
        assert first.execute("print(kept)", budget=10).stdout.strip() == "1"
    finally:
        first.close()
        second.close()


def test_sessions_still_share_the_filesystem(server: ReplServer) -> None:
    # Isolating namespaces must not isolate the workspace: files are how one
    # node's result reaches the next, and what the verifier checks.
    # Arrange
    import tempfile

    writer, reader = connected(server), connected(server)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            # Act
            writer.execute(
                f"import pathlib; pathlib.Path({tmp + '/shared.txt'!r}).write_text('handed over')",
                budget=10,
            )
            result = reader.execute(
                f"import pathlib; print(pathlib.Path({tmp + '/shared.txt'!r}).read_text())",
                budget=10,
            )

            # Assert
            assert result.stdout.strip() == "handed over"
    finally:
        writer.close()
        reader.close()


def test_concurrent_cells_do_not_steal_each_others_output(server: ReplServer) -> None:
    # Capturing a cell's stdout means replacing sys.stdout, which belongs to
    # the whole process: two cells running at once each installed a capture
    # and the later one won, so one node's prints were delivered to another
    # and the first came back with nothing. The capture is routed per thread
    # now, so it follows the cell that is printing.
    # Arrange — four cells, each printing only its own name, overlapping.
    clients = [connected(server) for _ in range(4)]
    names = ["alpha", "beta", "gamma", "delta"]
    out: dict[str, str] = {}

    def run(name: str, client: ReplClient) -> None:
        code = f"import time\nfor _ in range(3):\n    time.sleep(0.1)\nprint({name!r})"
        out[name] = client.execute(code, budget=30).stdout

    threads = [
        threading.Thread(target=run, args=(name, client))
        for name, client in zip(names, clients, strict=True)
    ]

    # Act
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=45)

    # Assert — every cell got its own line, and only its own.
    try:
        for name in names:
            assert out[name].strip() == name
    finally:
        for client in clients:
            client.close()


# -- an abandoned cell must not poison the connection -------------------


class TestAnAbandonedCellIsDrainedNotFatal:
    """The server runs one cell at a time; abandoning one leaves it running.

    When a cell outlives its budget the client raises and returns, but the
    sandbox is still executing it. The next cell waits in the socket until
    that one finishes, and the abandoned cell's RESULT then arrives while
    the client is reading for its successor. That looked like two callers
    sharing a socket, so the client raised -- and every later cell in the
    node raised the same way. Task 3's blast_viral node lost its remaining
    turns to this after one BLAST timeout: one slow cell killed the node,
    not just itself.

    A RESULT for a request we gave up on carries nothing we may return. It
    is noise to drain. Only an id that is neither current nor abandoned
    means someone else is on the line.
    """

    def test_the_next_cell_succeeds_after_one_is_abandoned(self, repl: ReplClient) -> None:
        # Arrange: a cell that certainly outlives the budget it is given.
        with pytest.raises(ReplBudgetExceeded):
            repl.execute("import time; time.sleep(3)", budget=0.5)

        # Act: the very next cell, while the abandoned one is still running.
        result = repl.execute("2 + 2", budget=30.0)

        # Assert
        assert result.ok
        assert result.value == 4

    def test_the_abandoned_cells_output_is_not_returned_as_the_next_ones(
        self, repl: ReplClient
    ) -> None:
        """The failure this replaces returned a neighbour's answer."""
        with pytest.raises(ReplBudgetExceeded):
            repl.execute("import time; print('from the abandoned cell'); time.sleep(3)", budget=0.5)

        result = repl.execute("print('from the new cell')", budget=30.0)

        assert "from the new cell" in result.stdout
        assert "abandoned" not in result.stdout

    def test_the_namespace_survives_an_abandoned_cell(self, repl: ReplClient) -> None:
        repl.execute("kept = 'yes'", budget=30.0)
        with pytest.raises(ReplBudgetExceeded):
            repl.execute("import time; time.sleep(3)", budget=0.5)

        assert repl.execute("kept", budget=30.0).value == "yes"

    def test_several_abandoned_cells_in_a_row_still_recover(self, repl: ReplClient) -> None:
        # Each attempt is given less than the last overrun needs, so it is
        # refused as busy rather than handed the previous cell's answer.
        with pytest.raises(ReplBudgetExceeded):
            repl.execute("import time; time.sleep(2)", budget=0.4)
        for _ in range(3):
            with pytest.raises(ReplBusy):
                repl.execute("'too soon'", budget=0.2)

        assert repl.execute("'alive'", budget=60.0).value == "alive"

    def test_a_cell_gets_its_whole_budget_not_what_an_overrun_left(self, repl: ReplClient) -> None:
        """The wait for the abandoned cell happens outside the new budget."""
        with pytest.raises(ReplBudgetExceeded):
            repl.execute("import time; time.sleep(2)", budget=0.3)

        # Sent while ~1.7s of the abandoned cell remains. The whole call
        # takes longer than the budget, because the wait is not charged to
        # it: the cell still gets its own 1.4s of execution afterwards.
        started = time.monotonic()
        result = repl.execute("import time; time.sleep(1.4); 'ran'", budget=2.0)
        elapsed = time.monotonic() - started

        assert result.value == "ran"
        assert elapsed > 2.0, elapsed

    def test_a_sandbox_that_will_not_free_up_says_so(self, repl: ReplClient) -> None:
        """Better than letting the new cell expire as if it were at fault."""
        with pytest.raises(ReplBudgetExceeded):
            repl.execute("import time; time.sleep(5)", budget=0.3)

        with pytest.raises(ReplBusy, match="one cell at a time"):
            repl.execute("'never runs'", budget=1.0)


class TestWhetherTheInterpreterSurvived:
    """Two failures that read alike and want opposite responses.

    The caller cannot tell them apart from the message, and guessing wrong
    is expensive in both directions: treating a dead interpreter as a
    coding problem buys cells that cannot run, and treating a slow cell as
    death throws away a namespace that was fine.
    """

    def test_a_connection_that_failed_took_the_namespace_with_it(self) -> None:
        assert ReplError("gone").interpreter_lost is True

    def test_silence_is_death_because_a_live_cell_heartbeats(self) -> None:
        assert ReplSilenceTimeout("nothing for 30s").interpreter_lost is True

    def test_a_cell_over_budget_was_alive_when_it_was_cut_off(self) -> None:
        assert ReplBudgetExceeded("1800s").interpreter_lost is False

    def test_busy_means_something_is_running_in_there(self) -> None:
        assert ReplBusy("still draining").interpreter_lost is False
