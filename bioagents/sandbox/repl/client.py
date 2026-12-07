"""Host-side client for the sandbox REPL server.

The timeout rule here is the reason this package exists.

The previous substrate had a single budget and treated *no completion message
yet* as *possibly dead*, so it killed cells that had already finished — 4,911s of
one benchmark sweep went to cells whose identical re-run took under five
seconds, and whose output files were already on disk.

This client separates the two questions:

``silence_timeout``
    How long to tolerate hearing **nothing at all**. A live execution heartbeats
    every second, so silence means the interpreter is wedged or gone. Short.

``budget``
    A hard wall-clock cap on one cell, regardless of liveness. Long, and the
    only thing that may cut short a healthy execution.

Every frame — heartbeat, stdout, stderr — resets the silence timer. Slowness
alone can therefore never be mistaken for death.
"""

from __future__ import annotations

import json
import socket
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from bioagents.sandbox.repl.protocol import (
    DEFAULT_PORT,
    DEFAULT_SILENCE_TIMEOUT_SEC,
    Frame,
    Op,
    Status,
    decode,
    encode,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

#: Cap on one cell when the caller does not set one.
DEFAULT_BUDGET_SEC = 1800.0


class ReplError(RuntimeError):
    """The REPL connection failed, as opposed to the user's code failing.

    ``interpreter_lost`` says which of two very different things went
    wrong, because the caller's only useful responses are opposites. The
    interpreter being *gone* takes the namespace with it, so no cell can
    run and nothing the caller writes will help; the interpreter being
    *alive but unwilling* leaves every binding in place, so a smaller or
    cheaper cell is exactly the right next move.

    Callers outside this package read it with ``getattr(exc,
    "interpreter_lost", False)``: a stand-in sandbox that raises a plain
    exception is not making a claim about the interpreter either way, and
    the conservative reading of silence is that it is still alive.
    """

    #: The interpreter behind this client is gone, and the namespace with it.
    interpreter_lost = True


class ReplSilenceTimeout(ReplError):
    """No frame of any kind arrived within ``silence_timeout``.

    A live execution heartbeats every second, so silence is death.
    """


class ReplBusy(ReplError):
    """The sandbox is still finishing a cell that was abandoned."""

    # Busy is the opposite of gone: something is running in there.
    interpreter_lost = False


class ReplBudgetExceeded(ReplError):
    """The cell was still alive but exceeded its hard wall-clock budget."""

    # "Still alive" is the whole point of this class existing separately.
    interpreter_lost = False


@dataclass(frozen=True)
class ExecResult:
    """Outcome of one cell.

    ``status`` is one of ``Status.OK``, ``Status.ERROR`` or
    ``Status.FINAL_ANSWER``; a transport failure raises instead.
    """

    status: str
    value: Any = None
    stdout: str = ""
    stderr: str = ""
    traceback: str | None = None
    elapsed: float = 0.0
    heartbeats: int = 0

    @property
    def ok(self) -> bool:
        return self.status in (Status.OK, Status.FINAL_ANSWER)

    @property
    def is_final_answer(self) -> bool:
        return self.status == Status.FINAL_ANSWER


@dataclass
class _Accumulator:
    """Collects streamed frames for one request."""

    stdout: list[str] = field(default_factory=list)
    stderr: list[str] = field(default_factory=list)
    heartbeats: int = 0


class ReplClient:
    """Connects to one in-container REPL server.

    Usage::

        with ReplClient(port=8899) as repl:
            result = repl.execute("print('hi')", budget=60)
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = DEFAULT_PORT,
        *,
        connect_timeout: float = 30.0,
        silence_timeout: float = DEFAULT_SILENCE_TIMEOUT_SEC,
    ) -> None:
        self.host = host
        self.port = port
        self.connect_timeout = connect_timeout
        self.silence_timeout = silence_timeout
        self._sock: socket.socket | None = None
        self._buffer = b""
        #: Requests this client gave up on, whose frames are still coming.
        #: The sandbox runs one cell at a time and does not read the next
        #: request until the current one ends, so abandoning a cell leaves
        #: it running and its RESULT lands while we are reading for its
        #: successor. That is noise, not a protocol violation.
        self._abandoned: set[str] = set()

    # -- connection -----------------------------------------------------

    def connect(self, *, retries: int = 60, retry_delay: float = 0.5) -> None:
        """Open the connection, retrying while the container comes up."""
        last: OSError | None = None
        for _ in range(retries):
            try:
                self._sock = socket.create_connection(
                    (self.host, self.port), timeout=self.connect_timeout
                )
                return
            except OSError as exc:
                last = exc
                time.sleep(retry_delay)
        raise ReplError(f"Could not reach the REPL at {self.host}:{self.port}: {last}")

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def __enter__(self) -> ReplClient:
        if self._sock is None:
            self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # -- operations -----------------------------------------------------

    def ping(self, timeout: float = 5.0) -> bool:
        """Return True if the server answers within *timeout*."""
        self._send({"op": Op.PING, "id": uuid.uuid4().hex})
        try:
            for frame in self._frames(deadline=time.monotonic() + timeout):
                if frame.get("type") == Frame.PONG:
                    return True
        except ReplError:
            return False
        return False

    def reset(self) -> None:
        """Discard the remote namespace."""
        request_id = uuid.uuid4().hex
        self._send({"op": Op.RESET, "id": request_id})
        for frame in self._frames(deadline=time.monotonic() + self.silence_timeout):
            if frame.get("type") == Frame.RESULT:
                return

    def execute(  # debt: split before adding to it  # noqa: C901
        self,
        code: str,
        *,
        budget: float = DEFAULT_BUDGET_SEC,
        on_output: Callable[[str, str], None] | None = None,
    ) -> ExecResult:
        """Run *code* remotely and return its outcome.

        Args:
            code: Source to execute in the persistent namespace.
            budget: Hard wall-clock cap. Only this may cut short a live cell.
            on_output: Called as ``(kind, text)`` for each stdout/stderr chunk,
                so callers can stream progress to a UI.

        Raises:
            ReplSilenceTimeout: nothing arrived for ``silence_timeout`` seconds,
                meaning the interpreter is wedged or gone.
            ReplBudgetExceeded: the cell was alive but ran past *budget*.
        """
        # The sandbox will not read this request until the last one ends,
        # so wait for an abandoned cell here rather than inside the new
        # cell's budget. A cell is promised *budget* seconds of execution,
        # not what is left of them after someone else's overrun.
        self._drain_abandoned(budget)

        request_id = uuid.uuid4().hex
        self._send({"op": Op.EXEC, "id": request_id, "code": code})

        acc = _Accumulator()
        started = time.monotonic()
        hard_deadline = started + budget

        while True:
            silence_deadline = time.monotonic() + self.silence_timeout
            frame = self._next_frame(min(silence_deadline, hard_deadline))

            if frame is None:
                # Either way out, the cell is still running over there.
                self._abandoned.add(request_id)
                if time.monotonic() >= hard_deadline:
                    raise ReplBudgetExceeded(
                        f"Cell exceeded its {budget:g}s budget while still alive "
                        f"(last heartbeat {acc.heartbeats}). Partial output kept."
                    )
                raise ReplSilenceTimeout(
                    f"No frame from the sandbox for {self.silence_timeout:g}s; the "
                    f"interpreter is unresponsive after {time.monotonic() - started:.1f}s."
                )

            kind = frame.get("type")
            frame_id = frame.get("id")
            if frame_id is not None and frame_id != request_id:
                # Every frame carries the id of the request it answers.
                if frame_id in self._abandoned:
                    # Ours, from a cell we stopped waiting for. Its RESULT
                    # says the sandbox is free again, so forget it then;
                    # until then its output is nothing we may return.
                    if kind == Frame.RESULT:
                        self._abandoned.discard(str(frame_id))
                    continue
                if kind == Frame.RESULT:
                    # Never sent by us and not one we abandoned: two cells
                    # really are sharing this socket, which is how results
                    # were once silently swapped between nodes.
                    raise ReplError(
                        "The sandbox answered with a result for another request "
                        f"({frame_id!r}, expected {request_id!r}). A REPL connection "
                        "serves one caller; open a session per node."
                    )
                continue

            if kind == Frame.HEARTBEAT:
                acc.heartbeats += 1
            elif kind in (Frame.STDOUT, Frame.STDERR):
                text = str(frame.get("data", ""))
                (acc.stdout if kind == Frame.STDOUT else acc.stderr).append(text)
                if on_output is not None:
                    on_output(kind, text)
            elif kind == Frame.RESULT:
                return ExecResult(
                    status=str(frame.get("status", Status.ERROR)),
                    value=frame.get("value"),
                    stdout="".join(acc.stdout),
                    stderr="".join(acc.stderr),
                    traceback=frame.get("traceback"),
                    elapsed=float(frame.get("elapsed", time.monotonic() - started)),
                    heartbeats=acc.heartbeats,
                )

    def _drain_abandoned(self, budget: float) -> None:
        """Wait for cells we gave up on to finish, so the next one is alone.

        Their heartbeats keep arriving while they live, so this uses the
        same liveness contract as a normal cell: silence means dead.

        Raises:
            ReplBusy: the sandbox was still running an abandoned cell after
                *budget* seconds. The new cell could not have run in that
                time either; saying so beats letting it expire looking like
                its own failure.
        """
        if not self._abandoned:
            return
        deadline = time.monotonic() + budget
        while self._abandoned:
            frame = self._next_frame(min(time.monotonic() + self.silence_timeout, deadline))
            if frame is None:
                if time.monotonic() >= deadline:
                    raise ReplBusy(
                        f"The sandbox is still running a cell that was given up on, and "
                        f"did not finish within the {budget:g}s this one was given. It "
                        "runs one cell at a time: wait, or report what you have."
                    )
                # Silent: the abandoned cell is gone and so is its result.
                self._abandoned.clear()
                return
            if frame.get("type") == Frame.RESULT:
                self._abandoned.discard(str(frame.get("id")))

    # -- framing --------------------------------------------------------

    def _send(self, message: dict[str, Any]) -> None:
        if self._sock is None:
            raise ReplError("REPL client is not connected")
        try:
            self._sock.sendall(encode(message))
        except OSError as exc:
            raise ReplError(f"Could not send to the sandbox REPL: {exc}") from exc

    def _next_frame(self, deadline: float) -> dict[str, Any] | None:
        """Return the next frame, or None if *deadline* passes first."""
        if self._sock is None:
            raise ReplError("REPL client is not connected")

        while True:
            newline = self._buffer.find(b"\n")
            if newline >= 0:
                line, self._buffer = self._buffer[:newline], self._buffer[newline + 1 :]
                if not line.strip():
                    continue
                try:
                    return decode(line)
                except (ValueError, json.JSONDecodeError) as exc:
                    raise ReplError(f"Malformed frame from the sandbox: {exc}") from exc

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            self._sock.settimeout(remaining)
            try:
                chunk = self._sock.recv(65536)
            except TimeoutError:
                return None
            except OSError as exc:
                raise ReplError(f"Sandbox REPL connection failed: {exc}") from exc
            if not chunk:
                raise ReplError("Sandbox REPL closed the connection")
            self._buffer += chunk

    def _frames(self, deadline: float) -> Iterator[dict[str, Any]]:
        while True:
            frame = self._next_frame(deadline)
            if frame is None:
                return
            yield frame
