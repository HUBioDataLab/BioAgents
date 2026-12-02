"""In-container REPL server.

Runs inside the sandbox image and executes code in a persistent namespace,
streaming output back frame by frame and emitting a heartbeat every second for
as long as an execution is alive.

Start it with::

    python -m bioagents.sandbox.repl.server --port 8899

Standard library only, and no imports from the rest of ``bioagents``, so this
file (together with ``protocol.py``) can be copied into any image unchanged.

Design notes
------------
*One client at a time.* The namespace is shared mutable state; serialising
connections is simpler and matches how an agent actually uses it.

*Heartbeats come from a watchdog thread*, not from the executing code, so a cell
that blocks on I/O or burns CPU inside C code still reports liveness. This is the
whole point: the host must be able to tell *slow* from *dead*, which the previous
Jupyter-based substrate could not.

*stdout is forwarded as it is produced*, so a long cell shows progress instead of
going dark until it finishes.
"""

from __future__ import annotations

import argparse
import builtins
import contextlib
import io
import socket
import socketserver
import sys
import threading
import time
import traceback
from typing import Any

try:  # Installed as a package.
    from bioagents.sandbox.repl.protocol import (
        HEARTBEAT_INTERVAL_SEC,
        Frame,
        Op,
        Status,
        decode,
        encode,
    )
except ImportError:  # Copied next to protocol.py inside an image.
    from protocol import (  # type: ignore[no-redef]
        HEARTBEAT_INTERVAL_SEC,
        Frame,
        Op,
        Status,
        decode,
        encode,
    )


class FinalAnswerException(Exception):
    """Raised by the sandbox ``final_answer`` helper to end a run with a value."""

    def __init__(self, value: Any) -> None:
        super().__init__("final answer")
        self.value = value


class _StreamForwarder(io.TextIOBase):
    """File-like object that forwards writes to the client as frames."""

    def __init__(self, emit: Any, kind: str) -> None:
        self._emit = emit
        self._kind = kind

    def write(self, text: str) -> int:
        if text:
            self._emit({"type": self._kind, "data": text})
        return len(text)

    def flush(self) -> None:
        return None

    def writable(self) -> bool:
        return True


class ReplSession:
    """A persistent Python namespace plus the execution contract around it."""

    def __init__(self) -> None:
        self.namespace: dict[str, Any] = {}
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        """Discard all user state and reinstall the sandbox builtins."""
        self.namespace = {
            "__name__": "__sandbox__",
            "__builtins__": builtins,
            "final_answer": self._final_answer,
        }

    @staticmethod
    def _final_answer(value: Any = None) -> None:
        raise FinalAnswerException(value)

    def execute(self, code: str, emit: Any) -> dict[str, Any]:
        """Run *code*, streaming output through *emit*, and return a RESULT frame.

        Never raises: every outcome, including a crash in user code, comes back
        as a terminal frame so the host always learns what happened.
        """
        with self._lock:
            stdout = _StreamForwarder(emit, Frame.STDOUT)
            stderr = _StreamForwarder(emit, Frame.STDERR)
            try:
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    value = self._run(code)
            except FinalAnswerException as final:
                return {"type": Frame.RESULT, "status": Status.FINAL_ANSWER, "value": final.value}
            except BaseException:
                return {
                    "type": Frame.RESULT,
                    "status": Status.ERROR,
                    "traceback": traceback.format_exc(),
                }
            return {"type": Frame.RESULT, "status": Status.OK, "value": value}

    def _run(self, code: str) -> Any:
        """Exec *code*, returning the value of a trailing expression if present."""
        import ast

        tree = ast.parse(code, filename="<cell>", mode="exec")
        tail = tree.body[-1] if tree.body else None
        if isinstance(tail, ast.Expr):
            head = tree.body[:-1]
            if head:
                # Executing agent-authored code is this server's purpose;
                # isolation is provided by the container it runs in, not by the call.
                exec(  # nosec B102
                    compile(ast.Module(body=head, type_ignores=[]), "<cell>", "exec"),
                    self.namespace,
                )
            # A trailing expression is evaluated so the cell
            # can return a value, exactly as a notebook would.
            return eval(  # nosec B307
                compile(ast.Expression(body=tail.value), "<cell>", "eval"), self.namespace
            )
        exec(compile(tree, "<cell>", "exec"), self.namespace)  # nosec B102
        return None


class _Handler(socketserver.StreamRequestHandler):
    """Serves one client connection for the lifetime of that connection."""

    session: ReplSession  # injected by the server

    def handle(self) -> None:
        for raw in self.rfile:
            if not raw.strip():
                continue
            try:
                request = decode(raw)
            except ValueError as exc:
                self._send(
                    {
                        "type": Frame.RESULT,
                        "status": Status.ERROR,
                        "traceback": f"Malformed request frame: {exc}",
                    }
                )
                continue

            op = request.get("op")
            request_id = request.get("id")
            if op == Op.PING:
                self._send({"type": Frame.PONG, "id": request_id})
            elif op == Op.RESET:
                self.session.reset()
                self._send({"type": Frame.RESULT, "id": request_id, "status": Status.OK})
            elif op == Op.SHUTDOWN:
                self._send({"type": Frame.RESULT, "id": request_id, "status": Status.OK})
                self.server.shutdown_requested = True  # type: ignore[attr-defined]
                return
            elif op == Op.EXEC:
                self._execute(str(request.get("code", "")), request_id)
            else:
                self._send(
                    {
                        "type": Frame.RESULT,
                        "id": request_id,
                        "status": Status.ERROR,
                        "traceback": f"Unknown op: {op!r}",
                    }
                )

    def _execute(self, code: str, request_id: Any) -> None:
        """Run one cell with a heartbeat running alongside it."""
        write_lock = threading.Lock()
        finished = threading.Event()
        started = time.monotonic()

        def emit(frame: dict[str, Any]) -> None:
            frame.setdefault("id", request_id)
            with write_lock:
                self._write(frame)

        def heartbeat() -> None:
            # The contract that lets the host distinguish slow from dead.
            while not finished.wait(HEARTBEAT_INTERVAL_SEC):
                emit({"type": Frame.HEARTBEAT, "elapsed": round(time.monotonic() - started, 3)})

        pulse = threading.Thread(target=heartbeat, name="repl-heartbeat", daemon=True)
        pulse.start()
        try:
            result = self.session.execute(code, emit)
        finally:
            finished.set()
            pulse.join(timeout=HEARTBEAT_INTERVAL_SEC * 2)
        result["elapsed"] = round(time.monotonic() - started, 3)
        emit(result)

    def _send(self, frame: dict[str, Any]) -> None:
        self._write(frame)

    def _write(self, frame: dict[str, Any]) -> None:
        try:
            self.wfile.write(encode(frame))
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


class ReplServer(socketserver.ThreadingTCPServer):
    """Threaded so heartbeats keep flowing; executions themselves are serialised."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, host: str, port: int) -> None:
        self.session = ReplSession()
        self.shutdown_requested = False
        handler = type("_BoundHandler", (_Handler,), {"session": self.session})
        super().__init__((host, port), handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bioagents-repl")
    # The server listens inside its own container; the port is published
    # to the host loopback only, by the container runtime.
    parser.add_argument("--host", default="0.0.0.0")  # nosec B104
    parser.add_argument("--port", type=int, default=8899)
    args = parser.parse_args(argv)

    server = ReplServer(args.host, args.port)
    # Announce readiness on a line the host can wait for instead of polling.
    print(f"REPL_READY {args.host}:{args.port}", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        with contextlib.suppress(Exception):
            server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["FinalAnswerException", "ReplServer", "ReplSession", "main", "socket"]
