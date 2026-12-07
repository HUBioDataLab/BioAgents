"""Wire protocol shared by the sandbox REPL server and its host-side client.

Newline-delimited JSON over a stream socket. One request produces a stream of
frames terminated by exactly one terminal frame (``RESULT``).

The protocol exists because the previous substrate hand-rolled the Jupyter
messaging spec and inferred completion from a ``busy`` -> ``idle`` transition
plus a correlated ``execute_reply``. When that correlation broke, the host could
not distinguish *still running* from *finished, reply lost*, and blocked for the
whole cell budget on work that had already succeeded — 34.5% of a benchmark
sweep. The rule below removes the ambiguity:

    **A live execution emits a HEARTBEAT every second.**

Silence therefore means the interpreter is wedged or gone, and only silence (or
a hard wall-clock cap) justifies killing a cell. Slowness never does.

This module imports nothing outside the standard library so that ``server.py``
can be copied into any sandbox image unchanged.
"""

from __future__ import annotations

import json
from typing import Any, Final

#: Interval at which a running execution reports liveness.
HEARTBEAT_INTERVAL_SEC: Final = 1.0

#: How long the host tolerates total silence before declaring the interpreter
#: dead. Generous relative to the heartbeat so a loaded host cannot cause a
#: false positive.
DEFAULT_SILENCE_TIMEOUT_SEC: Final = 30.0

#: Port the in-container server listens on.
DEFAULT_PORT: Final = 8899

#: Exception name the sandbox raises to deliver a final answer.
FINAL_ANSWER_EXCEPTION: Final = "FinalAnswerException"


class Op:
    """Request operations."""

    EXEC: Final = "exec"
    PING: Final = "ping"
    RESET: Final = "reset"
    SHUTDOWN: Final = "shutdown"


class Frame:
    """Response frame kinds."""

    STDOUT: Final = "stdout"
    STDERR: Final = "stderr"
    HEARTBEAT: Final = "heartbeat"
    RESULT: Final = "result"
    PONG: Final = "pong"


class Status:
    """Terminal execution statuses carried by a ``RESULT`` frame."""

    OK: Final = "ok"
    ERROR: Final = "error"
    FINAL_ANSWER: Final = "final_answer"


def encode(message: dict[str, Any]) -> bytes:
    """Serialise one frame, including its newline terminator."""
    return (json.dumps(message, default=str) + "\n").encode("utf-8")


def decode(line: bytes | str) -> dict[str, Any]:
    """Parse one newline-delimited frame.

    Raises:
        ValueError: if the line is not a JSON object.
    """
    text = line.decode("utf-8") if isinstance(line, bytes) else line
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object frame, got {type(parsed).__name__}")
    return parsed
