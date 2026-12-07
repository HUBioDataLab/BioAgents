"""The web server, listening on a real port, running real sandboxed runs.

``tests/test_server_app.py`` drives the app in-process with ``run_task``
replaced. That checks the wiring of one request; it cannot see a frame that
arrives in the wrong order across a real socket, a steer that waits behind the
run it was meant to change, or an artifact the browser is told about and then
cannot download. Here uvicorn serves the app on a loopback port, a websocket
client speaks to it as the browser does, and every run executes in Docker.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from Bio.Seq import Seq
from Bio.SeqUtils import gc_fraction
from conftest import containers_mounting
from scripted_model import SEQUENCE
from websockets.sync.client import ClientConnection, connect

if TYPE_CHECKING:
    from collections.abc import Callable

    from conftest import LiveServer

pytestmark = [pytest.mark.e2e, pytest.mark.timeout(300)]

#: The longest one frame may take to arrive. A guard against a hang, not a
#: synchronisation: every wait below is for a specific frame.
FRAME_TIMEOUT_SEC = 120.0

HAPPY_FILES = {"gc_content.json", "peptide.json", "gc_windows.csv"}


def receive(socket: ClientConnection) -> dict[str, Any]:
    frame: dict[str, Any] = json.loads(socket.recv(timeout=FRAME_TIMEOUT_SEC))
    return frame


def frames_until(socket: ClientConnection, *kinds: str) -> list[dict[str, Any]]:
    """Every frame up to and including the first whose type is one of *kinds*."""
    frames: list[dict[str, Any]] = []
    while True:
        frame = receive(socket)
        frames.append(frame)
        if frame["type"] in kinds:
            return frames


def finish_run(socket: ClientConnection, artifacts: int) -> list[dict[str, Any]]:
    """The rest of a run: frames up to `complete`, then its artifact frames.

    Ends with a steer, whose acknowledgement must be the very next frame. That
    is what proves nothing else -- a second answer, a second `complete` -- was
    queued behind the artifacts, without waiting on a timeout to find out.
    """
    frames = frames_until(socket, "complete")
    frames.extend(receive(socket) for _ in range(artifacts))
    socket.send(json.dumps({"type": "steer", "content": "end of run"}))
    frames.append(receive(socket))
    return frames


def types(frames: list[dict[str, Any]]) -> list[str]:
    return [frame["type"] for frame in frames]


def query(
    socket: ClientConnection, session_id: str, content: str = "Characterise this ORF"
) -> None:
    socket.send(json.dumps({"type": "query", "content": content, "session_id": session_id}))


def test_a_socket_query_streams_the_run_and_completes_exactly_once(
    serve: Callable[[str], LiveServer],
) -> None:
    """What the browser receives for a good run, frame by frame."""
    # Arrange
    server = serve("happy")

    # Act
    with connect(server.ws_url) as socket:
        query(socket, "happy1")
        frames = finish_run(socket, artifacts=len(HAPPY_FILES))

    # Assert
    kinds = types(frames)
    assert frames[0] == {"type": "log", "message": frames[0]["message"]}
    assert frames[0]["message"].startswith("Plan: 3 nodes")
    assert kinds.count("complete") == 1
    assert kinds.count("error") == 0
    started = {f["node_id"] for f in frames if f["type"] == "agent_update"}
    assert started == {"gc_content", "peptide_weight", "gc_windows"}
    assert "code_execution" in kinds
    answers = [f for f in frames if f["type"] == "message" and f["agent"] == "synthesizer"]
    assert len(answers) == 1
    gc = round(gc_fraction(Seq(SEQUENCE)), 4)
    assert f"is {gc}" in answers[0]["content"]
    # The answer comes before `complete`, the files after it, the ack last.
    complete_at = kinds.index("complete")
    answer_at = next(
        i for i, f in enumerate(frames) if f["type"] == "message" and f["agent"] == "synthesizer"
    )
    assert answer_at < complete_at
    assert kinds[complete_at + 1 : -1] == ["artifact"] * len(HAPPY_FILES)
    assert {f["artifact"]["name"] for f in frames if f["type"] == "artifact"} == HAPPY_FILES
    assert frames[-1] == {"type": "steering_received", "content": "end of run"}
    assert containers_mounting(server.workspace("happy1")) == []


def test_an_artifact_the_socket_announced_can_be_downloaded(
    serve: Callable[[str], LiveServer],
) -> None:
    """The artifact frame's path, asked for back, returns the file's bytes."""
    # Arrange
    server = serve("happy")
    with connect(server.ws_url) as socket:
        query(socket, "dl1")
        frames = finish_run(socket, artifacts=len(HAPPY_FILES))
    announced = next(
        f["artifact"]
        for f in frames
        if f["type"] == "artifact" and f["artifact"]["name"] == "gc_windows.csv"
    )

    # Act
    with httpx.Client(base_url=server.url, timeout=FRAME_TIMEOUT_SEC) as client:
        response = client.get(
            "/api/download", params={"path": announced["path"], "session_id": "dl1"}
        )
        listing = client.get("/api/demo/artifacts", params={"session_id": "dl1"}).json()

    # Assert
    assert response.status_code == 200
    assert response.content == (server.workspace("dl1") / "gc_windows.csv").read_bytes()
    assert "attachment" in response.headers["content-disposition"]
    assert {entry["name"] for entry in listing["artifacts"]} == HAPPY_FILES


def test_a_failed_node_reaches_the_browser_as_an_error_and_the_run_still_ends(
    serve: Callable[[str], LiveServer],
) -> None:
    """A partial run is shown as partial: the failure, the skip, then `complete`."""
    # Arrange
    server = serve("missing")

    # Act
    with connect(server.ws_url) as socket:
        query(socket, "miss1")
        frames = finish_run(socket, artifacts=0)

    # Assert
    errors = [f["message"] for f in frames if f["type"] == "error"]
    assert len(errors) == 1
    assert errors[0].startswith("score_variants failed:")
    assert "variant_scores.csv" in errors[0]
    logs = [f["message"] for f in frames if f["type"] == "log"]
    assert any(m.startswith("rank_variants skipped") for m in logs)
    assert any("retrying score_variants (attempt 2)" in m for m in logs)
    (answer,) = [f for f in frames if f["type"] == "message" and f["agent"] == "synthesizer"]
    assert "Incomplete run" in answer["content"]
    assert types(frames).count("complete") == 1
    assert containers_mounting(server.workspace("miss1")) == []


def test_a_run_that_crashes_releases_the_browser_and_keeps_the_socket(
    serve: Callable[[str], LiveServer],
) -> None:
    """The provider is down: the browser hears why, and can ask again at once."""
    # Arrange
    server = serve("provider_down")

    # Act
    with connect(server.ws_url) as socket:
        query(socket, "down1")
        first = frames_until(socket, "complete")
        query(socket, "down1", content="Try again")
        second = frames_until(socket, "complete")

    # Assert
    for frames in (first, second):
        assert types(frames) == ["error", "complete"]
        assert "HTTP 503" in frames[0]["message"]
    assert len(server.model.calls_of("plan")) == 2
    assert containers_mounting(server.workspace("down1")) == []


def test_a_steer_sent_mid_run_is_acknowledged_and_reaches_later_nodes(
    serve: Callable[[str], LiveServer],
) -> None:
    """Steering exists to change a run in flight, so it must land in flight.

    gc_content is held by the script until the test lets it go. The steer is
    sent while it is held; its acknowledgement must arrive before the run
    ends, and the node that starts after it must be told.
    """
    # Arrange
    server = serve("steerable")
    gate = server.model.scenario.gates["gc_content"]
    note = "Report GC as a percentage, not a fraction."

    # Act
    try:
        with connect(server.ws_url) as socket:
            query(socket, "steer1")
            frames_until_held = []
            while not any(
                f["type"] == "agent_update" and f["node_id"] == "gc_content"
                for f in frames_until_held
            ):
                frames_until_held.append(receive(socket))
            socket.send(json.dumps({"type": "steer", "content": note}))
            reply = frames_until(socket, "steering_received", "complete")
            gate.set()
            if reply[-1]["type"] != "complete":
                frames_until(socket, "complete")
    finally:
        gate.set()

    # Assert
    assert reply[-1] == {"type": "steering_received", "content": note}, (
        "the steer was only acknowledged after the run had finished"
    )
    (downstream,) = server.model.code_calls("gc_windows")
    assert note in downstream.prompt


def test_the_rest_fallback_runs_the_same_pipeline(serve: Callable[[str], LiveServer]) -> None:
    """Without a socket the browser posts the query and waits for the whole answer."""
    # Arrange
    server = serve("happy")

    # Act
    with httpx.Client(base_url=server.url, timeout=FRAME_TIMEOUT_SEC * 2) as client:
        response = client.post(
            "/api/query", json={"content": "Characterise this ORF", "session_id": "rest1"}
        )

    # Assert
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["session_id"] == "rest1"
    gc = round(gc_fraction(Seq(SEQUENCE)), 4)
    assert f"is {gc}" in body["answer"]
    assert {entry["name"] for entry in body["artifacts"]} == HAPPY_FILES
    assert (
        json.loads((server.workspace("rest1") / "gc_content.json").read_text())["gc_fraction"] == gc
    )
    assert containers_mounting(server.workspace("rest1")) == []
