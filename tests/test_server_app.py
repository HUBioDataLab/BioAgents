"""Tests for the web application.

These drive the real ASGI app through a test client, because the things that
go wrong here — a path that climbs out of the workspace, a steer that arrives
after the work it was meant to change, a crash that leaves the browser
spinning forever — are all about the wiring rather than about any one
function.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from fastapi.testclient import TestClient

from bioagents.core.llm import Reply, tier_models
from bioagents.server import app as app_module
from bioagents.server.app import ARTIFACT_KINDS, artifact_entry, create_app, list_artifacts

if TYPE_CHECKING:
    from collections.abc import Sequence

    from bioagents.core.llm import Message

PLAN = json.dumps(
    {
        "goal": "Do the thing",
        "nodes": [
            {
                "id": "work",
                "role": "coder",
                "goal": "Do the thing",
                "depends_on": [],
                "deliverables": [],
                "acceptance": "done",
                "budget_sec": 60,
            }
        ],
    }
)


class StubChat:
    """Answers a plan, some code and an answer, without a provider."""

    def __call__(self, messages: Sequence[Message], *, model: str, timeout: float = 180.0) -> Reply:
        system = messages[0].content
        if "You plan computational biology work" in system:
            text = PLAN
        elif "You write the final answer" in system:
            text = "The thing is done."
        else:
            text = "```python\nprint('working')\nfinal_answer('done')\n```"
        return Reply(text=text, model=model, prompt_tokens=5, completion_tokens=2)


@pytest.fixture
def workspace_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "sessions"
    monkeypatch.setattr(app_module, "WORKSPACE_ROOT", root)
    return root


@pytest.fixture
def client(workspace_root: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """A client whose runs are stubbed at run_task, not at the model."""

    def fake_run(task: str, config: Any, **kwargs: Any) -> Any:
        config.workspace.mkdir(parents=True, exist_ok=True)
        (config.workspace / "result.csv").write_text("a,1\n", encoding="utf-8")
        on_event = kwargs.get("on_event")
        if on_event is not None:
            on_event("node_started", {"node_id": "work", "role": "coder", "goal": "g"})
            on_event("code", {"node_id": "work", "step": 1, "code": "print(1)"})
            on_event("node_finished", {"node_id": "work", "detail": "done"})
            # The real run_task emits this itself; a fake that does not would
            # hide a double `complete` from the browser.
            on_event("answer", {"text": "The thing is done."})
        return _Result(task, config.workspace)

    monkeypatch.setattr(app_module, "run_task", fake_run)
    return TestClient(create_app(chat=StubChat()))


class _Result:
    def __init__(self, task: str, workspace: Path) -> None:
        self.task, self.workspace = task, workspace
        self.answer, self.ok = "The thing is done.", True


# -- small reads --------------------------------------------------------


def test_the_llm_config_carries_model_names_and_nothing_else(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A key that reached the browser would be a key the browser could leak,
    # so the endpoint exposes exactly one thing: which model each tier uses.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-a-real-key-0123456789")

    # Act
    body = client.get("/api/llm/config").json()

    # Assert
    assert set(body) == {"tiers"}
    assert body["tiers"] == tier_models()
    assert "sk-not-a-real-key" not in json.dumps(body)


def test_the_registry_describes_roles_rather_than_tools(client: TestClient) -> None:
    # v2 agents write code; a tool list would be a list of things that do not
    # exist.
    body = client.get("/api/tools/registry").json()

    # Assert
    assert "coder" in body["roles"]
    assert body["library"] == "biokit"


def test_sandbox_status_names_the_image(client: TestClient) -> None:
    assert "image" in client.get("/api/sandbox/status").json()


# -- artifacts ----------------------------------------------------------


def test_artifacts_are_typed_by_extension(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "pose.pdb"
    path.write_text("ATOM\n", encoding="utf-8")

    # Act
    entry = artifact_entry(path, tmp_path)

    # Assert
    assert entry["type"] == "pdb"
    assert entry["name"] == "pose.pdb"
    assert entry["path"] == "pose.pdb"


def test_an_unknown_extension_is_still_listed(tmp_path: Path) -> None:
    # Arrange
    (tmp_path / "thing.xyz").write_text("x", encoding="utf-8")

    # Act / Assert — a file the panel cannot categorise is still a result.
    assert list_artifacts(tmp_path)[0]["type"] == "file"


def test_artifacts_are_newest_first(tmp_path: Path) -> None:
    # Arrange
    import os
    import time

    for name, age in (("old.csv", 100), ("new.csv", 0)):
        path = tmp_path / name
        path.write_text("x", encoding="utf-8")
        os.utime(path, (time.time() - age, time.time() - age))

    # Act / Assert
    assert [a["name"] for a in list_artifacts(tmp_path)] == ["new.csv", "old.csv"]


def test_hidden_files_are_not_results(tmp_path: Path) -> None:
    # Arrange
    (tmp_path / ".cache").write_text("x", encoding="utf-8")

    # Act / Assert
    assert list_artifacts(tmp_path) == []


def test_a_missing_workspace_lists_nothing_rather_than_raising(tmp_path: Path) -> None:
    assert list_artifacts(tmp_path / "never-made") == []


def test_every_declared_kind_is_a_lowercase_extension() -> None:
    # A capitalised key would never match and would fail silently.
    assert all(k.startswith(".") and k == k.lower() for k in ARTIFACT_KINDS)


@pytest.mark.parametrize(
    "filename",
    [
        "p53_sequence.fasta",
        "insulin.fa",
        "proteins.faa",
        "ligands.smi",
        "aspirin.smiles",
        "ibuprofen.sdf",
        "docked.pdbqt",
    ],
)
def test_bio_and_chem_text_artifacts_are_classified_as_text(tmp_path: Path, filename: str) -> None:
    # Arrange
    path = tmp_path / filename
    path.write_text("content\n", encoding="utf-8")

    # Act
    entry = artifact_entry(path, tmp_path)

    # Assert
    assert entry["type"] == "text"
    assert entry["name"] == filename
    assert entry["path"] == filename


# -- structures ---------------------------------------------------------


def test_a_structure_in_the_workspace_is_served(client: TestClient, workspace_root: Path) -> None:
    # Arrange
    client.post("/api/query", json={"content": "go", "session_id": "s1"})
    (workspace_root / "s1" / "pose.pdb").write_text("ATOM 1\n", encoding="utf-8")

    # Act
    body = client.get("/api/demo/structure/pose.pdb", params={"session_id": "s1"}).json()

    # Assert
    assert body["pdbContent"] == "ATOM 1\n"


def test_a_path_that_climbs_out_of_the_workspace_is_refused(
    client: TestClient, workspace_root: Path
) -> None:
    # Arrange: the secret lives next to the sessions directory.
    client.post("/api/query", json={"content": "go", "session_id": "s1"})
    (workspace_root / "secret.txt").write_text("sensitive", encoding="utf-8")

    # Act
    response = client.get("/api/demo/structure/../secret.txt", params={"session_id": "s1"})

    # Assert — refused by shape, not by pattern-matching the string.
    assert response.status_code == 404
    assert "sensitive" not in response.text


def test_a_structure_that_does_not_exist_is_a_404(client: TestClient) -> None:
    assert client.get("/api/demo/structure/nope.pdb").status_code == 404


# -- downloads ----------------------------------------------------------


def test_an_artifact_can_be_downloaded(client: TestClient, workspace_root: Path) -> None:
    # The artifact list hands the client a path and the client asks for it
    # back; without this endpoint every download and image preview was a 404.
    # Arrange
    client.post("/api/query", json={"content": "go", "session_id": "s1"})
    (workspace_root / "s1" / "metrics.json").write_text('{"auroc": 0.94}', encoding="utf-8")

    # Act
    response = client.get("/api/download", params={"path": "metrics.json", "session_id": "s1"})

    # Assert
    assert response.status_code == 200
    assert response.text == '{"auroc": 0.94}'


def test_a_download_path_that_climbs_out_of_the_workspace_is_refused(
    client: TestClient, workspace_root: Path
) -> None:
    # Arrange
    client.post("/api/query", json={"content": "go", "session_id": "s1"})
    (workspace_root / "secret.txt").write_text("sensitive", encoding="utf-8")

    # Act
    response = client.get("/api/download", params={"path": "../secret.txt", "session_id": "s1"})

    # Assert
    assert response.status_code == 404
    assert "sensitive" not in response.text


def test_a_download_of_a_missing_file_is_a_404(client: TestClient) -> None:
    assert client.get("/api/download", params={"path": "nope.csv"}).status_code == 404


def test_a_download_in_a_subdirectory_is_served(client: TestClient, workspace_root: Path) -> None:
    # list_artifacts walks the tree, so the paths it reports are relative and
    # often nested; a matcher that only handled flat names would 404 on them.
    # Arrange
    client.post("/api/query", json={"content": "go", "session_id": "s1"})
    nested = workspace_root / "s1" / "bbbp" / "results"
    nested.mkdir(parents=True)
    (nested / "metrics.json").write_text("{}", encoding="utf-8")

    # Act
    response = client.get(
        "/api/download", params={"path": "bbbp/results/metrics.json", "session_id": "s1"}
    )

    # Assert
    assert response.status_code == 200


# -- uploads ------------------------------------------------------------


def test_an_upload_lands_in_the_session_workspace(client: TestClient, workspace_root: Path) -> None:
    # Act
    body = client.post(
        "/api/upload",
        params={"session_id": "s2"},
        files={"file": ("ligands.smi", b"CCO\n", "text/plain")},
    ).json()

    # Assert
    assert body == {
        "name": "ligands.smi",
        "path": "ligands.smi",
        "type": "text",
        "size": 4,
        "session_id": "s2",
    }
    assert (workspace_root / "s2" / "ligands.smi").read_text(encoding="utf-8") == "CCO\n"


def test_an_upload_reports_artifact_metadata_and_is_downloadable(
    client: TestClient, workspace_root: Path
) -> None:
    # Act: uppercase extension ensures ARTIFACT_KINDS lookup is case-insensitive.
    body = client.post(
        "/api/upload",
        params={"session_id": "s_pdb"},
        files={"file": ("POSE.PDB", b"ATOM 1\n", "chemical/x-pdb")},
    ).json()

    # Assert
    assert body == {
        "name": "POSE.PDB",
        "path": "POSE.PDB",
        "type": "pdb",
        "size": 7,
        "session_id": "s_pdb",
    }
    assert (workspace_root / "s_pdb" / "POSE.PDB").read_text(encoding="utf-8") == "ATOM 1\n"
    download = client.get(
        "/api/download", params={"path": body["path"], "session_id": body["session_id"]}
    )
    assert download.status_code == 200
    assert download.text == "ATOM 1\n"


def test_an_upload_cannot_choose_its_own_directory(
    client: TestClient, workspace_root: Path
) -> None:
    # Arrange / Act
    client.post(
        "/api/upload",
        params={"session_id": "s3"},
        files={"file": ("../../escape.txt", b"x", "text/plain")},
    )

    # Assert — only the basename survives.
    assert (workspace_root / "s3" / "escape.txt").is_file()
    assert not (workspace_root.parent / "escape.txt").exists()


def test_an_oversized_upload_is_refused_and_leaves_nothing_behind(
    client: TestClient, workspace_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 8)

    # Act
    response = client.post(
        "/api/upload",
        params={"session_id": "s4"},
        files={"file": ("big.bin", b"x" * 1024, "application/octet-stream")},
    )

    # Assert
    assert response.status_code == 413
    assert not (workspace_root / "s4" / "big.bin").exists()


# -- sessions -----------------------------------------------------------


def test_two_sessions_do_not_share_a_workspace(client: TestClient, workspace_root: Path) -> None:
    # Arrange / Act
    client.post("/api/upload", params={"session_id": "a"}, files={"file": ("x.txt", b"1")})
    client.post("/api/upload", params={"session_id": "b"}, files={"file": ("y.txt", b"2")})

    # Assert — one tab's files must never show up in another's panel.
    assert [a["name"] for a in list_artifacts(workspace_root / "a")] == ["x.txt"]
    assert [a["name"] for a in list_artifacts(workspace_root / "b")] == ["y.txt"]


def test_clearing_artifacts_empties_only_that_session(
    client: TestClient, workspace_root: Path
) -> None:
    # Arrange
    client.post("/api/upload", params={"session_id": "a"}, files={"file": ("x.txt", b"1")})
    client.post("/api/upload", params={"session_id": "b"}, files={"file": ("y.txt", b"2")})

    # Act
    removed = client.post("/api/clear-artifacts", params={"session_id": "a"}).json()["removed"]

    # Assert
    assert removed == 1
    assert list_artifacts(workspace_root / "b")


def test_clearing_an_unknown_session_is_not_an_error(client: TestClient) -> None:
    assert client.post("/api/clear-artifacts", params={"session_id": "ghost"}).json() == {
        "removed": 0
    }


def test_clearing_artifacts_handles_persisted_session_on_disk(
    client: TestClient, workspace_root: Path
) -> None:
    # Arrange: directory exists on disk (e.g. from before a server restart)
    # without being registered in the in-memory `sessions` map.
    persisted = workspace_root / "persisted_s1"
    (persisted / "nested").mkdir(parents=True)
    (persisted / "report.csv").write_text("a,1\n", encoding="utf-8")
    (persisted / "nested" / "plot.png").write_bytes(b"png")

    sibling = workspace_root / "other_s2"
    sibling.mkdir(parents=True)
    (sibling / "keep.txt").write_text("stay", encoding="utf-8")

    # Act
    body = client.post("/api/clear-artifacts", params={"session_id": "persisted_s1"}).json()

    # Assert
    assert body == {"removed": 2}
    assert list_artifacts(persisted) == []
    assert [a["name"] for a in list_artifacts(sibling)] == ["keep.txt"]


@pytest.mark.parametrize("session_id", ["../escape", "../../etc", "a/../../b", "/abs"])
def test_clearing_artifacts_refuses_session_id_traversal(
    client: TestClient, workspace_root: Path, session_id: str
) -> None:
    # Arrange: create a file outside workspace_root that must not be deleted.
    outside = workspace_root.parent / "keep_secret.txt"
    outside.write_text("precious", encoding="utf-8")

    # Act
    body = client.post("/api/clear-artifacts", params={"session_id": session_id}).json()

    # Assert
    assert body == {"removed": 0}
    assert outside.read_text(encoding="utf-8") == "precious"


# -- the REST fallback --------------------------------------------------


def test_the_rest_fallback_runs_the_task_and_lists_what_it_made(client: TestClient) -> None:
    # Act
    body = client.post("/api/query", json={"content": "do it", "session_id": "r1"}).json()

    # Assert
    assert body["answer"] == "The thing is done."
    assert [a["name"] for a in body["artifacts"]] == ["result.csv"]


# -- the socket ---------------------------------------------------------


def _frames(socket: Any, until: str, limit: int = 60) -> list[dict[str, Any]]:
    """Read frames until one of type *until* arrives."""
    seen: list[dict[str, Any]] = []
    for _ in range(limit):
        frame = socket.receive_json()
        seen.append(frame)
        if frame["type"] == until:
            return seen
    raise AssertionError(f"no {until!r} frame in {[f['type'] for f in seen]}")


def test_a_query_streams_the_run_and_ends_with_complete(client: TestClient) -> None:
    # Act
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "query", "content": "do it", "session_id": "w1"})
        frames = _frames(socket, until="complete")

    # Assert — the client leaves its working state only on `complete`.
    kinds = [f["type"] for f in frames]
    assert "agent_update" in kinds
    assert "code_execution" in kinds
    assert kinds[-1] == "complete"


def test_the_run_reports_its_files_to_the_artifact_panel(client: TestClient) -> None:
    # Act
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "query", "content": "do it", "session_id": "w2"})
        frames = _frames(socket, until="complete")
        artifacts = [socket.receive_json()]

    # Assert
    assert artifacts[0]["type"] == "artifact"
    assert artifacts[0]["artifact"]["name"] == "result.csv"
    assert frames


def test_a_steer_is_acknowledged_and_recorded(client: TestClient) -> None:
    # Arrange
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "query", "content": "do it", "session_id": "w3"})
        _frames(socket, until="complete")
        socket.receive_json()  # the artifact frame

        # Act
        socket.send_json({"type": "steer", "content": "Use the 2024 release."})
        ack = socket.receive_json()

    # Assert
    assert ack == {"type": "steering_received", "content": "Use the 2024 release."}


def test_an_unknown_client_message_is_ignored_rather_than_fatal(client: TestClient) -> None:
    # A newer browser must not be able to kill the socket.
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "from_the_future", "content": "?"})
        socket.send_json({"type": "query", "content": "do it", "session_id": "w4"})
        frames = _frames(socket, until="complete")

    # Assert
    assert frames


def test_a_crashing_run_still_releases_the_browser(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: without the `complete`, the UI spins forever.
    def explode(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("docker is not running")

    monkeypatch.setattr(app_module, "run_task", explode)

    # Act
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "query", "content": "do it", "session_id": "w5"})
        frames = _frames(socket, until="complete")

    # Assert
    assert frames[0]["type"] == "error"
    assert "docker is not running" in frames[0]["message"]


# -- the entry point ----------------------------------------------------


def test_the_server_binds_loopback_by_default() -> None:
    # The app has no authentication of its own, and a run it accepts executes
    # code in a container holding the host's API keys. Binding 0.0.0.0 by
    # default would put that on the network.
    from bioagents.server.__main__ import DEFAULT_HOST

    assert DEFAULT_HOST == "127.0.0.1"


def test_the_host_and_port_can_still_be_set(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    from bioagents.server import __main__ as entry

    captured: dict[str, Any] = {}
    monkeypatch.setattr(entry.uvicorn, "run", lambda app, **kw: captured.update(kw))

    # Act
    entry.main(["--host", "0.0.0.0", "--port", "9000"])

    # Assert
    assert captured["host"] == "0.0.0.0"
    assert captured["port"] == 9000


def test_health_answers_without_touching_docker_or_a_model(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The container healthcheck polls this. If it needed a sandbox, an
    # unhealthy sandbox would also mark the web tier dead and restart it.
    def explode(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("health must not start a run")

    monkeypatch.setattr(app_module, "run_task", explode)

    # Act / Assert
    assert client.get("/health").json() == {"status": "ok"}


def test_the_run_completes_exactly_once(client: TestClient) -> None:
    # run_task emits its own `answer`; the socket emitted one too, so the
    # browser received two answers and two `complete` frames for one run.
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "query", "content": "do it", "session_id": "w6"})
        frames = _frames(socket, until="artifact")

    # Assert
    kinds = [f["type"] for f in frames]
    assert kinds.count("complete") == 1
    assert (
        len([f for f in frames if f["type"] == "message" and f.get("agent") == "synthesizer"]) == 1
    )


def test_a_browser_run_does_not_get_the_benchmark_s_patience() -> None:
    """The web server built its RunConfig with workspace and image only.

    Everything else therefore came from the batch defaults -- an hour for
    the run, 900s and twelve cells for a node -- and "analyse human p53"
    took 15.2 minutes with the sandbox idle for 11 of them. The attempt
    before it spent 27 minutes failing one node twice at full length.
    """
    source = Path("bioagents/server/app.py").read_text(encoding="utf-8")

    assert "RunConfig(workspace=" not in source, "a browser run is using batch budgets"
    assert source.count("RunConfig.interactive(") == 2


class TestArtifactsOutliveTheProcessThatMadeThem:
    """A workspace is a directory; the session dict is only this process's.

    Downloads resolved the workspace through the in-memory session map, so
    restarting the server made every artifact of every earlier session a
    404 — including the structures the viewer fetches, whose files were
    still sitting on disk where the run had left them.
    """

    def test_a_file_is_served_for_a_session_this_process_never_started(
        self, client: TestClient, workspace_root: Path
    ) -> None:
        # Arrange: the directory exists, but nothing has registered "old".
        (workspace_root / "old").mkdir(parents=True)
        (workspace_root / "old" / "fold.pdb").write_text("ATOM', chain A", encoding="utf-8")

        # Act
        response = client.get("/api/download", params={"path": "fold.pdb", "session_id": "old"})

        # Assert
        assert response.status_code == 200
        assert "ATOM" in response.text

    @pytest.mark.parametrize("session_id", ["../escape", "../../etc", "a/../../b", "/abs"])
    def test_a_session_id_cannot_be_used_to_climb_out(
        self, client: TestClient, workspace_root: Path, session_id: str
    ) -> None:
        # Arrange: deriving the root from an id makes the id a path, so it
        # has to be refused by shape exactly as the file path already was.
        secret = workspace_root.parent / "secret.txt"
        secret.write_text("not yours", encoding="utf-8")

        # Act
        response = client.get(
            "/api/download", params={"path": "secret.txt", "session_id": session_id}
        )

        # Assert
        assert response.status_code == 404


# -- pages, artifacts, session reuse, and websocket admin recording -----


def test_index_page_is_served_and_missing_static_dir_does_not_break_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET / serves index.html, and create_app tolerates a missing static dir."""
    # Arrange: fake frontend directory with index.html but no static/ subdirectory.
    (tmp_path / "index.html").write_text("<html>BioAgents</html>", encoding="utf-8")
    monkeypatch.setattr(app_module, "FRONTEND_DIR", tmp_path)
    bare_client = TestClient(create_app())

    # Act
    response = bare_client.get("/")

    # Assert
    assert response.status_code == 200
    assert "BioAgents" in response.text


def test_demo_artifacts_lists_session_files_and_clears_nested_directories_safely(
    client: TestClient, workspace_root: Path
) -> None:
    """/api/demo/artifacts scopes to the requested session (or root), and
    clear-artifacts skips subdirectories while removing files inside them."""
    # Arrange: upload into session 's1' and create a nested subdirectory + file.
    client.post("/api/upload", params={"session_id": "s1"}, files={"file": ("a.txt", b"1")})
    nested_dir = workspace_root / "s1" / "subdir"
    nested_dir.mkdir()
    (nested_dir / "b.txt").write_text("2", encoding="utf-8")

    # Act: list artifacts for the session and for root (unknown session)
    session_list = client.get("/api/demo/artifacts", params={"session_id": "s1"}).json()[
        "artifacts"
    ]
    root_list = client.get("/api/demo/artifacts").json()["artifacts"]
    # Upload again to the same session_id to exercise session reuse.
    reuse = client.post("/api/upload", params={"session_id": "s1"}, files={"file": ("c.txt", b"3")})
    cleared = client.post("/api/clear-artifacts", params={"session_id": "s1"}).json()

    # Assert
    assert {a["name"] for a in session_list} == {"a.txt", "b.txt"}
    assert isinstance(root_list, list)
    assert reuse.json()["session_id"] == "s1"
    assert cleared["removed"] == 3


def test_rest_query_crash_without_admin_panel_returns_500(
    workspace_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When no AdminPanel is configured, a crash in /api/query propagates cleanly."""
    assert workspace_root is not None
    monkeypatch.setattr(
        app_module, "run_task", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    no_admin_client = TestClient(create_app(), raise_server_exceptions=False)

    # Act
    response = no_admin_client.post("/api/query", json={"content": "fail", "session_id": "err1"})

    # Assert
    assert response.status_code == 500


def test_steer_before_any_query_still_acknowledges_without_a_session(client: TestClient) -> None:
    """Sending a steer frame on a fresh WebSocket before any query must still
    return steering_received rather than raising AttributeError on None."""
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "steer", "content": "prefer human"})
        ack = socket.receive_json()

    assert ack == {"type": "steering_received", "content": "prefer human"}


def test_websocket_runs_and_crashes_are_recorded_in_the_admin_panel(
    tmp_path: Path, workspace_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WebSocket runs must feed structural events, completion, and crash records
    into the AdminPanel when one is attached."""
    from types import SimpleNamespace

    from bioagents.server.admin.auth import AdminAuth
    from bioagents.server.admin.panel import AdminPanel
    from bioagents.server.admin.store import AdminStore

    assert workspace_root is not None

    # Arrange
    def fake_ok_run(_task: str, config: Any, **kwargs: Any) -> Any:
        config.workspace.mkdir(parents=True, exist_ok=True)
        (config.workspace / "result.csv").write_text("a,1\n", encoding="utf-8")
        on_event = kwargs.get("on_event")
        if on_event is not None:
            on_event("node_started", {"node_id": "n1", "role": "coder", "goal": "g"})
            on_event("answer", {"text": "done"})
        return SimpleNamespace(
            ok=True,
            elapsed_sec=0.5,
            answer="done",
            usage=SimpleNamespace(total_tokens=42, calls=1),
            report=SimpleNamespace(outcomes=[]),
        )

    monkeypatch.setattr(app_module, "run_task", fake_ok_run)
    store = AdminStore(tmp_path / "ws_admin.db")
    panel = AdminPanel(store, AdminAuth(password="secret"))
    admin_client = TestClient(create_app(admin=panel))

    # Act 1: successful run over /ws
    with admin_client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "query", "content": "succeed", "session_id": "ws-ok"})
        _frames(socket, until="complete")
        socket.receive_json()  # artifact frame

    # Act 2: crashing run over /ws
    monkeypatch.setattr(
        app_module, "run_task", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("ws boom"))
    )
    with admin_client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "query", "content": "crash", "session_id": "ws-err"})
        frames = _frames(socket, until="complete")

    # Assert
    assert frames[0]["type"] == "error"
    runs = {r["task"]: r for r in store.recent_runs(limit=10)}
    assert runs["succeed"]["status"] == "ok"
    assert store.run_events(runs["succeed"]["id"])  # structural events recorded
    assert runs["crash"]["status"] == "crashed"
    assert "ws boom" in (store.run_detail(runs["crash"]["id"]) or {})["error"]


def test_settle_logs_task_exception_and_tolerates_none(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A background websocket run whose client disconnected must log, not crash the handler."""
    import asyncio
    import logging

    async def _run() -> None:
        with caplog.at_level(logging.ERROR, logger="bioagents.server.app"):
            await app_module._settle(None)
        assert caplog.messages == []

        async def _boom() -> None:
            raise RuntimeError("client gone")

        task = asyncio.create_task(_boom())
        with caplog.at_level(logging.ERROR, logger="bioagents.server.app"):
            await app_module._settle(task)

    asyncio.run(_run())
    assert caplog.messages == ["a run's frames could not all be delivered"]


def test_server_main_uses_maintained_websockets_sansio_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """uvicorn must be told WS_PROTOCOL='websockets-sansio', never deprecated websockets.legacy."""
    from bioagents.server import __main__ as server_main

    captured: dict[str, Any] = {}
    monkeypatch.setattr(server_main, "load_env_and_log", lambda: None)
    monkeypatch.setattr(server_main, "create_app", lambda **kw: ("app", kw))
    monkeypatch.setattr(
        server_main.uvicorn, "run", lambda app, **kw: captured.update({"app": app, **kw})
    )

    assert (
        server_main.main(["--host", "127.0.0.1", "--port", "9001", "--log-level", "warning"]) == 0
    )
    assert server_main.WS_PROTOCOL == "websockets-sansio"
    assert captured["ws"] == "websockets-sansio"
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 9001
    assert captured["log_level"] == "warning"
