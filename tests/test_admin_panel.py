"""Tests for the dashboard's recorder, its retention, and the routes around them.

The rule this module lives under is that the dashboard may never break a run:
a crash in bookkeeping must be logged and swallowed, because a run that
produced an answer is more valuable than the record of it. That rule is
untestable by inspection -- the only way to know it holds is to make the store
fail and watch the recorder carry on, which is most of what is below.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pytest
from fastapi.testclient import TestClient

from bioagents.server.admin.auth import AdminAuth
from bioagents.server.admin.panel import RECORDED_EVENTS, AdminPanel, RunRecorder
from bioagents.server.admin.store import AdminStore
from bioagents.server.app import create_app

if TYPE_CHECKING:
    from pathlib import Path

PASSWORD = "open-sesame"


@pytest.fixture
def store(tmp_path: Path) -> AdminStore:
    return AdminStore(tmp_path / "admin.db")


@pytest.fixture
def panel(store: AdminStore) -> AdminPanel:
    return AdminPanel(store, AdminAuth(password=PASSWORD))


@pytest.fixture
def client(panel: AdminPanel) -> TestClient:
    return TestClient(create_app(admin=panel))


def _sign_in(client: TestClient) -> dict[str, str]:
    token = client.post("/api/admin/login", json={"password": PASSWORD}).json()["token"]
    return {"Authorization": f"Bearer {token}"}


# -- stand-ins for the runtime's own result objects ------------------------


@dataclass
class _Outcome:
    node_id: str = "n1"
    role: str = "coder"
    status: str = "ok"
    attempts: int = 1
    elapsed_sec: float = 1.5
    detail: str = ""


@dataclass
class _Report:
    outcomes: list[_Outcome] = field(default_factory=lambda: [_Outcome()])


@dataclass
class _Usage:
    total_tokens: int | None = 100
    calls: int | None = 2


@dataclass
class _RunResult:
    ok: bool = True
    elapsed_sec: float = 2.0
    answer: str | None = "the answer"
    usage: Any = field(default_factory=_Usage)
    report: _Report = field(default_factory=_Report)


class _BrokenStore:
    """A store whose every write fails, as a full or locked disk would."""

    def __getattr__(self, name: str) -> Any:
        def fail(*_args: Any, **_kwargs: Any) -> None:
            raise OSError(f"disk is full ({name})")

        return fail


# --------------------------------------------------------------------------
# The recorder: what it keeps, and what it refuses to break
# --------------------------------------------------------------------------


def test_only_the_structural_events_are_kept(store: AdminStore, panel: AdminPanel) -> None:
    """Keeping every streamed token would turn the event log into a
    transcript archive and tell a debugger nothing the answer does not."""
    # Arrange
    recorder = panel.recorder(session_id="s", client_id="c", task="do it")

    # Act
    recorder.event("node_started", {"node_id": "n1"})
    recorder.event("token", {"text": "a"})
    recorder.event("run_finished", {"ok": True})

    # Assert
    kinds = [event["kind"] for event in store.run_events(recorder.run_id)]
    assert kinds == ["node_started", "run_finished"]
    assert "token" not in RECORDED_EVENTS


def test_a_finished_run_is_recorded_with_its_totals_and_its_nodes(
    store: AdminStore, panel: AdminPanel
) -> None:
    """These are the numbers the dashboard's run list is built from."""
    # Arrange
    recorder = panel.recorder(session_id="s", client_id="c", task="do it")

    # Act
    recorder.finished(_RunResult(report=_Report([_Outcome(node_id="n1", role="planner")])))

    # Assert
    detail = store.run_detail(recorder.run_id)
    assert detail is not None
    assert detail["status"] == "ok"
    assert detail["tokens"] == 100
    assert detail["calls"] == 2
    assert detail["answer"] == "the answer"
    assert [node["role"] for node in detail["nodes"]] == ["planner"]


def test_a_run_whose_provider_reported_no_usage_is_recorded_as_zero_not_as_a_crash(
    store: AdminStore, panel: AdminPanel
) -> None:
    """``None`` tokens reaching ``int()`` is a TypeError inside bookkeeping,
    which would lose the record of a run that actually succeeded."""
    # Arrange
    recorder = panel.recorder(session_id="s", client_id="c", task="do it")

    # Act
    recorder.finished(_RunResult(usage=_Usage(total_tokens=None, calls=None), answer=None))

    # Assert
    detail = store.run_detail(recorder.run_id)
    assert detail is not None
    assert detail["tokens"] == 0
    assert detail["calls"] == 0
    assert detail["answer"] == ""


def test_a_failed_run_is_recorded_as_failed_rather_than_dropped(
    store: AdminStore, panel: AdminPanel
) -> None:
    """A dashboard that only shows successes is worse than no dashboard."""
    # Arrange
    recorder = panel.recorder(session_id="s", client_id="c", task="do it")

    # Act
    recorder.finished(_RunResult(ok=False))

    # Assert
    detail = store.run_detail(recorder.run_id)
    assert detail is not None
    assert detail["status"] == "failed"


def test_a_store_failure_while_finishing_is_logged_and_does_not_sink_the_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The run has already produced its answer. Losing it because the
    dashboard's disk filled up is the wrong trade, every time."""
    # Arrange
    recorder = RunRecorder(_BrokenStore(), "run-1")  # type: ignore[arg-type]

    # Act
    with caplog.at_level("WARNING"):
        recorder.finished(_RunResult())

    # Assert
    assert "could not record run run-1" in caplog.text


def test_a_store_failure_while_recording_a_crash_is_logged_and_swallowed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Same rule, on the path that is already handling a failure."""
    # Arrange
    recorder = RunRecorder(_BrokenStore(), "run-1")  # type: ignore[arg-type]

    # Act
    with caplog.at_level("WARNING"):
        recorder.crashed("it exploded")

    # Assert
    assert "could not record crash of run run-1" in caplog.text


def test_a_crashed_run_keeps_the_error_that_ended_it(store: AdminStore, panel: AdminPanel) -> None:
    # Arrange
    recorder = panel.recorder(session_id="s", client_id="c", task="do it")

    # Act
    recorder.crashed("ValueError: no such ligand")

    # Assert
    detail = store.run_detail(recorder.run_id)
    assert detail is not None
    assert detail["status"] == "crashed"
    assert "no such ligand" in detail["error"]


def test_each_recorder_gets_its_own_run_id(panel: AdminPanel) -> None:
    """Two runs sharing an id would overwrite each other's record."""
    # Act
    first = panel.recorder(session_id="s", client_id="c", task="a")
    second = panel.recorder(session_id="s", client_id="c", task="b")

    # Assert
    assert first.run_id != second.run_id


def test_a_visitor_is_recorded_by_fingerprint_and_the_address_is_not_kept(
    store: AdminStore, panel: AdminPanel
) -> None:
    """The dashboard can tell two visitors apart without the database holding
    anything that identifies either of them."""
    # Act
    fingerprint = panel.note_visitor("203.0.113.9", "Firefox")

    # Assert
    clients = store.clients()
    assert [row["id"] for row in clients] == [fingerprint]
    assert "203.0.113.9" not in fingerprint
    assert all("203.0.113.9" not in str(value) for row in clients for value in row.values())


# --------------------------------------------------------------------------
# The store: telemetry failures, and retention
# --------------------------------------------------------------------------


def test_an_unserialisable_event_payload_is_dropped_rather_than_raised(
    store: AdminStore, caplog: pytest.LogCaptureFixture
) -> None:
    """``record_event`` is called from inside a running node. Raising there
    would end the node over a logging problem."""
    # Arrange
    circular: dict[str, Any] = {}
    circular["self"] = circular
    store.start_run("r1", task="t", session_id="s", client_id="c")

    # Act
    with caplog.at_level("DEBUG", logger="bioagents.server.admin.store"):
        store.record_event("r1", "node_started", circular)

    # Assert
    assert store.run_events("r1") == []
    assert "could not record event" in caplog.text


def test_pruning_drops_old_runs_with_their_nodes_and_events(store: AdminStore) -> None:
    """Without this the database grows without bound on a long-lived server."""
    # Arrange: one run backdated past the window, one inside it.
    for run_id in ("old", "new"):
        store.start_run(run_id, task="t", session_id="s", client_id="c")
        store.record_event(run_id, "node_started", {"node_id": "n1"})
        store.finish_run(
            run_id,
            ok=True,
            elapsed=1.0,
            tokens=1,
            calls=1,
            answer="a",
            nodes=[{"node_id": "n1", "role": "coder", "status": "ok"}],
        )
    with store._connect() as connection:
        connection.execute(
            "UPDATE runs SET started_at = ? WHERE id = 'old'", (time.time() - 40 * 86400,)
        )

    # Act
    dropped = store.prune(keep_days=30.0)

    # Assert
    assert dropped == 1
    assert store.run_detail("old") is None
    assert store.run_events("old") == []
    assert store.run_detail("new") is not None


def test_pruning_a_young_database_removes_nothing(store: AdminStore) -> None:
    """A retention sweep that ate today's runs would be worse than none."""
    # Arrange
    store.start_run("r1", task="t", session_id="s", client_id="c")

    # Act
    dropped = store.prune(keep_days=30.0)

    # Assert
    assert dropped == 0
    assert store.run_detail("r1") is not None


def test_the_retention_window_is_what_decides_which_runs_go(store: AdminStore) -> None:
    """keep_days is the whole policy; an ignored argument would silently keep
    the default forever."""
    # Arrange
    store.start_run("r1", task="t", session_id="s", client_id="c")
    with store._connect() as connection:
        connection.execute(
            "UPDATE runs SET started_at = ? WHERE id = 'r1'", (time.time() - 2 * 86400,)
        )

    # Act / Assert
    assert store.prune(keep_days=7.0) == 0
    assert store.prune(keep_days=1.0) == 1


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------


def test_a_runs_events_are_served_to_a_signed_in_reader(
    client: TestClient, panel: AdminPanel
) -> None:
    """The event stream is how a failure is explained after the fact."""
    # Arrange
    recorder = panel.recorder(session_id="s", client_id="c", task="do it")
    recorder.event("node_failed", {"node_id": "n1", "detail": "boom"})
    headers = _sign_in(client)

    # Act
    response = client.get(f"/api/admin/runs/{recorder.run_id}/events", headers=headers)

    # Assert
    assert response.status_code == 200
    events = response.json()["events"]
    assert [event["kind"] for event in events] == ["node_failed"]
    assert "boom" in events[0]["payload"]


def test_the_events_of_a_run_are_not_served_to_an_unsigned_reader(
    client: TestClient, panel: AdminPanel
) -> None:
    """They contain every task every visitor asked for."""
    # Arrange
    recorder = panel.recorder(session_id="s", client_id="c", task="do it")

    # Act / Assert
    assert client.get(f"/api/admin/runs/{recorder.run_id}/events").status_code == 401


def test_a_burst_of_wrong_passwords_is_answered_with_too_many_requests(
    tmp_path: Path,
) -> None:
    """429 rather than 401 is the point: 'locked out' and 'wrong password'
    are different problems for the person at the keyboard, and a correct
    guess at the end of a burst is what a successful brute force looks like."""
    # Arrange
    panel = AdminPanel(
        AdminStore(tmp_path / "admin.db"),
        AdminAuth(password=PASSWORD, max_attempts=3, lockout_sec=300.0),
    )
    client = TestClient(create_app(admin=panel))

    # Act
    codes = [
        client.post("/api/admin/login", json={"password": "nope"}).status_code for _ in range(3)
    ]
    locked = client.post("/api/admin/login", json={"password": PASSWORD})

    # Assert
    assert codes == [401, 401, 401]
    assert locked.status_code == 429
    assert "too many failed attempts" in locked.json()["error"]


def test_logging_out_without_a_bearer_header_is_accepted_quietly(
    client: TestClient,
) -> None:
    """A browser that lost its token still calls logout on the way out; that
    is not an error worth a 4xx."""
    # Act
    bare = client.post("/api/admin/logout")
    wrong_scheme = client.post("/api/admin/logout", headers={"Authorization": "Basic abc"})

    # Assert
    assert bare.status_code == 200
    assert bare.json() == {"ok": True}
    assert wrong_scheme.status_code == 200


def test_logging_out_really_revokes_the_token_it_was_given(client: TestClient) -> None:
    """Otherwise a shared machine keeps the dashboard open after sign-out."""
    # Arrange
    headers = _sign_in(client)
    assert client.get("/api/admin/stats", headers=headers).status_code == 200

    # Act
    client.post("/api/admin/logout", headers=headers)

    # Assert
    assert client.get("/api/admin/stats", headers=headers).status_code == 401


def test_a_session_token_stops_working_once_its_ttl_has_elapsed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stolen tokens should not stay valid forever once their TTL expires."""
    # Arrange
    now = [1000.0]
    monkeypatch.setattr("bioagents.server.admin.auth.time.monotonic", lambda: now[0])
    auth = AdminAuth(password=PASSWORD, ttl_sec=60.0)
    token = auth.login(PASSWORD)
    assert auth.verify(token) is True

    # Act: advance clock to the exact expiry boundary
    now[0] = 1060.0

    # Assert: expired token is rejected and evicted
    assert auth.verify(token) is False
    now[0] = 1010.0
    assert auth.verify(token) is False


def test_logging_out_with_an_empty_token_leaves_live_sessions_untouched() -> None:
    """Calling logout with None or an empty string must be a safe no-op."""
    # Arrange
    auth = AdminAuth(password=PASSWORD)
    live = auth.login(PASSWORD)

    # Act
    auth.logout(None)
    auth.logout("")

    # Assert
    assert auth.verify(live) is True


def test_from_env_builds_a_panel_from_configured_password_and_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The deployed server constructs the panel through from_env; it must pick
    up both the explicit database path and the environment password."""
    # Arrange
    monkeypatch.setenv("BIOAGENTS_ADMIN_PASSWORD", "env-secret")
    db_file = tmp_path / "env_runs.db"

    # Act
    env_panel = AdminPanel.from_env(db_path=db_file)

    # Assert
    assert env_panel.auth.enabled is True
    token = env_panel.auth.login("env-secret")
    assert env_panel.auth.verify(token) is True
    assert db_file.exists()


def test_from_env_uses_default_db_path_when_none_is_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When db_path is omitted, from_env falls back to AdminStore's default path."""
    # Arrange: chdir into tmp_path so the relative default path never writes into the repo.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BIOAGENTS_ADMIN_PASSWORD", "env-secret")

    # Act
    env_panel = AdminPanel.from_env()

    # Assert
    assert (tmp_path / "data" / "bioagents_runs.db").exists()
    assert env_panel.auth.enabled is True
