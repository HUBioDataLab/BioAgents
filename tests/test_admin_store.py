"""What the admin store has to remember, and what it must not."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest

from bioagents.server.admin.store import AdminStore, client_fingerprint

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def store(tmp_path: Path) -> AdminStore:
    return AdminStore(tmp_path / "admin.db")


def test_a_started_run_is_visible_before_it_finishes(store: AdminStore) -> None:
    store.start_run("r1", task="dock aspirin", session_id="s1", client_id="c1")

    rows = store.recent_runs()

    assert [(row["id"], row["status"]) for row in rows] == [("r1", "running")]


def test_finishing_a_run_records_its_nodes_and_totals(store: AdminStore) -> None:
    store.start_run("r1", task="dock aspirin", session_id="s1", client_id="c1")

    store.finish_run(
        "r1",
        ok=True,
        elapsed=12.5,
        tokens=4000,
        calls=9,
        answer="done",
        nodes=[
            {
                "node_id": "n1",
                "role": "coder",
                "status": "ok",
                "attempts": 1,
                "elapsed": 10.0,
                "detail": "",
            },
            {
                "node_id": "n2",
                "role": "verifier",
                "status": "failed",
                "attempts": 2,
                "elapsed": 2.5,
                "detail": "no file",
            },
        ],
    )

    run = store.run_detail("r1")
    assert run is not None
    assert run["status"] == "ok"
    assert run["tokens"] == 4000
    assert run["node_count"] == 2
    assert [node["role"] for node in run["nodes"]] == ["coder", "verifier"]
    assert run["nodes"][1]["detail"] == "no file"


def test_a_crashed_run_keeps_its_error(store: AdminStore) -> None:
    store.start_run("r1", task="t", session_id="s1", client_id="c1")

    store.crash_run("r1", "SandboxError: Docker is not reachable")

    run = store.run_detail("r1")
    assert run is not None
    assert run["status"] == "crashed"
    assert "Docker is not reachable" in run["error"]


def test_events_are_kept_per_run_and_clipped(store: AdminStore) -> None:
    store.start_run("r1", task="t", session_id="s1", client_id="c1")

    store.record_event("r1", "node_started", {"node_id": "n1", "blob": "x" * 10_000})

    events = store.run_events("r1")
    assert len(events) == 1
    assert events[0]["kind"] == "node_started"
    assert len(events[0]["payload"]) <= store.MAX_PAYLOAD_CHARS


def test_a_client_is_remembered_by_fingerprint_not_by_address(store: AdminStore) -> None:
    store.see_client("c1", user_agent="Firefox")
    store.see_client("c1", user_agent="Firefox")

    clients = store.clients()
    assert len(clients) == 1
    assert clients[0]["runs"] == 0
    assert clients[0]["seen"] == 2


def test_the_fingerprint_does_not_contain_the_address() -> None:
    fingerprint = client_fingerprint("203.0.113.9", "Firefox")

    assert "203.0.113.9" not in fingerprint
    assert fingerprint == client_fingerprint("203.0.113.9", "Firefox")
    assert fingerprint != client_fingerprint("203.0.113.10", "Firefox")


def test_stats_count_what_the_dashboard_shows(store: AdminStore) -> None:
    store.start_run("r1", task="t", session_id="s1", client_id="c1")
    store.finish_run("r1", ok=True, elapsed=1.0, tokens=10, calls=1, answer="a", nodes=[])
    store.start_run("r2", task="t", session_id="s1", client_id="c1")
    store.crash_run("r2", "boom")

    stats = store.stats()

    assert stats["runs"] == 2
    assert stats["ok"] == 1
    assert stats["failed"] == 1
    assert stats["tokens"] == 10


def test_recent_runs_are_newest_first_and_bounded(store: AdminStore) -> None:
    for index in range(5):
        store.start_run(f"r{index}", task="t", session_id="s", client_id="c")
        time.sleep(0.001)

    rows = store.recent_runs(limit=2)

    assert [row["id"] for row in rows] == ["r4", "r3"]


def test_reopening_the_database_keeps_the_history(tmp_path: Path) -> None:
    path = tmp_path / "admin.db"
    AdminStore(path).start_run("r1", task="t", session_id="s", client_id="c")

    assert [row["id"] for row in AdminStore(path).recent_runs()] == ["r1"]


def test_the_store_survives_concurrent_writers(store: AdminStore) -> None:
    import concurrent.futures as futures

    def write(index: int) -> None:
        store.start_run(f"r{index}", task="t", session_id="s", client_id="c")

    with futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(40)))

    assert store.stats()["runs"] == 40


def test_a_database_from_another_version_fails_at_startup(tmp_path: Path) -> None:
    import sqlite3

    path = tmp_path / "legacy.db"
    # The v1 database had a `clients` table of a different shape. Opening it
    # without noticing would fail on the first insert, hours later.
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE clients (id TEXT PRIMARY KEY, name TEXT)")

    with pytest.raises(RuntimeError, match="earlier version"):
        AdminStore(path)
