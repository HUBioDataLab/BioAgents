"""The record a run leaves behind: what ran, which agent failed, what it cost.

The v1 server kept twelve tables describing concepts the rewrite removed —
tool-approval events, engagement prompts, per-step agent decisions — and all
twelve were empty, because nothing had written to them in a long time. This is
the replacement, and it records what the v2 runtime actually produces: runs,
the nodes inside them, and the event stream that explains a failure.

Two rules shape the schema:

* **No addresses.** A visitor is a fingerprint — a salted hash of address and
  user agent — never an IP. The dashboard can tell two visitors apart without
  the database holding anything that identifies either of them.
* **A connection per call.** SQLite objects belong to the thread that made
  them, and runs happen on worker threads. Opening per call costs microseconds
  at this volume and removes a whole class of threading bug.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: A new name on purpose. The v1 database used ``bioagents_admin.db`` and
#: had a ``clients`` table of a different shape, so opening it here would
#: find that table already present and fail on the first insert instead of
#: at startup. A separate file leaves the old one untouched and deletable.
DEFAULT_DB_PATH = Path(os.getenv("BIOAGENTS_ADMIN_DB", "data/bioagents_runs.db"))

#: Mixed into every fingerprint so the hashes in one deployment's database say
#: nothing about another's, and a stolen database cannot be reversed by
#: hashing a list of candidate addresses.
_SALT = os.getenv("BIOAGENTS_ADMIN_SALT", "bioagents-v2")

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id          TEXT PRIMARY KEY,
    session_id  TEXT,
    client_id   TEXT,
    task        TEXT NOT NULL,
    status      TEXT NOT NULL,
    started_at  REAL NOT NULL,
    finished_at REAL,
    elapsed     REAL,
    tokens      INTEGER NOT NULL DEFAULT 0,
    calls       INTEGER NOT NULL DEFAULT 0,
    node_count  INTEGER NOT NULL DEFAULT 0,
    answer      TEXT,
    error       TEXT
);

CREATE TABLE IF NOT EXISTS nodes (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id   TEXT NOT NULL,
    node_id  TEXT NOT NULL,
    role     TEXT NOT NULL,
    status   TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    elapsed  REAL    NOT NULL DEFAULT 0,
    detail   TEXT
);

CREATE TABLE IF NOT EXISTS events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id  TEXT NOT NULL,
    at      REAL NOT NULL,
    kind    TEXT NOT NULL,
    payload TEXT
);

CREATE TABLE IF NOT EXISTS clients (
    id         TEXT PRIMARY KEY,
    first_seen REAL NOT NULL,
    last_seen  REAL NOT NULL,
    seen       INTEGER NOT NULL DEFAULT 0,
    runs       INTEGER NOT NULL DEFAULT 0,
    user_agent TEXT
);

CREATE INDEX IF NOT EXISTS idx_runs_started ON runs(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_nodes_run    ON nodes(run_id);
CREATE INDEX IF NOT EXISTS idx_events_run   ON events(run_id, id);
"""


def client_fingerprint(address: str, user_agent: str) -> str:
    """A stable, non-reversible id for one visitor.

    The address goes in and never comes out: the dashboard can say "this is
    the same visitor as before" without the database being able to say who.
    """
    digest = hashlib.sha256(f"{_SALT}|{address}|{user_agent}".encode())
    return digest.hexdigest()[:16]


#: What each table must have for this code to work. Checked at startup so a
#: database from another version fails with a sentence, not with an
#: ``OperationalError`` halfway through someone's first run.
REQUIRED_COLUMNS = {
    "runs": {"id", "task", "status", "started_at", "tokens", "calls", "node_count"},
    "nodes": {"run_id", "node_id", "role", "status", "attempts", "elapsed"},
    "events": {"run_id", "at", "kind", "payload"},
    "clients": {"id", "first_seen", "last_seen", "seen", "runs"},
}


def _assert_schema(connection: sqlite3.Connection, path: Path) -> None:
    """Fail loudly when *path* is a database this code cannot use."""
    for table, required in REQUIRED_COLUMNS.items():
        present = {row["name"] for row in connection.execute(f"PRAGMA table_info({table})")}
        missing = required - present
        if missing:
            raise RuntimeError(
                f"{path} has a table {table!r} without {sorted(missing)}. "
                "It is probably a database from an earlier version; point "
                "BIOAGENTS_ADMIN_DB at a new file, or delete that one."
            )


class AdminStore:
    """The dashboard's database."""

    #: An event payload is a debugging aid, not an archive; a node that printed
    #: a megabyte of output should not put a megabyte in every page load.
    MAX_PAYLOAD_CHARS = 4000

    def __init__(self, path: Path | str = DEFAULT_DB_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(SCHEMA)
            _assert_schema(connection, self.path)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        # WAL lets the dashboard read while a run is writing; without it a
        # page load can block a node, which is the wrong way round.
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    # -- writes ---------------------------------------------------------

    def start_run(self, run_id: str, *, task: str, session_id: str, client_id: str) -> None:
        """Record a run as soon as it starts, so a crash is still visible."""
        with self._connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO runs "
                "(id, session_id, client_id, task, status, started_at) "
                "VALUES (?, ?, ?, ?, 'running', ?)",
                (run_id, session_id, client_id, task, time.time()),
            )
            connection.execute("UPDATE clients SET runs = runs + 1 WHERE id = ?", (client_id,))

    def finish_run(
        self,
        run_id: str,
        *,
        ok: bool,
        elapsed: float,
        tokens: int,
        calls: int,
        answer: str,
        nodes: list[dict[str, Any]],
    ) -> None:
        """Record the outcome and every node that ran."""
        with self._connect() as connection:
            connection.execute(
                "UPDATE runs SET status = ?, finished_at = ?, elapsed = ?, tokens = ?, "
                "calls = ?, node_count = ?, answer = ? WHERE id = ?",
                (
                    "ok" if ok else "failed",
                    time.time(),
                    elapsed,
                    tokens,
                    calls,
                    len(nodes),
                    answer[:4000],
                    run_id,
                ),
            )
            connection.executemany(
                "INSERT INTO nodes (run_id, node_id, role, status, attempts, elapsed, detail) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        run_id,
                        str(node.get("node_id", "")),
                        str(node.get("role", "")),
                        str(node.get("status", "")),
                        int(node.get("attempts", 0)),
                        float(node.get("elapsed", 0.0)),
                        str(node.get("detail", ""))[:2000],
                    )
                    for node in nodes
                ],
            )

    def crash_run(self, run_id: str, error: str) -> None:
        """Record a run that died before it could report."""
        with self._connect() as connection:
            connection.execute(
                "UPDATE runs SET status = 'crashed', finished_at = ?, error = ? WHERE id = ?",
                (time.time(), error[:4000], run_id),
            )

    def record_event(self, run_id: str, kind: str, payload: dict[str, Any]) -> None:
        """Append one runtime event. Never raises: logging must not break a run."""
        try:
            text = json.dumps(payload, default=str)[: self.MAX_PAYLOAD_CHARS]
            with self._connect() as connection:
                connection.execute(
                    "INSERT INTO events (run_id, at, kind, payload) VALUES (?, ?, ?, ?)",
                    (run_id, time.time(), kind, text),
                )
        except Exception:  # a telemetry failure is not a run failure  # noqa: BLE001
            logger.debug("could not record event %r", kind, exc_info=True)

    def see_client(self, client_id: str, *, user_agent: str = "") -> None:
        """Note that a visitor was here."""
        now = time.time()
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO clients (id, first_seen, last_seen, seen, user_agent) "
                "VALUES (?, ?, ?, 1, ?) "
                "ON CONFLICT(id) DO UPDATE SET last_seen = ?, seen = seen + 1",
                (client_id, now, now, user_agent[:200], now),
            )

    def prune(self, *, keep_days: float = 30.0) -> int:
        """Drop runs older than *keep_days*, with their nodes and events."""
        cutoff = time.time() - keep_days * 86400
        with self._connect() as connection:
            stale = [
                row["id"]
                for row in connection.execute("SELECT id FROM runs WHERE started_at < ?", (cutoff,))
            ]
            for run_id in stale:
                connection.execute("DELETE FROM events WHERE run_id = ?", (run_id,))
                connection.execute("DELETE FROM nodes WHERE run_id = ?", (run_id,))
                connection.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        return len(stale)

    # -- reads ----------------------------------------------------------

    def recent_runs(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """The newest runs, newest first."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM runs ORDER BY started_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]

    def run_detail(self, run_id: str) -> dict[str, Any] | None:
        """One run with its nodes, or None when there is no such run."""
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            nodes = connection.execute(
                "SELECT * FROM nodes WHERE run_id = ? ORDER BY id", (run_id,)
            ).fetchall()
        return {**dict(row), "nodes": [dict(node) for node in nodes]}

    def run_events(self, run_id: str, *, limit: int = 500) -> list[dict[str, Any]]:
        """The event stream of one run, oldest first."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT at, kind, payload FROM events WHERE run_id = ? ORDER BY id LIMIT ?",
                (run_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def clients(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """Visitors, most recently seen first."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM clients ORDER BY last_seen DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]

    def failures(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """Every node that failed recently, newest run first.

        This is the view that pays for the whole table: it answers "which
        specialist is breaking, and with what message" without opening runs
        one at a time.
        """
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT n.run_id, n.node_id, n.role, n.status, n.attempts, n.detail, "
                "r.task, r.started_at FROM nodes n JOIN runs r ON r.id = n.run_id "
                "WHERE n.status != 'ok' ORDER BY r.started_at DESC, n.id LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def stats(self) -> dict[str, Any]:
        """The headline numbers."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS runs, "
                "COALESCE(SUM(status = 'ok'), 0) AS ok, "
                "COALESCE(SUM(status IN ('failed', 'crashed')), 0) AS failed, "
                "COALESCE(SUM(status = 'running'), 0) AS running, "
                "COALESCE(SUM(tokens), 0) AS tokens, "
                "COALESCE(SUM(calls), 0) AS calls, "
                "COALESCE(AVG(elapsed), 0) AS mean_elapsed FROM runs"
            ).fetchone()
            clients = connection.execute("SELECT COUNT(*) AS n FROM clients").fetchone()["n"]
        return {**dict(row), "clients": clients}


__all__ = ["DEFAULT_DB_PATH", "AdminStore", "client_fingerprint"]
