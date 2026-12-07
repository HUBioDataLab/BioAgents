"""The admin dashboard: its store, its lock, and its routes.

Kept apart from :mod:`bioagents.server.app` on purpose. The application is
about running tasks; this is about watching the application run, and the two
have no business sharing a module — that entanglement is part of why the v1
server reached 2,549 lines.

A panel is off unless something builds one. :meth:`AdminPanel.from_env` is
what the real server calls; tests pass their own, so a test run never writes
to the deployment's database.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import JSONResponse

from bioagents.server.admin.auth import AdminAuth, AuthError
from bioagents.server.admin.store import AdminStore, client_fingerprint

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

#: Events worth keeping. The rest — every token of streamed text — would turn
#: the event log into a transcript archive and tell a debugger nothing it
#: cannot read in the run's answer.
RECORDED_EVENTS = frozenset(
    {
        "run_started",
        "plan_ready",
        "node_started",
        "node_finished",
        "node_failed",
        "node_retry",
        "node_skipped",
        "run_finished",
    }
)


class AdminPanel:
    """Everything the dashboard needs: somewhere to write, and a lock."""

    def __init__(self, store: AdminStore, auth: AdminAuth) -> None:
        self.store = store
        self.auth = auth

    @classmethod
    def from_env(cls, *, db_path: Path | str | None = None) -> AdminPanel:
        """Build the panel the deployed server uses."""
        store = AdminStore(db_path) if db_path is not None else AdminStore()
        return cls(store, AdminAuth())

    # -- recording ------------------------------------------------------

    def note_visitor(self, address: str, user_agent: str) -> str:
        """Record a visit and return the visitor's fingerprint."""
        fingerprint = client_fingerprint(address, user_agent)
        self.store.see_client(fingerprint, user_agent=user_agent)
        return fingerprint

    def recorder(self, *, session_id: str, client_id: str, task: str) -> RunRecorder:
        """A recorder for one run."""
        run_id = uuid.uuid4().hex[:12]
        self.store.start_run(run_id, task=task, session_id=session_id, client_id=client_id)
        return RunRecorder(self.store, run_id)


class RunRecorder:
    """Writes one run's history as it happens.

    Nothing here may raise: a dashboard that breaks a run is worse than no
    dashboard. Every method swallows its own failures and logs them.
    """

    def __init__(self, store: AdminStore, run_id: str) -> None:
        self.store = store
        self.run_id = run_id
        self.started = time.time()

    def event(self, kind: str, payload: dict[str, Any]) -> None:
        """Record one runtime event, if it is one of the interesting ones."""
        if kind in RECORDED_EVENTS:
            self.store.record_event(self.run_id, kind, payload)

    def finished(self, result: Any) -> None:
        """Record a completed run from its :class:`~bioagents.core.run.RunResult`."""
        try:
            self.store.finish_run(
                self.run_id,
                ok=bool(result.ok),
                elapsed=float(result.elapsed_sec),
                tokens=int(getattr(result.usage, "total_tokens", 0) or 0),
                calls=int(getattr(result.usage, "calls", 0) or 0),
                answer=str(result.answer or ""),
                nodes=[
                    {
                        "node_id": outcome.node_id,
                        "role": outcome.role,
                        "status": outcome.status,
                        "attempts": outcome.attempts,
                        "elapsed": outcome.elapsed_sec,
                        "detail": outcome.detail,
                    }
                    for outcome in result.report.outcomes
                ],
            )
        except Exception:  # never let bookkeeping sink a finished run  # noqa: BLE001
            logger.warning("could not record run %s", self.run_id, exc_info=True)

    def crashed(self, error: str) -> None:
        """Record a run that raised."""
        try:
            self.store.crash_run(self.run_id, error)
        except Exception:  # bookkeeping must not mask the crash  # noqa: BLE001
            logger.warning("could not record crash of run %s", self.run_id, exc_info=True)


def build_router(panel: AdminPanel) -> APIRouter:  # debt: split before adding to it  # noqa: C901
    """The ``/api/admin`` routes, all but two of them behind the password."""
    router = APIRouter(prefix="/api/admin")

    def require(authorization: str | None) -> None:
        """Reject anything without a live token."""
        if not panel.auth.enabled:
            raise HTTPException(status_code=503, detail="admin dashboard is not configured")
        header = authorization or ""
        bearer = header[7:] if header.lower().startswith("bearer ") else None
        if not panel.auth.verify(bearer):
            raise HTTPException(status_code=401, detail="not signed in")

    @router.get("/config")
    async def config() -> JSONResponse:
        """Whether the dashboard is available. Public, so the UI can hide it."""
        return JSONResponse({"enabled": panel.auth.enabled})

    @router.post("/login")
    async def login(payload: dict[str, Any]) -> JSONResponse:
        try:
            token = panel.auth.login(str(payload.get("password") or ""))
        except AuthError as exc:
            message = str(exc)
            status = 503 if "not configured" in message else 401
            if "too many" in message:
                status = 429
            # The reason is the point: "locked out" and "wrong password" are
            # different problems for the person at the keyboard.
            return JSONResponse({"error": message}, status_code=status)
        return JSONResponse({"token": token})

    @router.post("/logout")
    async def logout(authorization: str | None = Header(default=None)) -> JSONResponse:
        if authorization and authorization.lower().startswith("bearer "):
            panel.auth.logout(authorization[7:])
        return JSONResponse({"ok": True})

    @router.get("/stats")
    async def stats(authorization: str | None = Header(default=None)) -> JSONResponse:
        require(authorization)
        return JSONResponse(panel.store.stats())

    @router.get("/runs")
    async def runs(
        limit: int = 50, authorization: str | None = Header(default=None)
    ) -> JSONResponse:
        require(authorization)
        return JSONResponse({"runs": panel.store.recent_runs(limit=min(limit, 500))})

    @router.get("/runs/{run_id}")
    async def run_detail(
        run_id: str, authorization: str | None = Header(default=None)
    ) -> JSONResponse:
        require(authorization)
        detail = panel.store.run_detail(run_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="no such run")
        return JSONResponse(detail)

    @router.get("/runs/{run_id}/events")
    async def run_events(
        run_id: str, authorization: str | None = Header(default=None)
    ) -> JSONResponse:
        require(authorization)
        return JSONResponse({"events": panel.store.run_events(run_id)})

    @router.get("/failures")
    async def failures(
        limit: int = 50, authorization: str | None = Header(default=None)
    ) -> JSONResponse:
        require(authorization)
        return JSONResponse({"failures": panel.store.failures(limit=min(limit, 500))})

    @router.get("/clients")
    async def clients(authorization: str | None = Header(default=None)) -> JSONResponse:
        require(authorization)
        return JSONResponse({"clients": panel.store.clients()})

    return router


__all__ = ["RECORDED_EVENTS", "AdminPanel", "RunRecorder", "build_router"]
