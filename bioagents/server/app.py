"""The web application: the v2 runtime behind the UI that already exists.

The previous server was 2,549 lines in one module, holding routing, session
state, tool-approval policy, an admin database, demo fixtures and the agent
graph's streaming adapter. Most of it existed to translate between the graph's
internals and the browser; with that translation now in :mod:`events`, what is
left is a socket, a thread and a handful of small reads.

A run happens on a worker thread because the runtime is synchronous — it waits
on a container, not on a coroutine — and its frames reach the socket through a
queue. That is also what makes steering work: the request handler stays
responsive while the run is going, so a steer arrives at the blackboard rather
than queueing behind the work it is meant to change.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from bioagents.core.blackboard import Blackboard
from bioagents.core.llm import tier_models
from bioagents.core.plan import ALL_ROLES
from bioagents.core.run import RunConfig, run_task
from bioagents.sandbox.container import DEFAULT_IMAGE
from bioagents.server.admin.panel import build_router
from bioagents.server.events import EventTranslator
from bioagents.server.kg import EntityCards, build_kg_router

if TYPE_CHECKING:
    from bioagents.core.llm import Chat
    from bioagents.server.admin.panel import AdminPanel, RunRecorder

logger = logging.getLogger(__name__)

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
WORKSPACE_ROOT = Path(os.getenv("BIOAGENTS_WORKSPACE_ROOT", "generated_artifacts/sessions"))

#: Uploads are bounded; the previous server read whole files into memory.
MAX_UPLOAD_BYTES = 64 * 1024 * 1024
UPLOAD_CHUNK = 1024 * 1024

#: What the client shows in its artifact list, by extension.
ARTIFACT_KINDS = {
    ".pdb": "pdb",
    ".cif": "pdb",
    ".csv": "data",
    ".tsv": "data",
    ".json": "data",
    ".png": "image",
    ".jpg": "image",
    ".svg": "image",
    ".pt": "model",
    ".pkl": "model",
    ".txt": "text",
    ".md": "text",
    ".fasta": "text",
    ".fa": "text",
    ".faa": "text",
    ".smi": "text",
    ".smiles": "text",
    ".sdf": "text",
    ".pdbqt": "text",
}


def artifact_entry(path: Path, root: Path) -> dict[str, Any]:
    """One row of the artifact panel."""
    stat = path.stat()
    return {
        "name": path.name,
        "path": path.relative_to(root).as_posix(),
        "type": ARTIFACT_KINDS.get(path.suffix.lower(), "file"),
        "size": stat.st_size,
        "modified": stat.st_mtime,
    }


def list_artifacts(root: Path) -> list[dict[str, Any]]:
    """Everything a run left behind, newest first."""
    if not root.is_dir():
        return []
    files = [p for p in root.rglob("*") if p.is_file() and not p.name.startswith(".")]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [artifact_entry(p, root) for p in files]


@dataclass
class Session:
    """One browser tab's run."""

    id: str
    workspace: Path
    blackboard: Blackboard = field(default_factory=Blackboard)
    started_at: float = field(default_factory=time.time)


def create_app(  # debt: split before adding to it  # noqa: C901, PLR0915
    *,
    chat: Chat | None = None,
    image: str = DEFAULT_IMAGE,
    admin: AdminPanel | None = None,
    kg_cards: EntityCards | None = None,
) -> FastAPI:
    """Build the application.

    Args:
        chat: Model access, injectable so the app can be tested without a
            provider.
        image: Sandbox image for runs started through the UI.
        admin: The dashboard. Omit it and nothing is recorded and the
            ``/api/admin`` routes do not exist — which is what tests want,
            and what keeps a test run out of the deployment's database.
            :meth:`AdminPanel.from_env` is what the real server passes.
        kg_cards: Knowledge-graph entity cards. Omit it and they are built
            from ``CROSSBAR_API_KEY`` on first use.
    """
    app = FastAPI(title="BioAgents")
    sessions: dict[str, Session] = {}
    if admin is not None:
        app.include_router(build_router(admin))
    app.include_router(build_kg_router(kg_cards))

    if (FRONTEND_DIR / "static").is_dir():
        app.mount("/static", StaticFiles(directory=FRONTEND_DIR / "static"), name="static")

    # -- pages ----------------------------------------------------------

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")

    if admin is not None:

        @app.get("/admin")
        async def admin_page() -> FileResponse:
            # The page itself is public; everything on it is not. The password
            # form is the first thing it draws, and no data reaches the DOM
            # until /api/admin/login has handed back a token.
            return FileResponse(FRONTEND_DIR / "admin.html")

    # -- small reads ----------------------------------------------------

    @app.get("/health")
    async def health() -> JSONResponse:
        # The container healthcheck polls this; it must not touch Docker or a
        # model, or an unhealthy sandbox would also mark the web tier dead.
        return JSONResponse({"status": "ok"})

    @app.get("/api/llm/config")
    async def llm_config() -> JSONResponse:
        # Model names only. A key that reached the browser would be a key the
        # browser could leak.
        return JSONResponse({"tiers": tier_models()})

    @app.get("/api/sandbox/status")
    async def sandbox_status() -> JSONResponse:
        return JSONResponse({"image": image, "sessions": len(sessions)})

    @app.get("/api/tools/registry")
    async def tools_registry() -> JSONResponse:
        # v2 agents write code rather than choosing from a tool list, so what
        # the UI can honestly show is the roster of roles.
        return JSONResponse({"roles": sorted(ALL_ROLES), "library": "biokit"})

    @app.get("/api/demo/artifacts")
    async def demo_artifacts(session_id: str | None = None) -> JSONResponse:
        session = sessions.get(session_id or "")
        root = session.workspace if session else WORKSPACE_ROOT
        return JSONResponse({"artifacts": list_artifacts(root)})

    def resolve_in_workspace(relative: str, session_id: str | None) -> Path | None:
        """The file *relative* names inside the session's workspace, or None.

        A path that climbs out of the workspace is refused by shape rather
        than by pattern-matching the string, so neither "../" nor an absolute
        path nor a symlink pointing outside can reach the host's filesystem.
        """
        session = sessions.get(session_id or "")
        # A workspace is a directory and outlives the process that made it;
        # the session map does not. Resolving only through the map made
        # every artifact of every earlier run a 404 after a restart, with
        # the files still on disk where the run had left them.
        root = session.workspace.resolve() if session else _workspace_for(session_id)
        if root is None:
            return None
        target = (root / relative).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            return None
        return target

    @app.get("/api/demo/structure/{identifier}")
    async def demo_structure(identifier: str, session_id: str | None = None) -> JSONResponse:
        target = resolve_in_workspace(identifier, session_id)
        if target is None:
            return JSONResponse({"error": "no such structure"}, status_code=404)
        return JSONResponse({"pdbContent": target.read_text(encoding="utf-8", errors="replace")})

    @app.get("/api/download")
    async def download(path: str, session_id: str | None = None) -> Response:
        """Serve one of a run's artifacts back to the browser.

        The artifact list hands the client a path relative to the workspace
        and the client asks for it back, to preview an image or to save a
        file. Without this the whole artifact panel was decorative.
        """
        target = resolve_in_workspace(path, session_id)
        if target is None:
            return JSONResponse({"error": "no such artifact"}, status_code=404)
        return FileResponse(target, filename=target.name)

    @app.post("/api/upload")
    async def upload(file: UploadFile, session_id: str | None = None) -> JSONResponse:
        session = _session(sessions, session_id)
        name = Path(file.filename or "upload.dat").name
        target = session.workspace / name
        target.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with target.open("wb") as handle:
            while chunk := await file.read(UPLOAD_CHUNK):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    handle.close()
                    target.unlink(missing_ok=True)
                    return JSONResponse({"error": "file too large"}, status_code=413)
                handle.write(chunk)
        return JSONResponse(
            {
                "name": name,
                "path": name,
                "type": ARTIFACT_KINDS.get(target.suffix.lower(), "file"),
                "size": written,
                "session_id": session.id,
            }
        )

    @app.post("/api/clear-artifacts")
    async def clear_artifacts(session_id: str | None = None) -> JSONResponse:
        session = sessions.get(session_id or "")
        workspace = session.workspace if session else _workspace_for(session_id)
        if workspace is None:
            return JSONResponse({"removed": 0})
        removed = 0
        for path in workspace.rglob("*"):
            if path.is_file():
                path.unlink()
                removed += 1
        return JSONResponse({"removed": removed})

    @app.post("/api/query")
    async def query(request: Request, payload: dict[str, Any]) -> JSONResponse:
        """REST fallback: the same run, without the live frames."""
        session = _session(sessions, payload.get("session_id"))
        task = str(payload.get("content") or "")
        recorder = _recorder(admin, request_origin(request), session, task)
        try:
            result = await asyncio.to_thread(
                run_task,
                task,
                RunConfig.interactive(workspace=session.workspace, image=image),
                chat=chat,
                blackboard=session.blackboard,
            )
        except Exception as exc:
            if recorder is not None:
                recorder.crashed(f"{type(exc).__name__}: {exc}")
            raise
        if recorder is not None:
            recorder.finished(result)
        return JSONResponse(
            {
                "answer": result.answer,
                "ok": result.ok,
                "session_id": session.id,
                "artifacts": list_artifacts(session.workspace),
            }
        )

    # -- the socket -----------------------------------------------------

    @app.websocket("/ws")
    async def socket(websocket: WebSocket) -> None:
        await websocket.accept()
        session: Session | None = None
        running: asyncio.Task[None] | None = None
        origin = socket_origin(websocket)
        try:
            while True:
                message = await websocket.receive_json()
                kind = message.get("type")
                if kind == "query":
                    # One run per socket at a time, in the order they were asked.
                    await _settle(running)
                    session = _session(sessions, message.get("session_id"))
                    task = str(message.get("content") or "")
                    # Started, not awaited. Awaiting it here stopped this loop
                    # reading until the run was over, so a steer sent mid-run
                    # was acknowledged after `complete` and reached no node.
                    running = asyncio.create_task(
                        _run_over_socket(
                            websocket,
                            session,
                            task,
                            chat,
                            image,
                            recorder=_recorder(admin, origin, session, task),
                        )
                    )
                elif kind == "steer":
                    note = str(message.get("content") or "")
                    if session is not None:
                        session.blackboard.steer(note)
                    await websocket.send_json({"type": "steering_received", "content": note})
                else:
                    logger.debug("ignoring client message of type %r", kind)
        except WebSocketDisconnect:
            logger.info("client disconnected")
        finally:
            # The run outlives a closed tab -- it is a thread and cannot be
            # cancelled -- but its task must still be collected.
            await _settle(running)

    return app


def _workspace_for(session_id: str | None) -> Path | None:
    """The directory a past session's files are in, if the id names one.

    The id becomes a path component here, so it is refused by shape the way
    a file path already was: anything that does not land directly inside the
    workspace root is not a session id, whatever it is.
    """
    key = str(session_id or "").strip()
    if not key:
        return None
    root = WORKSPACE_ROOT.resolve()
    candidate = (root / key).resolve()
    if candidate.parent != root or not candidate.is_dir():
        return None
    return candidate


async def _settle(running: asyncio.Task[None] | None) -> None:
    """Wait for a socket's run to end, logging rather than raising its failure.

    A run that failed to reach its client -- the tab closed mid-run -- has
    nobody left to tell, and must not take the socket handler down with it.
    """
    if running is None:
        return
    try:
        await running
    except Exception:
        logger.exception("a run's frames could not all be delivered")


def _session(sessions: dict[str, Session], session_id: str | None) -> Session:
    """Find or start a session. Each gets its own workspace."""
    key = str(session_id or "").strip() or f"s{int(time.time() * 1000)}"
    existing = sessions.get(key)
    if existing is not None:
        return existing
    workspace = (WORKSPACE_ROOT / key).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    session = Session(id=key, workspace=workspace)
    sessions[key] = session
    return session


def request_origin(request: Request) -> tuple[str, str]:
    """Where a REST request came from: address and user agent."""
    address = request.client.host if request.client else ""
    return address, request.headers.get("user-agent", "")


def socket_origin(websocket: WebSocket) -> tuple[str, str]:
    """Where a socket connection came from: address and user agent."""
    address = websocket.client.host if websocket.client else ""
    return address, websocket.headers.get("user-agent", "")


def _recorder(
    admin: AdminPanel | None, origin: tuple[str, str], session: Session, task: str
) -> RunRecorder | None:
    """Open a dashboard record for this run, when there is a dashboard."""
    if admin is None:
        return None
    client_id = admin.note_visitor(*origin)
    return admin.recorder(session_id=session.id, client_id=client_id, task=task)


async def _run_over_socket(  # debt: split before adding to it  # noqa: C901
    websocket: WebSocket,
    session: Session,
    task: str,
    chat: Chat | None,
    image: str,
    *,
    recorder: RunRecorder | None = None,
) -> None:
    """Run *task*, forwarding translated frames as they happen.

    The run is synchronous and lives on a worker thread; its events arrive
    through a queue so the socket keeps reading while the work goes on. That
    responsiveness is what lets a steer land mid-run instead of after it.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
    translator = EventTranslator()

    def emit(kind: str, payload: dict[str, Any]) -> None:
        if recorder is not None:
            recorder.event(kind, payload)
        loop.call_soon_threadsafe(queue.put_nowait, (kind, payload))

    def work() -> None:
        try:
            # run_task emits its own `answer` event through on_event, which is
            # what closes the run for the client. Emitting one here too sent
            # the browser a second answer and a second `complete`.
            result = run_task(
                task,
                RunConfig.interactive(workspace=session.workspace, image=image),
                chat=chat,
                on_event=emit,
                blackboard=session.blackboard,
            )
            if recorder is not None:
                recorder.finished(result)
        except Exception as exc:  # the socket must hear about it either way
            logger.exception("run failed")
            if recorder is not None:
                recorder.crashed(f"{type(exc).__name__}: {exc}")
            emit("run_crashed", {"error": f"{type(exc).__name__}: {exc}"})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    task_handle = asyncio.create_task(asyncio.to_thread(work))
    try:
        while (item := await queue.get()) is not None:
            kind, payload = item
            if kind == "run_crashed":
                await websocket.send_json({"type": "error", "message": payload["error"]})
                await websocket.send_json({"type": "complete"})
                continue
            for frame in translator.feed(kind, payload):
                await websocket.send_json(frame)
        for frame in _artifact_frames(session.workspace):
            await websocket.send_json(frame)
    finally:
        await task_handle


def _artifact_frames(workspace: Path) -> list[dict[str, Any]]:
    """One frame per file the run left behind."""
    return [
        {"type": "artifact", "artifact": entry} for entry in list_artifacts(workspace.resolve())
    ]


__all__ = [
    "MAX_UPLOAD_BYTES",
    "Session",
    "artifact_entry",
    "create_app",
    "list_artifacts",
    "request_origin",
    "socket_origin",
]
