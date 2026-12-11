"""FastAPI REST + WebSocket Server for Local-First 2D-to-3D Reconstructor."""

from __future__ import annotations

import asyncio
import logging
import mimetypes
from pathlib import Path
import sys
from typing import Any, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.ai_gateway import EngineLockedError, create_ai_gateway
from backend.config import Settings
from backend.database import SessionDatabase
from backend.job_runner import LocalSubprocessRunner
from backend.schemas import ChatMessage, IntakeMode, ProgressInfo, SessionSnapshot, SessionState
from backend.state_machine import SessionLockedError, StateMachine
from backend.storage import LocalDiskStorage

logger = logging.getLogger("core3d.api")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


class ConnectionManager:
    """Manages active WebSocket connections per session_id."""

    def __init__(self) -> None:
        self._connections: dict[str, set[WebSocket]] = {}

    async def connect(self, session_id: str, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.setdefault(session_id, set()).add(ws)

    def disconnect(self, session_id: str, ws: WebSocket) -> None:
        conns = self._connections.get(session_id)
        if conns is not None:
            conns.discard(ws)
            if not conns:
                self._connections.pop(session_id, None)

    async def broadcast(self, session_id: str, event_type: str, data: dict[str, Any]) -> None:
        conns = list(self._connections.get(session_id, set()))
        if not conns:
            return
        message = {"type": event_type, "data": data}
        dead: list[WebSocket] = []
        for ws in conns:
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(session_id, ws)


class CreateSessionRequest(BaseModel):
    prompt: str = ""
    intake_mode: IntakeMode = IntakeMode.UNDECIDED


class SetModeRequest(BaseModel):
    intake_mode: IntakeMode
    prompt: Optional[str] = None


class RelabelRequest(BaseModel):
    from_view: str
    to_view: str


class AIConsentRequest(BaseModel):
    decision: str  # "consent_ai" | "skip_ai_reconstruct"


class ReviewViewRequest(BaseModel):
    action: str  # "approve" | "regenerate"


class ReconstructRequest(BaseModel):
    voxel_resolution: Optional[int] = None


def _raise_http(exc: Exception) -> None:
    if isinstance(exc, (SessionLockedError, EngineLockedError)):
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if isinstance(exc, KeyError):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, ValueError):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if isinstance(exc, FileNotFoundError):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    raise exc


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    cfg = settings or Settings.from_env()
    cfg.workspace_dir.mkdir(parents=True, exist_ok=True)

    storage = LocalDiskStorage(cfg.workspace_dir)
    db = SessionDatabase(cfg.workspace_dir / "app.db")
    runner = LocalSubprocessRunner(
        worker_bin=cfg.core3d_worker_bin,
        work_dir=cfg.workspace_dir / "jobs",
    )
    ai_gateway = create_ai_gateway(cfg)
    sm = StateMachine(db=db, storage=storage, runner=runner, ai_gateway=ai_gateway, settings=cfg)
    ws_manager = ConnectionManager()

    app = FastAPI(
        title="Local-First 2D-to-3D Reconstructor",
        version="0.3.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _event_cb(session_id: str):
        async def _cb(event_type: str, payload: dict[str, Any]) -> None:
            await ws_manager.broadcast(session_id, event_type, payload)

        return _cb

    running_reconstruct_tasks: dict[str, asyncio.Task[SessionSnapshot]] = {}

    async def _run_reconstruct_guarded(
        session_id: str,
        voxel_resolution: Optional[int] = None,
    ) -> SessionSnapshot:
        cb = _event_cb(session_id)
        try:
            logger.info("Starting Core 3D reconstruction task for session=%s", session_id)
            return await sm.start_reconstruction(
                session_id,
                voxel_resolution=voxel_resolution,
                event_cb=cb,
            )
        except Exception as exc:
            logger.exception("Background reconstruction task failed for session=%s", session_id)
            err_msg = f"Background reconstruction failed: {exc}"
            fail_prog = ProgressInfo(stage="FAILED", progress=0, message=err_msg)
            snap = db.update_session_fields(
                session_id,
                state=SessionState.FAILED,
                error=err_msg,
                progress=fail_prog,
            )
            await ws_manager.broadcast(session_id, "progress", fail_prog.model_dump())
            await ws_manager.broadcast(session_id, "session_update", snap.model_dump())
            return snap
        finally:
            running_reconstruct_tasks.pop(session_id, None)

    def _schedule_reconstruction_if_needed(
        session_id: str,
        snap: SessionSnapshot,
        voxel_resolution: Optional[int] = None,
    ) -> Optional[asyncio.Task[SessionSnapshot]]:
        if snap.state != SessionState.CORE_3D_ENGINE:
            return None
        existing = running_reconstruct_tasks.get(session_id)
        if existing is not None and not existing.done():
            return existing
        task = asyncio.create_task(_run_reconstruct_guarded(session_id, voxel_resolution=voxel_resolution))
        running_reconstruct_tasks[session_id] = task
        return task

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "worker_available": cfg.core3d_worker_bin.is_file(),
            "ai_provider": cfg.ai_provider,
            "omp_num_threads": cfg.omp_num_threads,
            "cpu_grid_size": cfg.cpu_grid_size,
        }

    @app.post("/api/sessions", response_model=SessionSnapshot, status_code=201)
    async def create_session(req: CreateSessionRequest) -> SessionSnapshot:
        try:
            return await sm.create_session(prompt=req.prompt, intake_mode=req.intake_mode)
        except Exception as exc:
            _raise_http(exc)
            raise

    @app.get("/api/sessions", response_model=list[SessionSnapshot])
    async def list_sessions() -> list[SessionSnapshot]:
        return db.list_sessions()

    @app.get("/api/sessions/{session_id}", response_model=SessionSnapshot)
    async def get_session(session_id: str) -> SessionSnapshot:
        snap = db.get_session(session_id)
        if snap is None:
            raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
        return snap

    @app.post("/api/sessions/{session_id}/mode", response_model=SessionSnapshot)
    async def set_mode(session_id: str, req: SetModeRequest) -> SessionSnapshot:
        try:
            return await sm.set_intake_mode(
                session_id,
                req.intake_mode,
                prompt=req.prompt,
                event_cb=_event_cb(session_id),
            )
        except Exception as exc:
            _raise_http(exc)
            raise

    @app.post("/api/sessions/{session_id}/views/batch", response_model=SessionSnapshot)
    async def upload_batch(
        session_id: str,
        files: list[UploadFile] = File(...),
    ) -> SessionSnapshot:
        try:
            payload: list[tuple[str, bytes]] = []
            for f in files:
                data = await f.read()
                payload.append((f.filename or "image.png", data))
            return await sm.upload_batch(session_id, payload, event_cb=_event_cb(session_id))
        except Exception as exc:
            _raise_http(exc)
            raise

    @app.post("/api/sessions/{session_id}/views/relabel", response_model=SessionSnapshot)
    async def relabel_view(session_id: str, req: RelabelRequest) -> SessionSnapshot:
        try:
            return await sm.relabel_view(
                session_id,
                req.from_view,
                req.to_view,
                event_cb=_event_cb(session_id),
            )
        except Exception as exc:
            _raise_http(exc)
            raise

    @app.post("/api/sessions/{session_id}/views/{view_name}", response_model=SessionSnapshot)
    async def upload_view(
        session_id: str,
        view_name: str,
        file: UploadFile = File(...),
    ) -> SessionSnapshot:
        try:
            data = await file.read()
            return await sm.upload_view(
                session_id,
                view_name,
                file.filename or f"{view_name}.png",
                data,
                event_cb=_event_cb(session_id),
            )
        except Exception as exc:
            _raise_http(exc)
            raise

    @app.post("/api/sessions/{session_id}/views/{view_name}/skip", response_model=SessionSnapshot)
    async def skip_view(session_id: str, view_name: str) -> SessionSnapshot:
        try:
            return await sm.skip_slot(session_id, view_name, event_cb=_event_cb(session_id))
        except Exception as exc:
            _raise_http(exc)
            raise

    @app.post("/api/sessions/{session_id}/coverage-check", response_model=SessionSnapshot)
    async def coverage_check(session_id: str) -> SessionSnapshot:
        try:
            snap = await sm.run_coverage_check(session_id, event_cb=_event_cb(session_id))
            _schedule_reconstruction_if_needed(session_id, snap)
            return snap
        except Exception as exc:
            _raise_http(exc)
            raise

    @app.post("/api/sessions/{session_id}/ai-consent", response_model=SessionSnapshot)
    async def ai_consent(session_id: str, req: AIConsentRequest) -> SessionSnapshot:
        try:
            snap = await sm.respond_ai_consent(
                session_id,
                req.decision,
                event_cb=_event_cb(session_id),
            )
            _schedule_reconstruction_if_needed(session_id, snap)
            return snap
        except Exception as exc:
            _raise_http(exc)
            raise

    @app.post("/api/sessions/{session_id}/review/{view_name}", response_model=SessionSnapshot)
    async def review_view(session_id: str, view_name: str, req: ReviewViewRequest) -> SessionSnapshot:
        try:
            snap = await sm.review_ai_view(
                session_id,
                view_name,
                req.action,
                event_cb=_event_cb(session_id),
            )
            _schedule_reconstruction_if_needed(session_id, snap)
            return snap
        except Exception as exc:
            _raise_http(exc)
            raise

    @app.post("/api/sessions/{session_id}/reconstruct", response_model=SessionSnapshot)
    async def reconstruct(
        session_id: str,
        req: Optional[ReconstructRequest] = None,
    ) -> SessionSnapshot:
        try:
            existing = running_reconstruct_tasks.get(session_id)
            if existing is not None and not existing.done():
                return await existing
            voxel_res = req.voxel_resolution if req is not None else None
            task = asyncio.create_task(_run_reconstruct_guarded(session_id, voxel_resolution=voxel_res))
            running_reconstruct_tasks[session_id] = task
            return await task
        except Exception as exc:
            _raise_http(exc)
            raise

    @app.post("/api/sessions/{session_id}/cancel")
    async def cancel_job(session_id: str) -> dict[str, Any]:
        try:
            cancelled = await sm.cancel_reconstruction(session_id)
            return {"session_id": session_id, "cancelled": cancelled}
        except Exception as exc:
            _raise_http(exc)
            raise

    @app.get("/api/sessions/{session_id}/files/{file_path:path}")
    async def serve_session_file(session_id: str, file_path: str) -> FileResponse:
        try:
            safe_path = storage.resolve_safe_path(session_id, file_path)
            if not safe_path.is_file():
                raise FileNotFoundError(f"File not found: {file_path}")
        except Exception as exc:
            _raise_http(exc)
            raise

        media_type, _ = mimetypes.guess_type(str(safe_path))
        if safe_path.suffix.lower() == ".glb":
            media_type = "model/gltf-binary"
        elif safe_path.suffix.lower() == ".obj":
            media_type = "text/plain"
        return FileResponse(path=safe_path, media_type=media_type or "application/octet-stream")

    @app.websocket("/ws/sessions/{session_id}")
    async def session_ws(ws: WebSocket, session_id: str) -> None:
        snap = db.get_session(session_id)
        if snap is None:
            await ws.close(code=4404, reason="Session not found")
            return

        await ws_manager.connect(session_id, ws)
        try:
            # Immediately push full Unified Session Schema snapshot upon connect
            await ws.send_json({"type": "session_update", "data": snap.model_dump()})

            while True:
                msg = await ws.receive_json()
                action = str(msg.get("action", ""))
                payload = msg.get("payload") or {}
                cb = _event_cb(session_id)

                try:
                    if action == "ping":
                        await ws.send_json({"type": "pong", "data": {}})
                    elif action in {"consent_ai", "skip_ai_reconstruct"}:
                        snap_next = await sm.respond_ai_consent(session_id, action, event_cb=cb)
                        _schedule_reconstruction_if_needed(session_id, snap_next)
                    elif action == "set_mode":
                        mode = IntakeMode(payload["intake_mode"])
                        await sm.set_intake_mode(
                            session_id,
                            mode,
                            prompt=payload.get("prompt"),
                            event_cb=cb,
                        )
                    elif action == "skip_slot":
                        await sm.skip_slot(session_id, str(payload["view_name"]), event_cb=cb)
                    elif action == "approve_view":
                        snap_next = await sm.review_ai_view(session_id, str(payload["view_name"]), "approve", event_cb=cb)
                        _schedule_reconstruction_if_needed(session_id, snap_next)
                    elif action == "regenerate_view":
                        await sm.review_ai_view(session_id, str(payload["view_name"]), "regenerate", event_cb=cb)
                    elif action == "coverage_check":
                        snap_next = await sm.run_coverage_check(session_id, event_cb=cb)
                        _schedule_reconstruction_if_needed(session_id, snap_next)
                    elif action == "start_reconstruct":
                        existing = running_reconstruct_tasks.get(session_id)
                        if existing is None or existing.done():
                            task = asyncio.create_task(
                                _run_reconstruct_guarded(
                                    session_id,
                                    voxel_resolution=payload.get("voxel_resolution"),
                                )
                            )
                            running_reconstruct_tasks[session_id] = task
                    elif action == "cancel_reconstruct":
                        await sm.cancel_reconstruction(session_id)
                    elif action == "chat":
                        text = str(payload.get("content", "")).strip()
                        if text:
                            user_msg = ChatMessage(role="user", content=text)
                            db.append_chat_message(session_id, user_msg)
                            await ws_manager.broadcast(session_id, "chat_message", user_msg.model_dump())
                    else:
                        await ws.send_json(
                            {"type": "error", "data": {"message": f"Unknown action: {action}"}}
                        )
                except Exception as exc:
                    await ws.send_json({"type": "error", "data": {"message": str(exc)}})
        except WebSocketDisconnect:
            ws_manager.disconnect(session_id, ws)

    # Mount React frontend static build ONLY if frontend/dist exists (ready for Phase 4/5)
    if cfg.frontend_dist_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(cfg.frontend_dist_dir), html=True), name="frontend")

    return app


app = create_app()
