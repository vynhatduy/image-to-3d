"""SQLite persistence layer for sessions, view slots, and chat history."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Optional
import uuid

from backend.schemas import (
    ALL_CANONICAL_VIEWS,
    CORE_CANONICAL_VIEWS,
    ChatMessage,
    DuplicateWarning,
    IntakeMode,
    ProgressInfo,
    SessionSnapshot,
    SessionState,
    ViewSlot,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionDatabase:
    """Thread-safe SQLite repository storing Unified Session Schema state."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    state TEXT NOT NULL,
                    intake_mode TEXT NOT NULL,
                    prompt TEXT NOT NULL DEFAULT '',
                    engine_locked INTEGER NOT NULL DEFAULT 0,
                    active_slot TEXT,
                    missing_core_views_json TEXT NOT NULL,
                    duplicate_warnings_json TEXT NOT NULL DEFAULT '[]',
                    progress_json TEXT NOT NULL,
                    output_glb_url TEXT,
                    output_obj_url TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS view_slots (
                    session_id TEXT NOT NULL,
                    view_name TEXT NOT NULL,
                    slot_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, view_name),
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    message_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def create_session(
        self,
        session_id: Optional[str] = None,
        prompt: str = "",
        intake_mode: IntakeMode = IntakeMode.UNDECIDED,
    ) -> SessionSnapshot:
        sid = session_id or uuid.uuid4().hex[:12]
        now = _utc_now_iso()
        initial_views = {v: ViewSlot(view_name=v) for v in ALL_CANONICAL_VIEWS}
        snap = SessionSnapshot(
            session_id=sid,
            state=SessionState.INTAKE_ROUTER,
            intake_mode=intake_mode,
            prompt=prompt,
            engine_locked=False,
            active_slot=None,
            views=initial_views,
            missing_core_views=list(CORE_CANONICAL_VIEWS),
            duplicate_warnings=[],
            progress=ProgressInfo(),
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sessions (
                    session_id, state, intake_mode, prompt, engine_locked,
                    active_slot, missing_core_views_json, duplicate_warnings_json,
                    progress_json, output_glb_url, output_obj_url, error,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snap.session_id,
                    snap.state.value,
                    snap.intake_mode.value,
                    snap.prompt,
                    int(snap.engine_locked),
                    snap.active_slot,
                    json.dumps(snap.missing_core_views),
                    json.dumps([]),
                    snap.progress.model_dump_json(),
                    snap.output_glb_url,
                    snap.output_obj_url,
                    snap.error,
                    snap.created_at,
                    snap.updated_at,
                ),
            )
            for vname, slot in initial_views.items():
                self._conn.execute(
                    """
                    INSERT INTO view_slots (session_id, view_name, slot_json, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (sid, vname, slot.model_dump_json(), now),
                )
            self._conn.commit()
        return snap

    def get_session(self, session_id: str) -> Optional[SessionSnapshot]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return None

            slot_rows = self._conn.execute(
                "SELECT view_name, slot_json FROM view_slots WHERE session_id = ?",
                (session_id,),
            ).fetchall()
            views = {
                r["view_name"]: ViewSlot.model_validate_json(r["slot_json"])
                for r in slot_rows
            }

            msg_rows = self._conn.execute(
                "SELECT message_json FROM chat_messages WHERE session_id = ? ORDER BY seq ASC",
                (session_id,),
            ).fetchall()
            chat_history = [ChatMessage.model_validate_json(r["message_json"]) for r in msg_rows]

            dup_raw = json.loads(row["duplicate_warnings_json"])
            dups = [DuplicateWarning.model_validate(d) for d in dup_raw]

            return SessionSnapshot(
                session_id=row["session_id"],
                state=SessionState(row["state"]),
                intake_mode=IntakeMode(row["intake_mode"]),
                prompt=row["prompt"],
                engine_locked=bool(row["engine_locked"]),
                active_slot=row["active_slot"],
                views=views,
                missing_core_views=json.loads(row["missing_core_views_json"]),
                duplicate_warnings=dups,
                progress=ProgressInfo.model_validate_json(row["progress_json"]),
                output_glb_url=row["output_glb_url"],
                output_obj_url=row["output_obj_url"],
                error=row["error"],
                chat_history=chat_history,
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )

    def list_sessions(self) -> list[SessionSnapshot]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT session_id FROM sessions ORDER BY created_at DESC"
            ).fetchall()
            out: list[SessionSnapshot] = []
            for r in rows:
                snap = self.get_session(r["session_id"])
                if snap is not None:
                    out.append(snap)
            return out

    def update_session_fields(self, session_id: str, **fields: Any) -> SessionSnapshot:
        allowed_map: dict[str, tuple[str, Any]] = {
            "state": ("state", lambda v: v.value if isinstance(v, SessionState) else str(v)),
            "intake_mode": ("intake_mode", lambda v: v.value if isinstance(v, IntakeMode) else str(v)),
            "prompt": ("prompt", str),
            "engine_locked": ("engine_locked", lambda v: int(bool(v))),
            "active_slot": ("active_slot", lambda v: v),
            "missing_core_views": ("missing_core_views_json", json.dumps),
            "duplicate_warnings": (
                "duplicate_warnings_json",
                lambda v: json.dumps(
                    [d.model_dump() if isinstance(d, DuplicateWarning) else d for d in v]
                ),
            ),
            "progress": (
                "progress_json",
                lambda v: v.model_dump_json() if isinstance(v, ProgressInfo) else ProgressInfo.model_validate(v).model_dump_json(),
            ),
            "output_glb_url": ("output_glb_url", lambda v: v),
            "output_obj_url": ("output_obj_url", lambda v: v),
            "error": ("error", lambda v: v),
        }

        sets: list[str] = []
        values: list[Any] = []
        for key, val in fields.items():
            if key not in allowed_map:
                raise ValueError(f"Unknown session field: {key!r}")
            col, serializer = allowed_map[key]
            sets.append(f"{col} = ?")
            values.append(serializer(val))

        now = _utc_now_iso()
        sets.append("updated_at = ?")
        values.append(now)
        values.append(session_id)

        with self._lock:
            cur = self._conn.execute(
                f"UPDATE sessions SET {', '.join(sets)} WHERE session_id = ?",
                values,
            )
            if cur.rowcount == 0:
                raise KeyError(f"Session not found: {session_id}")
            self._conn.commit()
            snap = self.get_session(session_id)
            assert snap is not None
            return snap

    def upsert_view_slot(self, session_id: str, slot: ViewSlot) -> ViewSlot:
        now = _utc_now_iso()
        slot_copy = slot.model_copy(update={"updated_at": now})
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO view_slots (session_id, view_name, slot_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id, view_name) DO UPDATE SET
                    slot_json = excluded.slot_json,
                    updated_at = excluded.updated_at
                """,
                (session_id, slot_copy.view_name, slot_copy.model_dump_json(), now),
            )
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            self._conn.commit()
        return slot_copy

    def append_chat_message(self, session_id: str, message: ChatMessage) -> ChatMessage:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO chat_messages (session_id, message_id, message_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, message.id, message.model_dump_json(), message.created_at),
            )
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (_utc_now_iso(), session_id),
            )
            self._conn.commit()
        return message
