"""TDD tests for Task 3.1: Unified Session Schema, StorageAdapter & SQLite persistence."""

from __future__ import annotations

from pathlib import Path
import pytest

from backend.schemas import (
    ALL_CANONICAL_VIEWS,
    CORE_CANONICAL_VIEWS,
    OPTIONAL_CANONICAL_VIEWS,
    ActionButton,
    ChatMessage,
    IntakeMode,
    SessionSnapshot,
    SessionState,
    ViewSlot,
    ViewSlotStatus,
    ViewSource,
)
from backend.storage import LocalDiskStorage, StorageAdapter
from backend.database import SessionDatabase


def test_canonical_view_constants() -> None:
    assert CORE_CANONICAL_VIEWS == ("front", "right", "back", "left", "top")
    assert "front_right" in OPTIONAL_CANONICAL_VIEWS
    assert "front_left" in OPTIONAL_CANONICAL_VIEWS
    assert set(CORE_CANONICAL_VIEWS).issubset(set(ALL_CANONICAL_VIEWS))


def test_unified_session_schema_roundtrip() -> None:
    slot = ViewSlot(
        view_name="front",
        status=ViewSlotStatus.APPROVED,
        source=ViewSource.USER,
        file_path="inputs/front.png",
        url="/api/sessions/sess-1/files/inputs/front.png",
    )
    msg = ChatMessage(
        role="assistant",
        content="Thiếu góc top.",
        actions=[
            ActionButton(id="consent_ai", label="Đồng ý gọi AI tạo bù"),
            ActionButton(id="skip_ai_reconstruct", label="Bỏ qua, dựng 3D ngay"),
        ],
    )
    snap = SessionSnapshot(
        session_id="sess-1",
        state=SessionState.WAIT_AI_CONSENT,
        intake_mode=IntakeMode.MULTI_GUIDED,
        engine_locked=False,
        views={"front": slot},
        missing_core_views=["top"],
        chat_history=[msg],
    )
    raw = snap.model_dump_json()
    restored = SessionSnapshot.model_validate_json(raw)
    assert restored.session_id == "sess-1"
    assert restored.state == SessionState.WAIT_AI_CONSENT
    assert restored.views["front"].status == ViewSlotStatus.APPROVED
    assert len(restored.chat_history[0].actions) == 2


def test_local_disk_storage_structure_and_rw(tmp_path: Path) -> None:
    storage: StorageAdapter = LocalDiskStorage(tmp_path)
    dirs = storage.ensure_session_dirs("sess-abc")
    assert dirs["inputs"].is_dir()
    assert dirs["ai_generated"].is_dir()
    assert dirs["intermediate"].is_dir()
    assert dirs["output"].is_dir()
    assert dirs["inputs"] == tmp_path / "sessions" / "sess-abc" / "inputs"

    rel_path = storage.save_bytes("sess-abc", "inputs", "front.png", b"\x89PNG\r\n\x1a\ntest")
    assert rel_path == "inputs/front.png"
    assert storage.read_bytes("sess-abc", rel_path) == b"\x89PNG\r\n\x1a\ntest"
    assert storage.resolve_safe_path("sess-abc", rel_path).is_file()


@pytest.mark.parametrize(
    "bad_path",
    [
        "../app.db",
        "inputs/../../etc/passwd",
        "/etc/passwd",
        "..\\windows\\system32",
        "unknown_bucket/file.png",
    ],
)
def test_local_disk_storage_blocks_path_traversal(tmp_path: Path, bad_path: str) -> None:
    storage = LocalDiskStorage(tmp_path)
    storage.ensure_session_dirs("sess-sec")
    with pytest.raises(ValueError):
        storage.resolve_safe_path("sess-sec", bad_path)


def test_sqlite_session_persistence_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "app.db"
    db = SessionDatabase(db_path)

    created = db.create_session(session_id="sess-db-1", prompt="A ceramic mug")
    assert created.session_id == "sess-db-1"
    assert created.state == SessionState.INTAKE_ROUTER
    assert created.engine_locked is False

    # Update slot and chat message
    db.upsert_view_slot(
        "sess-db-1",
        ViewSlot(
            view_name="front",
            status=ViewSlotStatus.APPROVED,
            source=ViewSource.USER,
            file_path="inputs/front.png",
            url="/api/sessions/sess-db-1/files/inputs/front.png",
        ),
    )
    db.append_chat_message(
        "sess-db-1",
        ChatMessage(role="user", content="Đã tải góc front"),
    )
    db.update_session_fields(
        "sess-db-1",
        state=SessionState.CORE_3D_ENGINE,
        intake_mode=IntakeMode.MULTI_GUIDED,
        engine_locked=True,
        missing_core_views=[],
    )
    db.close()

    # Reopen from disk to prove SQLite persistence
    db2 = SessionDatabase(db_path)
    loaded = db2.get_session("sess-db-1")
    assert loaded is not None
    assert loaded.state == SessionState.CORE_3D_ENGINE
    assert loaded.intake_mode == IntakeMode.MULTI_GUIDED
    assert loaded.engine_locked is True
    assert "front" in loaded.views
    assert loaded.views["front"].file_path == "inputs/front.png"
    assert len(loaded.chat_history) == 1
    assert loaded.chat_history[0].content == "Đã tải góc front"
    db2.close()
