"""6-Step Backend Orchestrator State Machine for Local-First 2D-to-3D Reconstructor."""

from __future__ import annotations

from io import BytesIO
import logging
from pathlib import Path
import sys
from typing import Any, Awaitable, Callable, Optional
import uuid

from PIL import Image, ImageOps

from backend.ai_gateway import AIGateway, EngineLockedError

logger = logging.getLogger("core3d.state_machine")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


def _normalize_image_to_png(filename: str, data: bytes) -> tuple[str, bytes]:
    """Decode any Pillow-supported image (including .webp, RGBA, EXIF-rotated) to clean RGB PNG."""
    try:
        with Image.open(BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                bg.alpha_composite(rgba)
                rgb = bg.convert("RGB")
            else:
                rgb = img.convert("RGB")
            out = BytesIO()
            rgb.save(out, format="PNG")
            return ".png", out.getvalue()
    except Exception:
        # Keep raw bytes for non-image payloads in edge-case unit tests
        ext = Path(filename).suffix.lower() or ".png"
        if ext not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            ext = ".png"
        return ext, data
from backend.config import Settings
from backend.database import SessionDatabase
from backend.job_runner import JobRunner
from backend.schemas import (
    ALL_CANONICAL_VIEWS,
    CORE_CANONICAL_VIEWS,
    ActionButton,
    ChatMessage,
    DuplicateWarning,
    IntakeMode,
    ProgressInfo,
    SessionSnapshot,
    SessionState,
    ViewSlot,
    ViewSlotStatus,
    ViewSource,
)
from backend.storage import StorageAdapter

EventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]


class SessionLockedError(EngineLockedError):
    """Raised when attempting to mutate inputs or invoke AI while engine_locked=True."""


class StateMachine:
    """Orchestrates INTAKE_ROUTER -> COVERAGE_CHECK -> WAIT_AI_CONSENT ->
    AI_VIEW_GEN -> USER_REVIEW_GATE -> CORE_3D_ENGINE -> COMPLETED.
    """

    def __init__(
        self,
        db: SessionDatabase,
        storage: StorageAdapter,
        runner: JobRunner,
        ai_gateway: AIGateway,
        settings: Settings,
    ) -> None:
        self._db = db
        self._storage = storage
        self._runner = runner
        self._ai_gateway = ai_gateway
        self._settings = settings
        self._regen_counters: dict[tuple[str, str], int] = {}

    def _require_session(self, session_id: str) -> SessionSnapshot:
        snap = self._db.get_session(session_id)
        if snap is None:
            raise KeyError(f"Session not found: {session_id}")
        return snap

    def _assert_unlocked(self, snap: SessionSnapshot) -> None:
        if snap.engine_locked or snap.state in {SessionState.CORE_3D_ENGINE, SessionState.COMPLETED}:
            raise SessionLockedError(
                f"Session {snap.session_id} is locked (engine_locked={snap.engine_locked}, state={snap.state.value})."
            )

    @staticmethod
    def _file_url(session_id: str, rel_path: str) -> str:
        return f"/api/sessions/{session_id}/files/{rel_path}"

    @staticmethod
    def _next_guided_slot(snap: SessionSnapshot) -> Optional[str]:
        for v in CORE_CANONICAL_VIEWS:
            slot = snap.views.get(v)
            if slot is None or slot.status in {ViewSlotStatus.EMPTY, ViewSlotStatus.DUPLICATE_REJECTED}:
                return v
        return None

    @staticmethod
    def _compute_missing_core_views(snap: SessionSnapshot) -> list[str]:
        missing: list[str] = []
        for v in CORE_CANONICAL_VIEWS:
            slot = snap.views.get(v)
            if slot is None or slot.status not in {ViewSlotStatus.APPROVED, ViewSlotStatus.PENDING_REVIEW}:
                missing.append(v)
        return missing

    @staticmethod
    def _guess_view_from_filename(filename: str, available: list[str]) -> Optional[str]:
        lower = Path(filename).stem.lower()
        # Match longer view names first (e.g. front_right before front)
        for v in sorted(available, key=len, reverse=True):
            if v in lower:
                return v
        return None

    async def _emit(self, event_cb: Optional[EventCallback], event_type: str, payload: dict[str, Any]) -> None:
        if event_cb is not None:
            await event_cb(event_type, payload)

    async def _add_chat(
        self,
        session_id: str,
        content: str,
        role: str = "assistant",
        actions: Optional[list[ActionButton]] = None,
        event_cb: Optional[EventCallback] = None,
    ) -> ChatMessage:
        msg = ChatMessage(role=role, content=content, actions=actions or [])
        self._db.append_chat_message(session_id, msg)
        await self._emit(event_cb, "chat_message", msg.model_dump())
        return msg

    # ------------------------------------------------------------------
    # Step 1: INTAKE_ROUTER
    # ------------------------------------------------------------------
    async def create_session(
        self,
        prompt: str = "",
        intake_mode: IntakeMode = IntakeMode.UNDECIDED,
        session_id: Optional[str] = None,
        event_cb: Optional[EventCallback] = None,
    ) -> SessionSnapshot:
        snap = self._db.create_session(session_id=session_id, prompt=prompt, intake_mode=intake_mode)
        self._storage.ensure_session_dirs(snap.session_id)

        if intake_mode == IntakeMode.PROMPT:
            snap = self._db.update_session_fields(
                snap.session_id,
                state=SessionState.WAIT_AI_CONSENT,
                missing_core_views=list(CORE_CANONICAL_VIEWS),
            )
            await self._add_chat(
                snap.session_id,
                content=(
                    f"Đã nhận mô tả: \"{prompt or '(trống)'}\". "
                    f"Cần sinh 5 góc nhìn chuẩn ({', '.join(CORE_CANONICAL_VIEWS)}). "
                    "Bạn có đồng ý gọi AI tạo bộ ảnh đa góc không?"
                ),
                actions=[
                    ActionButton(id="consent_ai", label="Đồng ý gọi AI tạo bù", variant="primary"),
                ],
                event_cb=event_cb,
            )
        elif intake_mode == IntakeMode.MULTI_GUIDED:
            snap = self._db.update_session_fields(snap.session_id, active_slot="front")
            await self._add_chat(
                snap.session_id,
                content="Chế độ Chính xác (Guided): hãy tải ảnh cho góc 'front' (0°), hoặc bấm Bỏ qua góc này.",
                actions=[ActionButton(id="skip_slot", label="Bỏ qua góc này", variant="secondary", payload={"view_name": "front"})],
                event_cb=event_cb,
            )
        elif intake_mode == IntakeMode.MULTI_AUTO:
            await self._add_chat(
                snap.session_id,
                content="Chế độ Tự động (Auto-Batch): hãy thả toàn bộ ảnh vào khung bên trái, hệ thống sẽ tự lọc trùng và phân loại góc.",
                event_cb=event_cb,
            )
        elif intake_mode == IntakeMode.SINGLE_IMAGE:
            snap = self._db.update_session_fields(snap.session_id, active_slot="front")
            await self._add_chat(
                snap.session_id,
                content="Chế độ 1 ảnh đơn: hãy tải ảnh góc chính diện ('front'), sau đó hệ thống sẽ kiểm tra và xin phép tạo bù 4 góc còn lại.",
                event_cb=event_cb,
            )
        else:
            await self._add_chat(
                snap.session_id,
                content="Chào mừng! Hãy chọn chế độ nhập liệu: Prompt, 1 ảnh đơn, Nhiều ảnh Chính xác (Guided) hoặc Tự động (Auto-Batch).",
                actions=[
                    ActionButton(id="set_mode", label="Chính xác (Guided)", payload={"intake_mode": IntakeMode.MULTI_GUIDED.value}),
                    ActionButton(id="set_mode", label="Tự động (Auto-Batch)", payload={"intake_mode": IntakeMode.MULTI_AUTO.value}),
                    ActionButton(id="set_mode", label="1 ảnh đơn", payload={"intake_mode": IntakeMode.SINGLE_IMAGE.value}),
                    ActionButton(id="set_mode", label="Từ Prompt", payload={"intake_mode": IntakeMode.PROMPT.value}),
                ],
                event_cb=event_cb,
            )

        snap = self._require_session(snap.session_id)
        await self._emit(event_cb, "session_update", snap.model_dump())
        return snap

    async def set_intake_mode(
        self,
        session_id: str,
        intake_mode: IntakeMode,
        prompt: Optional[str] = None,
        event_cb: Optional[EventCallback] = None,
    ) -> SessionSnapshot:
        snap = self._require_session(session_id)
        self._assert_unlocked(snap)
        updates: dict[str, Any] = {"intake_mode": intake_mode}
        if prompt is not None:
            updates["prompt"] = prompt
        if intake_mode in {IntakeMode.MULTI_GUIDED, IntakeMode.SINGLE_IMAGE}:
            updates["active_slot"] = self._next_guided_slot(snap) or "front"
        if intake_mode == IntakeMode.PROMPT:
            updates["state"] = SessionState.WAIT_AI_CONSENT
            updates["missing_core_views"] = list(CORE_CANONICAL_VIEWS)
        snap = self._db.update_session_fields(session_id, **updates)
        await self._add_chat(
            session_id,
            content=f"Đã chuyển sang chế độ {intake_mode.value}.",
            event_cb=event_cb,
        )
        snap = self._require_session(session_id)
        await self._emit(event_cb, "session_update", snap.model_dump())
        return snap

    async def upload_view(
        self,
        session_id: str,
        view_name: str,
        filename: str,
        data: bytes,
        event_cb: Optional[EventCallback] = None,
    ) -> SessionSnapshot:
        snap = self._require_session(session_id)
        self._assert_unlocked(snap)
        if view_name not in ALL_CANONICAL_VIEWS:
            raise ValueError(f"Unsupported canonical view: {view_name!r}")

        ext, normalized_data = _normalize_image_to_png(filename, data)
        stored_name = f"{view_name}_{uuid.uuid4().hex[:6]}{ext}"
        rel_path = self._storage.save_bytes(session_id, "inputs", stored_name, normalized_data)
        abs_path = self._storage.resolve_safe_path(session_id, rel_path)

        # Immediately validate against already-accepted views via C++ core3d_worker
        existing_views = [
            {
                "view_name": vname,
                "file_path": str(self._storage.resolve_safe_path(session_id, slot.file_path)),
            }
            for vname, slot in snap.views.items()
            if vname != view_name
            and slot.file_path is not None
            and slot.status in {ViewSlotStatus.APPROVED, ViewSlotStatus.PENDING_REVIEW}
        ]
        candidate_list = existing_views + [{"view_name": view_name, "file_path": str(abs_path)}]

        dup_warning: Optional[DuplicateWarning] = None
        if len(candidate_list) >= 2:
            val_res = await self._runner.run_validate(session_id, {"views": candidate_list})
            if val_res.get("status") == "ok":
                for pair in val_res.get("data", {}).get("duplicate_pairs", []):
                    if pair.get("view_a") == view_name or pair.get("view_b") == view_name:
                        dup_warning = DuplicateWarning.model_validate(pair)
                        break

        if dup_warning is not None:
            # Remove rejected duplicate file and mark slot red
            self._storage.delete_file(session_id, rel_path)
            slot = ViewSlot(
                view_name=view_name,
                status=ViewSlotStatus.DUPLICATE_REJECTED,
                source=ViewSource.NONE,
                file_path=None,
                url=None,
                duplicate_warning=dup_warning,
            )
            self._db.upsert_view_slot(session_id, slot)
            other = dup_warning.view_a if dup_warning.view_b == view_name else dup_warning.view_b
            self._db.update_session_fields(
                session_id,
                duplicate_warnings=[dup_warning],
                active_slot=view_name,
            )
            await self._add_chat(
                session_id,
                content=(
                    f"Cảnh báo trùng ảnh ({dup_warning.tier}) tại góc '{view_name}': "
                    f"trùng với góc '{other}'. Vui lòng chọn ảnh góc nhìn khác."
                ),
                event_cb=event_cb,
            )
        else:
            slot = ViewSlot(
                view_name=view_name,
                status=ViewSlotStatus.APPROVED,
                source=ViewSource.USER,
                file_path=rel_path,
                url=self._file_url(session_id, rel_path),
                duplicate_warning=None,
            )
            self._db.upsert_view_slot(session_id, slot)
            snap = self._require_session(session_id)
            next_slot = self._next_guided_slot(snap)
            missing = self._compute_missing_core_views(snap)
            self._db.update_session_fields(
                session_id,
                active_slot=next_slot,
                missing_core_views=missing,
                duplicate_warnings=[],
            )
            if snap.intake_mode == IntakeMode.MULTI_GUIDED and next_slot is not None:
                await self._add_chat(
                    session_id,
                    content=f"Đã nhận góc '{view_name}'. Tiếp theo, hãy tải góc '{next_slot}' hoặc bấm Bỏ qua.",
                    actions=[
                        ActionButton(
                            id="skip_slot",
                            label="Bỏ qua góc này",
                            variant="secondary",
                            payload={"view_name": next_slot},
                        )
                    ],
                    event_cb=event_cb,
                )

        snap = self._require_session(session_id)
        await self._emit(event_cb, "session_update", snap.model_dump())
        return snap

    async def skip_slot(
        self,
        session_id: str,
        view_name: str,
        event_cb: Optional[EventCallback] = None,
    ) -> SessionSnapshot:
        snap = self._require_session(session_id)
        self._assert_unlocked(snap)
        if view_name not in ALL_CANONICAL_VIEWS:
            raise ValueError(f"Unsupported canonical view: {view_name!r}")

        slot = ViewSlot(
            view_name=view_name,
            status=ViewSlotStatus.SKIPPED,
            source=ViewSource.NONE,
        )
        self._db.upsert_view_slot(session_id, slot)
        snap = self._require_session(session_id)
        next_slot = self._next_guided_slot(snap)
        missing = self._compute_missing_core_views(snap)
        self._db.update_session_fields(
            session_id,
            active_slot=next_slot,
            missing_core_views=missing,
        )
        await self._add_chat(
            session_id,
            content=f"Đã bỏ qua góc '{view_name}'."
            + (f" Góc tiếp theo: '{next_slot}'." if next_slot else " Đã duyệt xong tất cả ô góc cốt lõi."),
            event_cb=event_cb,
        )
        snap = self._require_session(session_id)
        await self._emit(event_cb, "session_update", snap.model_dump())
        return snap

    async def upload_batch(
        self,
        session_id: str,
        files: list[tuple[str, bytes]],
        event_cb: Optional[EventCallback] = None,
    ) -> SessionSnapshot:
        snap = self._require_session(session_id)
        self._assert_unlocked(snap)
        if not files:
            raise ValueError("Batch upload requires at least one image")

        staged: list[tuple[str, str, str, Path]] = []
        for idx, (fname, data) in enumerate(files):
            ext, normalized_data = _normalize_image_to_png(fname, data)
            temp_id = f"batch_{idx}"
            stored_name = f"{temp_id}_{uuid.uuid4().hex[:6]}{ext}"
            rel_path = self._storage.save_bytes(session_id, "inputs", stored_name, normalized_data)
            abs_path = self._storage.resolve_safe_path(session_id, rel_path)
            staged.append((temp_id, fname, rel_path, abs_path))

        # Run core3d_worker --mode validate to filter duplicates automatically
        val_res = await self._runner.run_validate(
            session_id,
            {"views": [{"view_name": tid, "file_path": str(ap)} for tid, _, _, ap in staged]},
        )
        dup_warnings: list[DuplicateWarning] = []
        rejected_ids: set[str] = set()
        if val_res.get("status") == "ok":
            for pair in val_res.get("data", {}).get("duplicate_pairs", []):
                dw = DuplicateWarning.model_validate(pair)
                dup_warnings.append(dw)
                # Keep the earlier file (view_a), drop the later duplicate (view_b)
                rejected_ids.add(dw.view_b)

        available_views = [
            v
            for v in ALL_CANONICAL_VIEWS
            if snap.views.get(v) is None or snap.views[v].status != ViewSlotStatus.APPROVED
        ]
        assigned: list[str] = []

        for tid, fname, rel_path, _ in staged:
            if tid in rejected_ids:
                self._storage.delete_file(session_id, rel_path)
                continue
            if not available_views:
                self._storage.delete_file(session_id, rel_path)
                continue
            target_view = self._guess_view_from_filename(fname, available_views) or available_views[0]
            available_views.remove(target_view)
            slot = ViewSlot(
                view_name=target_view,
                status=ViewSlotStatus.APPROVED,
                source=ViewSource.USER,
                file_path=rel_path,
                url=self._file_url(session_id, rel_path),
            )
            self._db.upsert_view_slot(session_id, slot)
            assigned.append(target_view)

        snap = self._require_session(session_id)
        missing = self._compute_missing_core_views(snap)
        self._db.update_session_fields(
            session_id,
            intake_mode=IntakeMode.MULTI_AUTO,
            missing_core_views=missing,
            duplicate_warnings=dup_warnings,
        )
        await self._add_chat(
            session_id,
            content=(
                f"Auto-Batch hoàn tất: đã nhận {len(assigned)} ảnh ({', '.join(assigned)}), "
                f"loại bỏ {len(rejected_ids)} ảnh trùng. Bạn có thể đổi nhãn góc trước khi kiểm tra độ phủ."
            ),
            event_cb=event_cb,
        )
        snap = self._require_session(session_id)
        await self._emit(event_cb, "session_update", snap.model_dump())
        return snap

    async def relabel_view(
        self,
        session_id: str,
        from_view: str,
        to_view: str,
        event_cb: Optional[EventCallback] = None,
    ) -> SessionSnapshot:
        snap = self._require_session(session_id)
        self._assert_unlocked(snap)
        if from_view not in ALL_CANONICAL_VIEWS or to_view not in ALL_CANONICAL_VIEWS:
            raise ValueError("Invalid canonical view name for relabel")
        if from_view == to_view:
            return snap

        src = snap.views.get(from_view)
        dst = snap.views.get(to_view)
        if src is None or src.file_path is None:
            raise ValueError(f"Source view {from_view!r} has no image to relabel")

        new_dst = src.model_copy(update={"view_name": to_view})
        if dst is not None and dst.file_path is not None:
            new_src = dst.model_copy(update={"view_name": from_view})
        else:
            new_src = ViewSlot(view_name=from_view, status=ViewSlotStatus.EMPTY, source=ViewSource.NONE)

        self._db.upsert_view_slot(session_id, new_dst)
        self._db.upsert_view_slot(session_id, new_src)
        snap = self._require_session(session_id)
        self._db.update_session_fields(
            session_id,
            missing_core_views=self._compute_missing_core_views(snap),
        )
        snap = self._require_session(session_id)
        await self._emit(event_cb, "session_update", snap.model_dump())
        return snap

    # ------------------------------------------------------------------
    # Step 2: COVERAGE_CHECK
    # ------------------------------------------------------------------
    async def run_coverage_check(
        self,
        session_id: str,
        event_cb: Optional[EventCallback] = None,
    ) -> SessionSnapshot:
        snap = self._require_session(session_id)
        self._assert_unlocked(snap)

        self._db.update_session_fields(session_id, state=SessionState.COVERAGE_CHECK)
        views_cfg = [
            {
                "view_name": vname,
                "file_path": str(self._storage.resolve_safe_path(session_id, slot.file_path)),
            }
            for vname, slot in snap.views.items()
            if slot.file_path is not None
            and slot.status in {ViewSlotStatus.APPROVED, ViewSlotStatus.PENDING_REVIEW}
        ]

        val_res = await self._runner.run_validate(session_id, {"views": views_cfg})
        if val_res.get("status") != "ok":
            self._db.update_session_fields(
                session_id,
                state=SessionState.INTAKE_ROUTER,
                error=val_res.get("error", "Validation failed"),
            )
            return self._require_session(session_id)

        data = val_res.get("data", {})
        dups = [DuplicateWarning.model_validate(d) for d in data.get("duplicate_pairs", [])]
        missing = list(data.get("missing_core_views", []))

        if dups:
            self._db.update_session_fields(
                session_id,
                state=SessionState.INTAKE_ROUTER,
                duplicate_warnings=dups,
                missing_core_views=missing,
            )
            await self._add_chat(
                session_id,
                content=f"Phát hiện {len(dups)} cặp ảnh trùng góc/nội dung. Vui lòng thay thế trước khi tiếp tục.",
                event_cb=event_cb,
            )
        elif missing:
            self._db.update_session_fields(
                session_id,
                state=SessionState.WAIT_AI_CONSENT,
                duplicate_warnings=[],
                missing_core_views=missing,
            )
            await self._add_chat(
                session_id,
                content=(
                    f"Thiếu {len(missing)} góc cốt lõi: {', '.join(missing)}. "
                    "Bạn có muốn gọi AI tạo bù các góc thiếu hay dựng 3D ngay không?"
                ),
                actions=[
                    ActionButton(id="consent_ai", label="Đồng ý gọi AI tạo bù", variant="primary"),
                    ActionButton(id="skip_ai_reconstruct", label="Bỏ qua, dựng 3D ngay", variant="secondary"),
                ],
                event_cb=event_cb,
            )
        else:
            self._db.update_session_fields(
                session_id,
                state=SessionState.CORE_3D_ENGINE,
                engine_locked=True,
                duplicate_warnings=[],
                missing_core_views=[],
                progress=ProgressInfo(
                    stage="PREPROCESS",
                    progress=0,
                    message="Đang tự động khởi chạy Core 3D C++20...",
                ),
            )
            await self._add_chat(
                session_id,
                content="Đã đủ 5 góc cốt lõi và không có ảnh trùng! Đang tự động khóa AI tạo sinh và khởi chạy Core 3D Engine...",
                event_cb=event_cb,
            )

        snap = self._require_session(session_id)
        await self._emit(event_cb, "session_update", snap.model_dump())
        return snap

    # ------------------------------------------------------------------
    # Step 3 & 4: WAIT_AI_CONSENT -> AI_VIEW_GEN -> USER_REVIEW_GATE
    # ------------------------------------------------------------------
    async def respond_ai_consent(
        self,
        session_id: str,
        decision: str,
        event_cb: Optional[EventCallback] = None,
    ) -> SessionSnapshot:
        snap = self._require_session(session_id)
        self._assert_unlocked(snap)
        if snap.state != SessionState.WAIT_AI_CONSENT:
            raise ValueError(f"Cannot respond to AI consent in state {snap.state.value}")

        if decision == "skip_ai_reconstruct":
            self._db.update_session_fields(
                session_id,
                state=SessionState.CORE_3D_ENGINE,
                engine_locked=True,
            )
            await self._add_chat(
                session_id,
                content="Đã bỏ qua bước AI tạo bù và khóa Core 3D Engine. Sẵn sàng dựng 3D từ các góc hiện có.",
                event_cb=event_cb,
            )
            snap = self._require_session(session_id)
            await self._emit(event_cb, "session_update", snap.model_dump())
            return snap

        if decision != "consent_ai":
            raise ValueError(f"Unsupported consent decision: {decision!r}")

        missing = list(snap.missing_core_views)
        if not missing:
            missing = self._compute_missing_core_views(snap)

        self._db.update_session_fields(session_id, state=SessionState.AI_VIEW_GEN)

        ref_bytes: list[bytes] = []
        for slot in snap.views.values():
            if slot.file_path is not None and slot.source == ViewSource.USER:
                try:
                    ref_bytes.append(self._storage.read_bytes(session_id, slot.file_path))
                except FileNotFoundError:
                    pass

        for idx, view_name in enumerate(missing):
            seed = self._regen_counters.get((session_id, view_name), 1)
            self._regen_counters[(session_id, view_name)] = seed + 1
            png_bytes = await self._ai_gateway.generate_view(
                prompt=snap.prompt,
                view_name=view_name,
                reference_images=ref_bytes,
                seed=seed,
                engine_locked=snap.engine_locked,
            )
            filename = f"{view_name}_ai_s{seed}_{uuid.uuid4().hex[:6]}.png"
            rel_path = self._storage.save_bytes(session_id, "ai_generated", filename, png_bytes)
            slot = ViewSlot(
                view_name=view_name,
                status=ViewSlotStatus.PENDING_REVIEW,
                source=ViewSource.AI,
                file_path=rel_path,
                url=self._file_url(session_id, rel_path),
            )
            self._db.upsert_view_slot(session_id, slot)
            pct = int(((idx + 1) / max(1, len(missing))) * 100)
            await self._emit(
                event_cb,
                "progress",
                {"stage": "AI_VIEW_GEN", "progress": pct, "message": f"Đã sinh góc {view_name}"},
            )

        self._db.update_session_fields(
            session_id,
            state=SessionState.USER_REVIEW_GATE,
            missing_core_views=[],
        )
        await self._add_chat(
            session_id,
            content=(
                f"AI đã sinh xong {len(missing)} góc ({', '.join(missing)}). "
                "Hãy duyệt [✓ Duyệt] hoặc [↻ Tạo lại] riêng từng góc."
            ),
            actions=[
                ActionButton(
                    id="approve_view",
                    label=f"✓ Duyệt {v}",
                    variant="primary",
                    payload={"view_name": v},
                )
                for v in missing
            ],
            event_cb=event_cb,
        )
        snap = self._require_session(session_id)
        await self._emit(event_cb, "session_update", snap.model_dump())
        return snap

    # ------------------------------------------------------------------
    # Step 5: USER_REVIEW_GATE (Granular Approval)
    # ------------------------------------------------------------------
    async def review_ai_view(
        self,
        session_id: str,
        view_name: str,
        action: str,
        event_cb: Optional[EventCallback] = None,
    ) -> SessionSnapshot:
        snap = self._require_session(session_id)
        self._assert_unlocked(snap)
        if snap.state != SessionState.USER_REVIEW_GATE:
            raise ValueError(f"Cannot review AI view in state {snap.state.value}")

        slot = snap.views.get(view_name)
        if slot is None or slot.source != ViewSource.AI:
            raise ValueError(f"View {view_name!r} is not an AI-generated view")

        if action == "approve":
            approved_slot = slot.model_copy(update={"status": ViewSlotStatus.APPROVED})
            self._db.upsert_view_slot(session_id, approved_slot)
            snap = self._require_session(session_id)
            still_pending = [
                v for v, s in snap.views.items() if s.status == ViewSlotStatus.PENDING_REVIEW
            ]
            if not still_pending:
                await self._add_chat(
                    session_id,
                    content="Tất cả các góc AI đã được duyệt! Bạn có thể bắt đầu dựng lưới 3D.",
                    actions=[ActionButton(id="start_reconstruct", label="Bắt đầu dựng 3D", variant="primary")],
                    event_cb=event_cb,
                )
            else:
                await self._add_chat(
                    session_id,
                    content=f"Đã duyệt góc '{view_name}'. Còn lại cần duyệt: {', '.join(still_pending)}.",
                    event_cb=event_cb,
                )
        elif action == "regenerate":
            seed = self._regen_counters.get((session_id, view_name), 2)
            self._regen_counters[(session_id, view_name)] = seed + 1
            png_bytes = await self._ai_gateway.generate_view(
                prompt=snap.prompt,
                view_name=view_name,
                seed=seed,
                engine_locked=snap.engine_locked,
            )
            filename = f"{view_name}_ai_s{seed}_{uuid.uuid4().hex[:6]}.png"
            rel_path = self._storage.save_bytes(session_id, "ai_generated", filename, png_bytes)
            regen_slot = ViewSlot(
                view_name=view_name,
                status=ViewSlotStatus.PENDING_REVIEW,
                source=ViewSource.AI,
                file_path=rel_path,
                url=self._file_url(session_id, rel_path),
            )
            self._db.upsert_view_slot(session_id, regen_slot)
            await self._add_chat(
                session_id,
                content=f"Đã tạo lại riêng góc '{view_name}' (seed {seed}) mà không ảnh hưởng các góc đã duyệt.",
                event_cb=event_cb,
            )
        else:
            raise ValueError(f"Unsupported review action: {action!r}")

        snap = self._require_session(session_id)
        await self._emit(event_cb, "session_update", snap.model_dump())
        return snap

    # ------------------------------------------------------------------
    # Step 6: CORE_3D_ENGINE (engine_locked = True, pure C++ only)
    # ------------------------------------------------------------------
    async def start_reconstruction(
        self,
        session_id: str,
        voxel_resolution: Optional[int] = None,
        event_cb: Optional[EventCallback] = None,
    ) -> SessionSnapshot:
        snap = self._require_session(session_id)
        if snap.state == SessionState.COMPLETED:
            return snap

        # Ensure no unapproved AI views remain
        pending_ai = [
            v for v, s in snap.views.items() if s.status == ViewSlotStatus.PENDING_REVIEW
        ]
        if pending_ai:
            raise ValueError(f"Approve or regenerate pending AI views first: {pending_ai}")

        ready_views = [
            {
                "view_name": vname,
                "file_path": str(self._storage.resolve_safe_path(session_id, slot.file_path)),
            }
            for vname, slot in snap.views.items()
            if slot.file_path is not None and slot.status == ViewSlotStatus.APPROVED
        ]
        if not ready_views:
            raise ValueError("At least one approved view is required to start 3D reconstruction")

        # HARD LOCK: Generative AI is strictly forbidden from this point onward!
        snap = self._db.update_session_fields(
            session_id,
            state=SessionState.CORE_3D_ENGINE,
            engine_locked=True,
            progress=ProgressInfo(stage="PREPROCESS", progress=0, message="Đang khởi chạy Core 3D C++20"),
            error=None,
        )
        await self._emit(event_cb, "session_update", snap.model_dump())

        dirs = self._storage.ensure_session_dirs(session_id)
        glb_path = dirs["output"] / "model.glb"
        obj_path = dirs["output"] / "model.obj"

        resolved_voxel_res = voxel_resolution or self._settings.default_voxel_resolution
        if voxel_resolution is None and len(ready_views) >= 6 and resolved_voxel_res >= 80:
            resolved_voxel_res = max(resolved_voxel_res, 112)

        cfg = {
            "grid_size": self._settings.cpu_grid_size,
            "voxel_resolution": resolved_voxel_res,
            "top_elevation_deg": 60.0,
            "generate_texture_atlas": True,
            "models_dir": str(self._settings.models_dir),
            "intermediate_dir": str(dirs["intermediate"]),
            "output_glb_path": str(glb_path),
            "output_obj_path": str(obj_path),
            "views": ready_views,
        }

        async def on_progress(stage: str, progress: int, message: str) -> None:
            p = ProgressInfo(stage=stage, progress=progress, message=message)
            self._db.update_session_fields(session_id, progress=p)
            await self._emit(event_cb, "progress", p.model_dump())

        try:
            result = await self._runner.run_reconstruct(session_id, cfg, progress_cb=on_progress)
        except Exception as exc:
            logger.exception("Unhandled error during reconstruction (session=%s)", session_id)
            result = {"type": "result", "status": "error", "error": f"Unhandled reconstruction error: {exc}"}

        status = result.get("status")

        if status == "ok":
            glb_url = self._file_url(session_id, "output/model.glb")
            obj_url = self._file_url(session_id, "output/model.obj")
            snap = self._db.update_session_fields(
                session_id,
                state=SessionState.COMPLETED,
                engine_locked=True,
                output_glb_url=glb_url,
                output_obj_url=obj_url,
                progress=ProgressInfo(stage="COMPLETED", progress=100, message="Hoàn tất dựng lưới 3D"),
            )
            await self._add_chat(
                session_id,
                content="Hoàn tất dựng mô hình 3D (.glb / .obj)! Bạn có thể xoay xem trực tiếp ở khung bên trái.",
                event_cb=event_cb,
            )
        elif status == "cancelled":
            snap = self._db.update_session_fields(
                session_id,
                state=SessionState.CANCELLED,
                progress=ProgressInfo(stage="CANCELLED", progress=0, message="Đã hủy tiến trình dựng 3D"),
            )
            await self._add_chat(
                session_id,
                content="Đã hủy tiến trình dựng 3D an toàn (SIGTERM).",
                event_cb=event_cb,
            )
        else:
            err_msg = str(result.get("error", "Unknown core3d_worker error"))
            snap = self._db.update_session_fields(
                session_id,
                state=SessionState.FAILED,
                error=err_msg,
                progress=ProgressInfo(stage="FAILED", progress=0, message=err_msg),
            )
            await self._add_chat(
                session_id,
                content=f"Lỗi khi dựng 3D: {err_msg}",
                event_cb=event_cb,
            )

        snap = self._require_session(session_id)
        await self._emit(event_cb, "session_update", snap.model_dump())
        return snap

    async def cancel_reconstruction(self, session_id: str) -> bool:
        self._require_session(session_id)
        return await self._runner.cancel_job(session_id)
