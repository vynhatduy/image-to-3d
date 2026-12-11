"""TDD tests for Task 3.3: 6-step StateMachine covering all 4 intake modes and engine lock."""

from __future__ import annotations

from pathlib import Path
import pytest

from backend.ai_gateway import EngineLockedError, MockAIGateway
from backend.config import Settings
from backend.database import SessionDatabase
from backend.job_runner import LocalSubprocessRunner
from backend.schemas import (
    CORE_CANONICAL_VIEWS,
    IntakeMode,
    SessionState,
    ViewSlotStatus,
    ViewSource,
)
from backend.state_machine import SessionLockedError, StateMachine
from backend.storage import LocalDiskStorage


def _build_sm(tmp_path: Path) -> tuple[StateMachine, MockAIGateway]:
    storage = LocalDiskStorage(tmp_path)
    db = SessionDatabase(tmp_path / "app.db")
    runner = LocalSubprocessRunner(
        worker_bin=Path("/usr/local/bin/core3d_worker"),
        work_dir=tmp_path / "jobs",
    )
    ai_gw = MockAIGateway()
    settings = Settings(
        workspace_dir=tmp_path,
        models_dir=tmp_path / "models",
        core3d_worker_bin=Path("/usr/local/bin/core3d_worker"),
        default_voxel_resolution=64,
    )
    return StateMachine(db=db, storage=storage, runner=runner, ai_gateway=ai_gw, settings=settings), ai_gw


@pytest.mark.asyncio
async def test_prompt_mode_goes_to_wait_ai_consent_and_generates_all_core_views(tmp_path: Path) -> None:
    sm, _ = _build_sm(tmp_path)
    snap = await sm.create_session(prompt="A retro red camera", intake_mode=IntakeMode.PROMPT)
    assert snap.state == SessionState.WAIT_AI_CONSENT
    assert snap.missing_core_views == list(CORE_CANONICAL_VIEWS)
    assert any(a.id == "consent_ai" for m in snap.chat_history for a in m.actions)

    snap = await sm.respond_ai_consent(snap.session_id, "consent_ai")
    assert snap.state == SessionState.USER_REVIEW_GATE
    for v in CORE_CANONICAL_VIEWS:
        assert snap.views[v].status == ViewSlotStatus.PENDING_REVIEW
        assert snap.views[v].source == ViewSource.AI


@pytest.mark.asyncio
async def test_single_image_mode_checks_coverage_and_asks_consent_for_4_missing(tmp_path: Path) -> None:
    sm, gw = _build_sm(tmp_path)
    snap = await sm.create_session(prompt="wooden chair", intake_mode=IntakeMode.SINGLE_IMAGE)
    front_png = await gw.generate_view("wooden chair", "front", seed=1)

    snap = await sm.upload_view(snap.session_id, "front", "front.png", front_png)
    snap = await sm.run_coverage_check(snap.session_id)
    assert snap.state == SessionState.WAIT_AI_CONSENT
    assert set(snap.missing_core_views) == {"right", "back", "left", "top"}


@pytest.mark.asyncio
async def test_multi_guided_blocks_duplicate_immediately_and_supports_skip_slot(tmp_path: Path) -> None:
    sm, gw = _build_sm(tmp_path)
    snap = await sm.create_session(prompt="toy robot", intake_mode=IntakeMode.MULTI_GUIDED)
    assert snap.active_slot == "front"

    front_png = await gw.generate_view("toy robot", "front", seed=3)
    right_png = await gw.generate_view("toy robot", "right", seed=3)

    snap = await sm.upload_view(snap.session_id, "front", "front.png", front_png)
    assert snap.views["front"].status == ViewSlotStatus.APPROVED
    assert snap.active_slot == "right"

    # Upload exact duplicate of front into right -> rejected immediately!
    snap_dup = await sm.upload_view(snap.session_id, "right", "dup_right.png", front_png)
    assert snap_dup.views["right"].status == ViewSlotStatus.DUPLICATE_REJECTED
    assert snap_dup.views["right"].duplicate_warning is not None

    # Upload valid right, then skip back
    snap = await sm.upload_view(snap.session_id, "right", "right.png", right_png)
    assert snap.views["right"].status == ViewSlotStatus.APPROVED
    snap = await sm.skip_slot(snap.session_id, "back")
    assert snap.views["back"].status == ViewSlotStatus.SKIPPED
    assert snap.active_slot == "left"


@pytest.mark.asyncio
async def test_multi_auto_filters_duplicates_and_allows_relabel(tmp_path: Path) -> None:
    sm, gw = _build_sm(tmp_path)
    snap = await sm.create_session(prompt="sneaker", intake_mode=IntakeMode.MULTI_AUTO)

    front_png = await gw.generate_view("sneaker", "front", seed=5)
    right_png = await gw.generate_view("sneaker", "right", seed=5)
    back_png = await gw.generate_view("sneaker", "back", seed=5)

    # Include a duplicate of front in batch
    files = [
        ("img_front.png", front_png),
        ("img_dup.png", front_png),
        ("img_right.png", right_png),
        ("photo_03.png", back_png),
    ]
    snap = await sm.upload_batch(snap.session_id, files)
    approved = [v for v, s in snap.views.items() if s.status == ViewSlotStatus.APPROVED]
    assert len(approved) == 3
    assert len(snap.duplicate_warnings) >= 1

    # Relabel one slot to 'left'
    snap = await sm.relabel_view(snap.session_id, "back", "left")
    assert snap.views["left"].status == ViewSlotStatus.APPROVED
    assert snap.views["back"].status == ViewSlotStatus.EMPTY


@pytest.mark.asyncio
async def test_granular_approval_regenerate_preserves_other_views_and_engine_lock(tmp_path: Path) -> None:
    sm, gw = _build_sm(tmp_path)
    snap = await sm.create_session(prompt="ceramic mug", intake_mode=IntakeMode.MULTI_GUIDED)

    # Upload 4 views, missing 'top'
    for vname in ("front", "right", "back", "left"):
        data = await gw.generate_view("ceramic mug", vname, seed=7)
        snap = await sm.upload_view(snap.session_id, vname, f"{vname}.png", data)

    snap = await sm.run_coverage_check(snap.session_id)
    assert snap.state == SessionState.WAIT_AI_CONSENT
    assert snap.missing_core_views == ["top"]

    # Consent to AI for missing 'top'
    snap = await sm.respond_ai_consent(snap.session_id, "consent_ai")
    assert snap.state == SessionState.USER_REVIEW_GATE
    assert snap.views["top"].status == ViewSlotStatus.PENDING_REVIEW
    orig_top_path = snap.views["top"].file_path
    orig_front_path = snap.views["front"].file_path

    # Regenerate ONLY 'top' -> front must remain untouched, top must get a new file
    snap = await sm.review_ai_view(snap.session_id, "top", "regenerate")
    assert snap.views["front"].file_path == orig_front_path
    assert snap.views["front"].status == ViewSlotStatus.APPROVED
    assert snap.views["top"].status == ViewSlotStatus.PENDING_REVIEW
    assert snap.views["top"].file_path != orig_top_path

    # Approve 'top'
    snap = await sm.review_ai_view(snap.session_id, "top", "approve")
    assert snap.views["top"].status == ViewSlotStatus.APPROVED

    # Start 3D reconstruction -> engine_locked=True, produces .glb & .obj
    progress_stages: list[str] = []

    async def on_event(event_type: str, payload: dict) -> None:
        if event_type == "progress":
            progress_stages.append(payload["stage"])

    snap = await sm.start_reconstruction(snap.session_id, event_cb=on_event)
    assert snap.engine_locked is True
    assert snap.state == SessionState.COMPLETED
    assert snap.output_glb_url is not None
    assert "COMPLETED" in progress_stages

    # Once engine_locked=True, uploads and AI calls are strictly forbidden
    with pytest.raises((SessionLockedError, EngineLockedError)):
        await sm.upload_view(snap.session_id, "bottom", "b.png", orig_top_path.encode())
    with pytest.raises((SessionLockedError, EngineLockedError)):
        await sm.respond_ai_consent(snap.session_id, "consent_ai")
    with pytest.raises((SessionLockedError, EngineLockedError)):
        await sm.review_ai_view(snap.session_id, "top", "regenerate")
