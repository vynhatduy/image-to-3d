"""Unified Session Schema shared across SQLite, State Machine, REST, and WebSocket."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
import uuid

from pydantic import BaseModel, Field

CORE_CANONICAL_VIEWS: tuple[str, ...] = ("front", "right", "back", "left", "top")
OPTIONAL_CANONICAL_VIEWS: tuple[str, ...] = ("front_right", "front_left", "bottom")
ALL_CANONICAL_VIEWS: tuple[str, ...] = CORE_CANONICAL_VIEWS + OPTIONAL_CANONICAL_VIEWS


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionState(str, Enum):
    INTAKE_ROUTER = "INTAKE_ROUTER"
    COVERAGE_CHECK = "COVERAGE_CHECK"
    WAIT_AI_CONSENT = "WAIT_AI_CONSENT"
    AI_VIEW_GEN = "AI_VIEW_GEN"
    USER_REVIEW_GATE = "USER_REVIEW_GATE"
    CORE_3D_ENGINE = "CORE_3D_ENGINE"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class IntakeMode(str, Enum):
    UNDECIDED = "UNDECIDED"
    PROMPT = "PROMPT"
    SINGLE_IMAGE = "SINGLE_IMAGE"
    MULTI_GUIDED = "MULTI_GUIDED"
    MULTI_AUTO = "MULTI_AUTO"


class ViewSlotStatus(str, Enum):
    EMPTY = "EMPTY"
    PENDING_REVIEW = "PENDING_REVIEW"
    APPROVED = "APPROVED"
    DUPLICATE_REJECTED = "DUPLICATE_REJECTED"
    SKIPPED = "SKIPPED"


class ViewSource(str, Enum):
    NONE = "NONE"
    USER = "USER"
    AI = "AI"


class ActionButton(BaseModel):
    id: str
    label: str
    variant: str = "primary"
    payload: dict[str, Any] = Field(default_factory=dict)


class ChatMessage(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    role: str = "assistant"  # "user" | "assistant" | "system"
    content: str
    actions: list[ActionButton] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)


class DuplicateWarning(BaseModel):
    view_a: str
    view_b: str
    tier: str  # "PHASH" | "ORB"
    hamming_distance: int = 0
    orb_match_ratio: float = 0.0


class ViewSlot(BaseModel):
    view_name: str
    status: ViewSlotStatus = ViewSlotStatus.EMPTY
    source: ViewSource = ViewSource.NONE
    file_path: Optional[str] = None
    url: Optional[str] = None
    duplicate_warning: Optional[DuplicateWarning] = None
    updated_at: str = Field(default_factory=_utc_now_iso)


class ProgressInfo(BaseModel):
    stage: str = "IDLE"
    progress: int = 0
    message: str = ""


class SessionSnapshot(BaseModel):
    session_id: str
    state: SessionState = SessionState.INTAKE_ROUTER
    intake_mode: IntakeMode = IntakeMode.UNDECIDED
    prompt: str = ""
    engine_locked: bool = False
    active_slot: Optional[str] = None
    views: dict[str, ViewSlot] = Field(default_factory=dict)
    missing_core_views: list[str] = Field(default_factory=lambda: list(CORE_CANONICAL_VIEWS))
    duplicate_warnings: list[DuplicateWarning] = Field(default_factory=list)
    progress: ProgressInfo = Field(default_factory=ProgressInfo)
    output_glb_url: Optional[str] = None
    output_obj_url: Optional[str] = None
    error: Optional[str] = None
    chat_history: list[ChatMessage] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)
