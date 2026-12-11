export const CORE_CANONICAL_VIEWS = ["front", "right", "back", "left", "top"] as const;
export const OPTIONAL_CANONICAL_VIEWS = ["front_right", "front_left", "bottom"] as const;
export const ALL_CANONICAL_VIEWS = [
  ...CORE_CANONICAL_VIEWS,
  ...OPTIONAL_CANONICAL_VIEWS,
] as const;

export type CanonicalViewName = (typeof ALL_CANONICAL_VIEWS)[number];

export const VIEW_LABELS: Record<CanonicalViewName, { title: string; angle: string }> = {
  front: { title: "Front", angle: "0°" },
  right: { title: "Right", angle: "90°" },
  back: { title: "Back", angle: "180°" },
  left: { title: "Left", angle: "270°" },
  top: { title: "Top", angle: "Top / 60°" },
  front_right: { title: "Front Right", angle: "45°" },
  front_left: { title: "Front Left", angle: "315°" },
  bottom: { title: "Bottom", angle: "-90°" },
};

export type SessionState =
  | "INTAKE_ROUTER"
  | "COVERAGE_CHECK"
  | "WAIT_AI_CONSENT"
  | "AI_VIEW_GEN"
  | "USER_REVIEW_GATE"
  | "CORE_3D_ENGINE"
  | "COMPLETED"
  | "FAILED"
  | "CANCELLED";

export type IntakeMode =
  | "UNDECIDED"
  | "PROMPT"
  | "SINGLE_IMAGE"
  | "MULTI_GUIDED"
  | "MULTI_AUTO";

export type ViewSlotStatus =
  | "EMPTY"
  | "PENDING_REVIEW"
  | "APPROVED"
  | "DUPLICATE_REJECTED"
  | "SKIPPED";

export type ViewSource = "NONE" | "USER" | "AI";

export interface ActionButton {
  id: string;
  label: string;
  variant?: string;
  payload?: Record<string, unknown>;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  actions: ActionButton[];
  created_at: string;
}

export interface DuplicateWarning {
  view_a: string;
  view_b: string;
  tier: "PHASH" | "ORB" | string;
  hamming_distance: number;
  orb_match_ratio: number;
}

export interface ViewSlot {
  view_name: string;
  status: ViewSlotStatus;
  source: ViewSource;
  file_path?: string | null;
  url?: string | null;
  duplicate_warning?: DuplicateWarning | null;
  updated_at?: string;
}

export interface ProgressInfo {
  stage: string;
  progress: number;
  message: string;
}

export interface SessionSnapshot {
  session_id: string;
  state: SessionState;
  intake_mode: IntakeMode;
  prompt: string;
  engine_locked: boolean;
  active_slot: string | null;
  views: Record<string, ViewSlot>;
  missing_core_views: string[];
  duplicate_warnings: DuplicateWarning[];
  progress: ProgressInfo;
  output_glb_url: string | null;
  output_obj_url: string | null;
  error: string | null;
  chat_history: ChatMessage[];
  created_at: string;
  updated_at: string;
}

export interface WSEvent {
  type: "session_update" | "chat_message" | "progress" | "error" | "pong";
  data: unknown;
}
