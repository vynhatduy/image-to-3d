import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { selectIsReadOnly, useSessionStore } from "../useSessionStore";
import { CORE_CANONICAL_VIEWS, type SessionSnapshot } from "../../types/session";

class FakeWebSocket {
  static instances: FakeWebSocket[] = [];
  static OPEN = 1;
  static CLOSED = 3;

  url: string;
  readyState = FakeWebSocket.OPEN;
  sent: string[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((ev: { data: string }) => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;

  constructor(url: string) {
    this.url = url;
    FakeWebSocket.instances.push(this);
    queueMicrotask(() => this.onopen?.());
  }

  send(data: string) {
    this.sent.push(data);
  }

  close() {
    this.readyState = FakeWebSocket.CLOSED;
    this.onclose?.();
  }

  emitMessage(payload: unknown) {
    this.onmessage?.({ data: JSON.stringify(payload) });
  }
}

function makeSnapshot(overrides: Partial<SessionSnapshot> = {}): SessionSnapshot {
  return {
    session_id: "sess-fe-1",
    state: "INTAKE_ROUTER",
    intake_mode: "MULTI_GUIDED",
    prompt: "ceramic mug",
    engine_locked: false,
    active_slot: "front",
    views: {},
    missing_core_views: [...CORE_CANONICAL_VIEWS],
    duplicate_warnings: [],
    progress: { stage: "IDLE", progress: 0, message: "" },
    output_glb_url: null,
    output_obj_url: null,
    error: null,
    chat_history: [],
    created_at: "2026-12-11T00:00:00Z",
    updated_at: "2026-12-11T00:00:00Z",
    ...overrides,
  };
}

describe("useSessionStore (Unified Session Schema + 2-way WebSocket)", () => {
  beforeEach(() => {
    FakeWebSocket.instances = [];
    vi.stubGlobal("WebSocket", FakeWebSocket as unknown as typeof WebSocket);
    useSessionStore.getState().reset();
  });

  afterEach(() => {
    useSessionStore.getState().disconnectSocket();
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("applies session_update, chat_message, and progress events from WebSocket", async () => {
    useSessionStore.getState().connectSocket("sess-fe-1");
    expect(FakeWebSocket.instances).toHaveLength(1);
    const ws = FakeWebSocket.instances[0];
    expect(ws.url).toContain("/ws/sessions/sess-fe-1");

    const snap = makeSnapshot({ state: "WAIT_AI_CONSENT", missing_core_views: ["top"] });
    ws.emitMessage({ type: "session_update", data: snap });
    expect(useSessionStore.getState().session?.state).toBe("WAIT_AI_CONSENT");
    expect(useSessionStore.getState().session?.missing_core_views).toEqual(["top"]);

    ws.emitMessage({
      type: "chat_message",
      data: {
        id: "m1",
        role: "assistant",
        content: "Thiếu góc top",
        actions: [{ id: "consent_ai", label: "Đồng ý gọi AI tạo bù", variant: "primary", payload: {} }],
        created_at: "2026-12-11T00:00:01Z",
      },
    });
    expect(useSessionStore.getState().session?.chat_history).toHaveLength(1);

    ws.emitMessage({
      type: "progress",
      data: { stage: "VOLUMETRIC_FUSION", progress: 75, message: "Fusing TSDF" },
    });
    expect(useSessionStore.getState().session?.progress.stage).toBe("VOLUMETRIC_FUSION");
    expect(useSessionStore.getState().session?.progress.progress).toBe(75);
  });

  it("sends 2-way WebSocket action payloads", () => {
    useSessionStore.getState().connectSocket("sess-fe-1");
    const ws = FakeWebSocket.instances[0];
    useSessionStore.getState().sendWsAction("consent_ai", { extra: true });
    expect(ws.sent).toHaveLength(1);
    expect(JSON.parse(ws.sent[0])).toEqual({ action: "consent_ai", payload: { extra: true } });
  });

  it("automatically reconnects WebSocket after unexpected disconnect", () => {
    vi.useFakeTimers();
    useSessionStore.getState().connectSocket("sess-fe-1");
    expect(FakeWebSocket.instances).toHaveLength(1);

    // Simulate unexpected drop
    FakeWebSocket.instances[0].onclose?.();
    expect(useSessionStore.getState().wsStatus).toBe("reconnecting");

    vi.advanceTimersByTime(1600);
    expect(FakeWebSocket.instances).toHaveLength(2);
  });

  it("enforces read-only guardrails when AI_VIEW_GEN, CORE_3D_ENGINE, or engine_locked", () => {
    expect(selectIsReadOnly(makeSnapshot({ state: "INTAKE_ROUTER", engine_locked: false }))).toBe(false);
    expect(selectIsReadOnly(makeSnapshot({ state: "USER_REVIEW_GATE", engine_locked: false }))).toBe(false);
    expect(selectIsReadOnly(makeSnapshot({ state: "AI_VIEW_GEN", engine_locked: false }))).toBe(true);
    expect(selectIsReadOnly(makeSnapshot({ state: "CORE_3D_ENGINE", engine_locked: true }))).toBe(true);
    expect(selectIsReadOnly(makeSnapshot({ state: "COMPLETED", engine_locked: true }))).toBe(true);
  });
});
