import { create } from "zustand";
import { apiClient } from "../api/client";
import type {
  ChatMessage,
  IntakeMode,
  ProgressInfo,
  SessionSnapshot,
  WSEvent,
} from "../types/session";

export type WSStatus = "disconnected" | "connecting" | "connected" | "reconnecting";

export function selectIsReadOnly(session: SessionSnapshot | null): boolean {
  if (!session) return false;
  return (
    session.engine_locked ||
    session.state === "AI_VIEW_GEN" ||
    session.state === "CORE_3D_ENGINE" ||
    session.state === "COMPLETED"
  );
}

interface SessionStoreState {
  session: SessionSnapshot | null;
  wsStatus: WSStatus;
  busy: boolean;
  error: string | null;
  zoomedView: string | null;

  reset: () => void;
  setSession: (snap: SessionSnapshot | null) => void;
  setZoomedView: (viewName: string | null) => void;
  clearError: () => void;

  connectSocket: (sessionId: string) => void;
  disconnectSocket: () => void;
  sendWsAction: (action: string, payload?: Record<string, unknown>) => void;

  initSession: (prompt?: string, intakeMode?: IntakeMode) => Promise<SessionSnapshot>;
  setMode: (intakeMode: IntakeMode, prompt?: string) => Promise<void>;
  uploadView: (viewName: string, file: File) => Promise<void>;
  uploadBatch: (files: File[]) => Promise<void>;
  skipSlot: (viewName: string) => Promise<void>;
  relabelView: (fromView: string, toView: string) => Promise<void>;
  runCoverageCheck: () => Promise<void>;
  respondAIConsent: (decision: "consent_ai" | "skip_ai_reconstruct") => Promise<void>;
  reviewAIView: (viewName: string, action: "approve" | "regenerate") => Promise<void>;
  startReconstruction: (voxelResolution?: number) => Promise<void>;
  cancelReconstruction: () => Promise<void>;
  sendChatText: (content: string) => void;
}

let activeSocket: WebSocket | null = null;
let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
let reconnectAttempts = 0;
let manualClose = false;
let currentSocketSessionId: string | null = null;

function buildWsUrl(sessionId: string): string {
  const proto = typeof window !== "undefined" && window.location.protocol === "https:" ? "wss:" : "ws:";
  const host = typeof window !== "undefined" && window.location.host ? window.location.host : "localhost:8000";
  return `${proto}//${host}/ws/sessions/${encodeURIComponent(sessionId)}`;
}

function clearReconnectTimer(): void {
  if (reconnectTimer !== null) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
}

export const useSessionStore = create<SessionStoreState>((set, get) => ({
  session: null,
  wsStatus: "disconnected",
  busy: false,
  error: null,
  zoomedView: null,

  reset: () => {
    get().disconnectSocket();
    set({
      session: null,
      wsStatus: "disconnected",
      busy: false,
      error: null,
      zoomedView: null,
    });
  },

  setSession: (snap) => set({ session: snap }),
  setZoomedView: (viewName) => set({ zoomedView: viewName }),
  clearError: () => set({ error: null }),

  connectSocket: (sessionId: string) => {
    clearReconnectTimer();
    manualClose = false;
    currentSocketSessionId = sessionId;

    if (activeSocket) {
      const old = activeSocket;
      activeSocket = null;
      old.onclose = null;
      old.close();
    }

    set({ wsStatus: reconnectAttempts > 0 ? "reconnecting" : "connecting" });
    const ws = new WebSocket(buildWsUrl(sessionId));
    activeSocket = ws;

    ws.onopen = () => {
      reconnectAttempts = 0;
      set({ wsStatus: "connected", error: null });
    };

    ws.onmessage = (ev) => {
      try {
        const parsed = JSON.parse(String(ev.data)) as WSEvent;
        if (parsed.type === "session_update") {
          set({ session: parsed.data as SessionSnapshot });
        } else if (parsed.type === "chat_message") {
          const msg = parsed.data as ChatMessage;
          set((st) => {
            if (!st.session) return st;
            if (st.session.chat_history.some((m) => m.id === msg.id)) {
              return st;
            }
            return {
              session: {
                ...st.session,
                chat_history: [...st.session.chat_history, msg],
              },
            };
          });
        } else if (parsed.type === "progress") {
          const prog = parsed.data as ProgressInfo;
          set((st) => {
            if (!st.session) return st;
            return {
              session: {
                ...st.session,
                progress: prog,
              },
            };
          });
        } else if (parsed.type === "error") {
          const errData = parsed.data as { message?: string };
          set({ error: errData?.message ?? "WebSocket error" });
        }
      } catch {
        // ignore malformed WS frames
      }
    };

    ws.onclose = () => {
      activeSocket = null;
      if (manualClose || !currentSocketSessionId) {
        set({ wsStatus: "disconnected" });
        return;
      }
      set({ wsStatus: "reconnecting" });
      reconnectAttempts += 1;
      const delay = Math.min(1000 * Math.pow(1.5, reconnectAttempts - 1), 8000);
      const targetSid = currentSocketSessionId;
      clearReconnectTimer();
      reconnectTimer = setTimeout(() => {
        if (!manualClose && targetSid) {
          get().connectSocket(targetSid);
        }
      }, delay);
    };

    ws.onerror = () => {
      // onclose handles reconnect
    };
  },

  disconnectSocket: () => {
    manualClose = true;
    currentSocketSessionId = null;
    reconnectAttempts = 0;
    clearReconnectTimer();
    if (activeSocket) {
      const ws = activeSocket;
      activeSocket = null;
      ws.onclose = null;
      ws.close();
    }
    set({ wsStatus: "disconnected" });
  },

  sendWsAction: (action: string, payload: Record<string, unknown> = {}) => {
    if (activeSocket && activeSocket.readyState === WebSocket.OPEN) {
      activeSocket.send(JSON.stringify({ action, payload }));
    }
  },

  initSession: async (prompt = "", intakeMode: IntakeMode = "MULTI_GUIDED") => {
    set({ busy: true, error: null });
    try {
      const snap = await apiClient.createSession(prompt, intakeMode);
      set({ session: snap, busy: false });
      get().connectSocket(snap.session_id);
      return snap;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      set({ busy: false, error: msg });
      throw err;
    }
  },

  setMode: async (intakeMode: IntakeMode, prompt?: string) => {
    const sid = get().session?.session_id;
    if (!sid) {
      await get().initSession(prompt ?? "", intakeMode);
      return;
    }
    set({ busy: true, error: null });
    try {
      const snap = await apiClient.setMode(sid, intakeMode, prompt);
      set({ session: snap, busy: false });
    } catch (err) {
      set({ busy: false, error: err instanceof Error ? err.message : String(err) });
    }
  },

  uploadView: async (viewName: string, file: File) => {
    const sid = get().session?.session_id;
    if (!sid) return;
    set({ busy: true, error: null });
    try {
      const snap = await apiClient.uploadView(sid, viewName, file);
      set({ session: snap, busy: false });
    } catch (err) {
      set({ busy: false, error: err instanceof Error ? err.message : String(err) });
    }
  },

  uploadBatch: async (files: File[]) => {
    const sid = get().session?.session_id;
    if (!sid || files.length === 0) return;
    set({ busy: true, error: null });
    try {
      const snap = await apiClient.uploadBatch(sid, files);
      set({ session: snap, busy: false });
    } catch (err) {
      set({ busy: false, error: err instanceof Error ? err.message : String(err) });
    }
  },

  skipSlot: async (viewName: string) => {
    const sid = get().session?.session_id;
    if (!sid) return;
    set({ busy: true, error: null });
    try {
      const snap = await apiClient.skipSlot(sid, viewName);
      set({ session: snap, busy: false });
    } catch (err) {
      set({ busy: false, error: err instanceof Error ? err.message : String(err) });
    }
  },

  relabelView: async (fromView: string, toView: string) => {
    const sid = get().session?.session_id;
    if (!sid) return;
    set({ busy: true, error: null });
    try {
      const snap = await apiClient.relabelView(sid, fromView, toView);
      set({ session: snap, busy: false });
    } catch (err) {
      set({ busy: false, error: err instanceof Error ? err.message : String(err) });
    }
  },

  runCoverageCheck: async () => {
    const sid = get().session?.session_id;
    if (!sid) return;
    set({ busy: true, error: null });
    try {
      const snap = await apiClient.runCoverageCheck(sid);
      set({ session: snap, busy: false });
    } catch (err) {
      set({ busy: false, error: err instanceof Error ? err.message : String(err) });
    }
  },

  respondAIConsent: async (decision: "consent_ai" | "skip_ai_reconstruct") => {
    const sid = get().session?.session_id;
    if (!sid) return;
    set({ busy: true, error: null });
    try {
      const snap = await apiClient.respondAIConsent(sid, decision);
      set({ session: snap, busy: false });
    } catch (err) {
      set({ busy: false, error: err instanceof Error ? err.message : String(err) });
    }
  },

  reviewAIView: async (viewName: string, action: "approve" | "regenerate") => {
    const sid = get().session?.session_id;
    if (!sid) return;
    set({ busy: true, error: null });
    try {
      const snap = await apiClient.reviewAIView(sid, viewName, action);
      set({ session: snap, busy: false });
    } catch (err) {
      set({ busy: false, error: err instanceof Error ? err.message : String(err) });
    }
  },

  startReconstruction: async (voxelResolution?: number) => {
    const sid = get().session?.session_id;
    if (!sid) return;
    set({ busy: true, error: null });
    try {
      const snap = await apiClient.startReconstruction(sid, voxelResolution);
      set({ session: snap, busy: false });
    } catch (err) {
      set({ busy: false, error: err instanceof Error ? err.message : String(err) });
    }
  },

  cancelReconstruction: async () => {
    const sid = get().session?.session_id;
    if (!sid) return;
    try {
      await apiClient.cancelReconstruction(sid);
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) });
    }
  },

  sendChatText: (content: string) => {
    const trimmed = content.trim();
    if (!trimmed) return;
    get().sendWsAction("chat", { content: trimmed });
  },
}));
