import type { IntakeMode, SessionSnapshot } from "../types/session";

async function parseResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.detail) {
        detail = String(body.detail);
      }
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const apiClient = {
  async createSession(prompt = "", intakeMode: IntakeMode = "MULTI_GUIDED"): Promise<SessionSnapshot> {
    const res = await fetch("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, intake_mode: intakeMode }),
    });
    return parseResponse<SessionSnapshot>(res);
  },

  async getSession(sessionId: string): Promise<SessionSnapshot> {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
    return parseResponse<SessionSnapshot>(res);
  },

  async setMode(sessionId: string, intakeMode: IntakeMode, prompt?: string): Promise<SessionSnapshot> {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/mode`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ intake_mode: intakeMode, prompt }),
    });
    return parseResponse<SessionSnapshot>(res);
  },

  async uploadView(sessionId: string, viewName: string, file: File): Promise<SessionSnapshot> {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(
      `/api/sessions/${encodeURIComponent(sessionId)}/views/${encodeURIComponent(viewName)}`,
      { method: "POST", body: form }
    );
    return parseResponse<SessionSnapshot>(res);
  },

  async uploadBatch(sessionId: string, files: File[]): Promise<SessionSnapshot> {
    const form = new FormData();
    for (const f of files) {
      form.append("files", f);
    }
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/views/batch`, {
      method: "POST",
      body: form,
    });
    return parseResponse<SessionSnapshot>(res);
  },

  async skipSlot(sessionId: string, viewName: string): Promise<SessionSnapshot> {
    const res = await fetch(
      `/api/sessions/${encodeURIComponent(sessionId)}/views/${encodeURIComponent(viewName)}/skip`,
      { method: "POST" }
    );
    return parseResponse<SessionSnapshot>(res);
  },

  async relabelView(sessionId: string, fromView: string, toView: string): Promise<SessionSnapshot> {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/views/relabel`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ from_view: fromView, to_view: toView }),
    });
    return parseResponse<SessionSnapshot>(res);
  },

  async runCoverageCheck(sessionId: string): Promise<SessionSnapshot> {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/coverage-check`, {
      method: "POST",
    });
    return parseResponse<SessionSnapshot>(res);
  },

  async respondAIConsent(
    sessionId: string,
    decision: "consent_ai" | "skip_ai_reconstruct"
  ): Promise<SessionSnapshot> {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/ai-consent`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decision }),
    });
    return parseResponse<SessionSnapshot>(res);
  },

  async reviewAIView(
    sessionId: string,
    viewName: string,
    action: "approve" | "regenerate"
  ): Promise<SessionSnapshot> {
    const res = await fetch(
      `/api/sessions/${encodeURIComponent(sessionId)}/review/${encodeURIComponent(viewName)}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action }),
      }
    );
    return parseResponse<SessionSnapshot>(res);
  },

  async startReconstruction(sessionId: string, voxelResolution?: number): Promise<SessionSnapshot> {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/reconstruct`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(voxelResolution ? { voxel_resolution: voxelResolution } : {}),
    });
    return parseResponse<SessionSnapshot>(res);
  },

  async cancelReconstruction(sessionId: string): Promise<{ session_id: string; cancelled: boolean }> {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/cancel`, {
      method: "POST",
    });
    return parseResponse<{ session_id: string; cancelled: boolean }>(res);
  },
};
