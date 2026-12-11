import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ChatPanel } from "../ChatPanel";
import { Viewport3D } from "../Viewport3D";
import { useSessionStore } from "../../store/useSessionStore";
import type { SessionSnapshot } from "../../types/session";

vi.mock("@react-three/fiber", () => ({
  Canvas: ({ children }: { children?: React.ReactNode }) => (
    <div data-testid="r3f-canvas">{children}</div>
  ),
}));

vi.mock("@react-three/drei", () => ({
  OrbitControls: () => <div data-testid="orbit-controls" />,
  Environment: () => null,
  Center: ({ children }: { children?: React.ReactNode }) => <div>{children}</div>,
  useGLTF: () => ({ scene: { clone: () => ({ traverse: () => {} }) } }),
}));

function makeSession(overrides: Partial<SessionSnapshot> = {}): SessionSnapshot {
  return {
    session_id: "sess-cv-1",
    state: "WAIT_AI_CONSENT",
    intake_mode: "MULTI_GUIDED",
    prompt: "ceramic mug",
    engine_locked: false,
    active_slot: null,
    views: {},
    missing_core_views: ["top"],
    duplicate_warnings: [],
    progress: { stage: "IDLE", progress: 0, message: "" },
    output_glb_url: null,
    output_obj_url: null,
    error: null,
    chat_history: [
      {
        id: "msg-1",
        role: "assistant",
        content: "Thiếu góc top. Bạn có đồng ý gọi AI tạo bù không?",
        actions: [
          { id: "consent_ai", label: "Đồng ý gọi AI tạo bù", variant: "primary", payload: {} },
          { id: "skip_ai_reconstruct", label: "Bỏ qua, dựng 3D ngay", variant: "secondary", payload: {} },
        ],
        created_at: "2026-12-11T00:00:00Z",
      },
    ],
    created_at: "2026-12-11T00:00:00Z",
    updated_at: "2026-12-11T00:00:00Z",
    ...overrides,
  };
}

describe("ChatPanel & Viewport3D", () => {
  beforeEach(() => {
    useSessionStore.getState().reset();
  });

  it("renders ChatPanel quick mode buttons and WAIT_AI_CONSENT action cards", () => {
    const consentSpy = vi.fn().mockResolvedValue(undefined);
    const modeSpy = vi.fn().mockResolvedValue(undefined);
    useSessionStore.setState({
      session: makeSession(),
      respondAIConsent: consentSpy,
      setMode: modeSpy,
    });

    render(<ChatPanel />);

    fireEvent.click(screen.getByTestId("quick-mode-auto"));
    expect(modeSpy).toHaveBeenCalledWith("MULTI_AUTO");

    fireEvent.click(screen.getByText("Đồng ý gọi AI tạo bù"));
    expect(consentSpy).toHaveBeenCalledWith("consent_ai");

    fireEvent.click(screen.getByText("Bỏ qua, dựng 3D ngay"));
    expect(consentSpy).toHaveBeenCalledWith("skip_ai_reconstruct");
  });

  it("shows engine_locked badge and download links in ChatPanel when COMPLETED", () => {
    useSessionStore.setState({
      session: makeSession({
        state: "COMPLETED",
        engine_locked: true,
        output_glb_url: "/api/sessions/sess-cv-1/files/output/model.glb",
        output_obj_url: "/api/sessions/sess-cv-1/files/output/model.obj",
      }),
    });

    render(<ChatPanel />);
    expect(screen.getByTestId("chat-engine-locked")).toBeInTheDocument();
    expect(screen.getByTestId("chat-download-glb")).toHaveAttribute(
      "href",
      "/api/sessions/sess-cv-1/files/output/model.glb"
    );
  });

  it("renders Viewport3D real-time progress + cancel button during CORE_3D_ENGINE", () => {
    const cancelSpy = vi.fn().mockResolvedValue(undefined);
    useSessionStore.setState({
      session: makeSession({
        state: "CORE_3D_ENGINE",
        engine_locked: true,
        progress: { stage: "VOLUMETRIC_FUSION", progress: 72, message: "TSDF fusion" },
      }),
      cancelReconstruction: cancelSpy,
    });

    render(<Viewport3D />);
    expect(screen.getByTestId("progress-stage")).toHaveTextContent("VOLUMETRIC_FUSION");
    expect(screen.getByTestId("progress-percent")).toHaveTextContent("72%");

    fireEvent.click(screen.getByTestId("cancel-job-btn"));
    expect(cancelSpy).toHaveBeenCalledTimes(1);
  });

  it("renders Three.js canvas, wireframe toggle, and .glb/.obj downloads when COMPLETED", () => {
    useSessionStore.setState({
      session: makeSession({
        state: "COMPLETED",
        engine_locked: true,
        progress: { stage: "COMPLETED", progress: 100, message: "Done" },
        output_glb_url: "/api/sessions/sess-cv-1/files/output/model.glb",
        output_obj_url: "/api/sessions/sess-cv-1/files/output/model.obj",
      }),
    });

    render(<Viewport3D />);
    expect(screen.getByTestId("r3f-canvas")).toBeInTheDocument();
    const wfBtn = screen.getByTestId("wireframe-toggle");
    expect(wfBtn).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(wfBtn);
    expect(wfBtn).toHaveAttribute("aria-pressed", "true");

    expect(screen.getByTestId("download-glb")).toHaveAttribute(
      "href",
      "/api/sessions/sess-cv-1/files/output/model.glb"
    );
    expect(screen.getByTestId("download-obj")).toHaveAttribute(
      "href",
      "/api/sessions/sess-cv-1/files/output/model.obj"
    );
  });
});
