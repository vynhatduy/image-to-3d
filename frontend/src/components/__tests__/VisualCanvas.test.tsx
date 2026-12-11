import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { GuidedSlotGrid } from "../GuidedSlotGrid";
import { AutoBatchDropzone } from "../AutoBatchDropzone";
import { useSessionStore } from "../../store/useSessionStore";
import { CORE_CANONICAL_VIEWS, type SessionSnapshot } from "../../types/session";

function makeSession(overrides: Partial<SessionSnapshot> = {}): SessionSnapshot {
  return {
    session_id: "sess-ui-1",
    state: "INTAKE_ROUTER",
    intake_mode: "MULTI_GUIDED",
    prompt: "ceramic mug",
    engine_locked: false,
    active_slot: "right",
    views: {
      front: {
        view_name: "front",
        status: "APPROVED",
        source: "USER",
        file_path: "inputs/front.png",
        url: "/api/sessions/sess-ui-1/files/inputs/front.png",
      },
      right: {
        view_name: "right",
        status: "DUPLICATE_REJECTED",
        source: "NONE",
        duplicate_warning: {
          view_a: "front",
          view_b: "right",
          tier: "PHASH",
          hamming_distance: 2,
          orb_match_ratio: 0,
        },
      },
      back: { view_name: "back", status: "EMPTY", source: "NONE" },
      left: { view_name: "left", status: "EMPTY", source: "NONE" },
      top: { view_name: "top", status: "EMPTY", source: "NONE" },
    },
    missing_core_views: ["right", "back", "left", "top"],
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

describe("GuidedSlotGrid & AutoBatchDropzone", () => {
  beforeEach(() => {
    useSessionStore.getState().reset();
  });

  it("highlights active_slot, shows red duplicate reason, and allows skipping a slot", () => {
    const skipSpy = vi.fn().mockResolvedValue(undefined);
    useSessionStore.setState({ session: makeSession(), skipSlot: skipSpy });

    render(<GuidedSlotGrid />);

    const rightCard = screen.getByTestId("slot-right");
    expect(rightCard).toHaveAttribute("data-active", "true");
    expect(rightCard).toHaveAttribute("data-status", "DUPLICATE_REJECTED");
    expect(screen.getByText(/PHASH/i)).toBeInTheDocument();

    const skipBtn = screen.getByTestId("skip-right");
    fireEvent.click(skipBtn);
    expect(skipSpy).toHaveBeenCalledWith("right");
  });

  it("renders Missing dashed badges in WAIT_AI_CONSENT and AI Generated review buttons in USER_REVIEW_GATE", () => {
    const reviewSpy = vi.fn().mockResolvedValue(undefined);
    useSessionStore.setState({
      session: makeSession({
        state: "WAIT_AI_CONSENT",
        missing_core_views: ["top"],
      }),
    });

    const { rerender } = render(<GuidedSlotGrid />);
    expect(screen.getByTestId("slot-top")).toHaveTextContent(/Missing/i);

    useSessionStore.setState({
      session: makeSession({
        state: "USER_REVIEW_GATE",
        missing_core_views: [],
        views: {
          ...makeSession().views,
          top: {
            view_name: "top",
            status: "PENDING_REVIEW",
            source: "AI",
            file_path: "ai_generated/top.png",
            url: "/api/sessions/sess-ui-1/files/ai_generated/top.png",
          },
        },
      }),
      reviewAIView: reviewSpy,
    });
    rerender(<GuidedSlotGrid />);

    expect(screen.getByTestId("slot-top")).toHaveTextContent(/AI Generated/i);
    fireEvent.click(screen.getByTestId("approve-top"));
    expect(reviewSpy).toHaveBeenCalledWith("top", "approve");

    fireEvent.click(screen.getByTestId("regenerate-top"));
    expect(reviewSpy).toHaveBeenCalledWith("top", "regenerate");
  });

  it("switches GuidedSlotGrid to read-only when engine_locked or AI_VIEW_GEN", () => {
    useSessionStore.setState({
      session: makeSession({ state: "AI_VIEW_GEN", engine_locked: false }),
    });
    render(<GuidedSlotGrid />);
    expect(screen.getByTestId("readonly-banner")).toBeInTheDocument();
    for (const v of CORE_CANONICAL_VIEWS) {
      const input = screen.getByTestId(`file-input-${v}`) as HTMLInputElement;
      expect(input.disabled).toBe(true);
    }
  });

  it("renders AutoBatchDropzone summary, duplicate count, and supports relabeling", () => {
    const relabelSpy = vi.fn().mockResolvedValue(undefined);
    useSessionStore.setState({
      session: makeSession({
        intake_mode: "MULTI_AUTO",
        duplicate_warnings: [
          { view_a: "batch_0", view_b: "batch_1", tier: "PHASH", hamming_distance: 1, orb_match_ratio: 0 },
        ],
      }),
      relabelView: relabelSpy,
    });

    render(<AutoBatchDropzone />);
    expect(screen.getByTestId("auto-batch-dropzone")).toBeInTheDocument();
    expect(screen.getByText(/1 ảnh trùng bị loại/i)).toBeInTheDocument();

    const select = screen.getByTestId("relabel-front") as HTMLSelectElement;
    fireEvent.change(select, { target: { value: "left" } });
    expect(relabelSpy).toHaveBeenCalledWith("front", "left");
  });
});
