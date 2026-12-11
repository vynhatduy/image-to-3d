import React, { useEffect } from "react";
import { Box, PlusCircle, Wifi, WifiOff } from "lucide-react";
import { AutoBatchDropzone } from "./components/AutoBatchDropzone";
import { ChatPanel } from "./components/ChatPanel";
import { GuidedSlotGrid } from "./components/GuidedSlotGrid";
import { Viewport3D } from "./components/Viewport3D";
import { selectIsReadOnly, useSessionStore } from "./store/useSessionStore";

export function App() {
  const session = useSessionStore((s) => s.session);
  const wsStatus = useSessionStore((s) => s.wsStatus);
  const error = useSessionStore((s) => s.error);
  const clearError = useSessionStore((s) => s.clearError);
  const initSession = useSessionStore((s) => s.initSession);
  const setMode = useSessionStore((s) => s.setMode);

  useEffect(() => {
    if (!session) {
      void initSession("", "MULTI_GUIDED");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const readOnly = selectIsReadOnly(session);
  const show3DViewport =
    session?.state === "CORE_3D_ENGINE" ||
    session?.state === "FAILED" ||
    session?.state === "CANCELLED" ||
    (session?.state === "COMPLETED" && Boolean(session.output_glb_url));

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand">
          <Box size={22} />
          <h1>Local-First 2D-to-3D Reconstructor</h1>
          <span className="pill-cpu">Core C++20 • CPU-Only First</span>
        </div>

        <div className="header-controls">
          {!show3DViewport && session && !readOnly && (
            <div className="mode-tabs">
              <button
                type="button"
                className={`tab-btn ${session.intake_mode !== "MULTI_AUTO" ? "active" : ""}`}
                onClick={() => void setMode("MULTI_GUIDED")}
              >
                Chính xác (Guided)
              </button>
              <button
                type="button"
                className={`tab-btn ${session.intake_mode === "MULTI_AUTO" ? "active" : ""}`}
                onClick={() => void setMode("MULTI_AUTO")}
              >
                Tự động (Auto-Batch)
              </button>
            </div>
          )}

          <span className={`ws-badge ws-${wsStatus}`}>
            {wsStatus === "connected" ? <Wifi size={14} /> : <WifiOff size={14} />}
            WS: {wsStatus}
          </span>

          <button
            type="button"
            className="btn btn-sm btn-secondary"
            onClick={() => void initSession("", "MULTI_GUIDED")}
          >
            <PlusCircle size={14} /> Phiên mới
          </button>
        </div>
      </header>

      {error && (
        <div className="global-error">
          <span>{error}</span>
          <button type="button" className="btn btn-xs btn-ghost" onClick={clearError}>
            Đóng
          </button>
        </div>
      )}

      <main className="split-layout">
        <section className="left-pane">
          {!session ? (
            <div className="viewport-loading">Đang khởi tạo phiên làm việc...</div>
          ) : show3DViewport ? (
            <Viewport3D />
          ) : session.intake_mode === "MULTI_AUTO" ? (
            <AutoBatchDropzone />
          ) : (
            <GuidedSlotGrid />
          )}
        </section>

        <section className="right-pane">
          <ChatPanel />
        </section>
      </main>
    </div>
  );
}

export default App;
