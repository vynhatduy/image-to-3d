import React, { useState } from "react";
import { Download, ImagePlus, Lock, Send, Sparkles } from "lucide-react";
import { selectIsReadOnly, useSessionStore } from "../store/useSessionStore";
import type { ActionButton, IntakeMode } from "../types/session";

export function ChatPanel() {
  const session = useSessionStore((s) => s.session);
  const busy = useSessionStore((s) => s.busy);
  const setMode = useSessionStore((s) => s.setMode);
  const initSession = useSessionStore((s) => s.initSession);
  const uploadView = useSessionStore((s) => s.uploadView);
  const uploadBatch = useSessionStore((s) => s.uploadBatch);
  const skipSlot = useSessionStore((s) => s.skipSlot);
  const respondAIConsent = useSessionStore((s) => s.respondAIConsent);
  const reviewAIView = useSessionStore((s) => s.reviewAIView);
  const startReconstruction = useSessionStore((s) => s.startReconstruction);
  const sendChatText = useSessionStore((s) => s.sendChatText);

  const [input, setInput] = useState("");
  const [dragOver, setDragOver] = useState(false);

  if (!session) return null;
  const readOnly = selectIsReadOnly(session);

  const handleActionClick = (action: ActionButton) => {
    if (action.id === "consent_ai" || action.id === "skip_ai_reconstruct") {
      void respondAIConsent(action.id);
    } else if (action.id === "set_mode" && action.payload?.intake_mode) {
      void setMode(action.payload.intake_mode as IntakeMode);
    } else if (action.id === "skip_slot" && action.payload?.view_name) {
      void skipSlot(String(action.payload.view_name));
    } else if (action.id === "approve_view" && action.payload?.view_name) {
      void reviewAIView(String(action.payload.view_name), "approve");
    } else if (action.id === "regenerate_view" && action.payload?.view_name) {
      void reviewAIView(String(action.payload.view_name), "regenerate");
    } else if (action.id === "start_reconstruct") {
      void startReconstruction();
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed) return;
    setInput("");
    if (session.state === "INTAKE_ROUTER" && !session.prompt) {
      void initSession(trimmed, "PROMPT");
    } else {
      sendChatText(trimmed);
    }
  };

  const handleFilesInChat = (files: FileList | null) => {
    if (readOnly || !files || files.length === 0) return;
    if (files.length === 1) {
      const targetSlot = session.active_slot || "front";
      void uploadView(targetSlot, files[0]);
    } else {
      void uploadBatch(Array.from(files));
    }
  };

  const approvedCount = Object.values(session.views).filter(
    (v) => v.status === "APPROVED"
  ).length;

  return (
    <aside
      className={`chat-panel ${dragOver ? "chat-drag-over" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        if (!readOnly) setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
        handleFilesInChat(e.dataTransfer.files);
      }}
    >
      <div className="chat-header">
        <div className="chat-title-row">
          <Sparkles size={18} />
          <h2>AI Điều phối 2D → 3D</h2>
        </div>
        {!readOnly && (
          <div className="quick-mode-bar">
            <button
              type="button"
              data-testid="quick-mode-guided"
              className={`btn btn-xs ${
                session.intake_mode === "MULTI_GUIDED" ? "btn-primary" : "btn-secondary"
              }`}
              disabled={busy}
              onClick={() => void setMode("MULTI_GUIDED")}
            >
              Chế độ Chính xác
            </button>
            <button
              type="button"
              data-testid="quick-mode-auto"
              className={`btn btn-xs ${
                session.intake_mode === "MULTI_AUTO" ? "btn-primary" : "btn-secondary"
              }`}
              disabled={busy}
              onClick={() => void setMode("MULTI_AUTO")}
            >
              Chế độ Tự động
            </button>
          </div>
        )}
      </div>

      {session.engine_locked && (
        <div className="engine-locked-card" data-testid="chat-engine-locked">
          <div className="locked-title">
            <Lock size={15} />
            <strong>AI Tạo sinh đã khóa (engine_locked = true)</strong>
          </div>
          <p>
            Lõi C++20 đang/đã dựng lưới từ {approvedCount} góc ảnh hợp lệ — tuyệt đối không
            gọi AI tạo sinh.
          </p>
          {session.output_glb_url && (
            <div className="locked-downloads">
              <a
                data-testid="chat-download-glb"
                href={session.output_glb_url}
                download="model.glb"
                className="btn btn-sm btn-primary"
              >
                <Download size={14} /> Tải .GLB
              </a>
              {session.output_obj_url && (
                <a
                  data-testid="chat-download-obj"
                  href={session.output_obj_url}
                  download="model.obj"
                  className="btn btn-sm btn-secondary"
                >
                  <Download size={14} /> Tải .OBJ
                </a>
              )}
            </div>
          )}
        </div>
      )}

      <div className="chat-messages">
        {session.chat_history.map((msg) => (
          <div key={msg.id} className={`chat-bubble chat-${msg.role}`}>
            <div className="chat-content">{msg.content}</div>
            {msg.actions && msg.actions.length > 0 && (
              <div className="chat-actions">
                {msg.actions.map((act, idx) => (
                  <button
                    key={`${msg.id}-${act.id}-${idx}`}
                    type="button"
                    className={`btn btn-sm ${
                      act.variant === "secondary" ? "btn-secondary" : "btn-primary"
                    }`}
                    disabled={busy || (session.engine_locked && act.id !== "start_reconstruct")}
                    onClick={() => handleActionClick(act)}
                  >
                    {act.label}
                  </button>
                ))}
              </div>
            )}
          </div>
        ))}
      </div>

      <form className="chat-input-bar" onSubmit={handleSubmit}>
        <label
          className={`btn btn-icon btn-secondary ${readOnly ? "disabled" : ""}`}
          title="Đính kèm ảnh trực tiếp vào chat"
        >
          <ImagePlus size={16} />
          <input
            type="file"
            accept="image/*"
            multiple
            disabled={readOnly}
            className="sr-only"
            onChange={(e) => handleFilesInChat(e.target.files)}
          />
        </label>
        <input
          type="text"
          className="chat-text-input"
          placeholder={
            readOnly
              ? "AI đã khóa trong giai đoạn dựng 3D..."
              : "Nhập Prompt mô tả vật thể hoặc thả ảnh vào đây..."
          }
          value={input}
          disabled={readOnly}
          onChange={(e) => setInput(e.target.value)}
        />
        <button
          type="submit"
          className="btn btn-icon btn-primary"
          disabled={readOnly || !input.trim()}
          title="Gửi"
        >
          <Send size={16} />
        </button>
      </form>
    </aside>
  );
}
