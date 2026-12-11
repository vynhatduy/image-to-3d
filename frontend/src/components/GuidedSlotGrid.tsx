import React from "react";
import { Check, Lock, Maximize2, RefreshCw, SkipForward, Upload, X } from "lucide-react";
import { selectIsReadOnly, useSessionStore } from "../store/useSessionStore";
import {
  CORE_CANONICAL_VIEWS,
  OPTIONAL_CANONICAL_VIEWS,
  VIEW_LABELS,
  type CanonicalViewName,
  type ViewSlot,
} from "../types/session";

const DISPLAY_VIEWS: CanonicalViewName[] = [
  ...CORE_CANONICAL_VIEWS,
  ...OPTIONAL_CANONICAL_VIEWS,
];

export function GuidedSlotGrid() {
  const session = useSessionStore((s) => s.session);
  const uploadView = useSessionStore((s) => s.uploadView);
  const skipSlot = useSessionStore((s) => s.skipSlot);
  const reviewAIView = useSessionStore((s) => s.reviewAIView);
  const runCoverageCheck = useSessionStore((s) => s.runCoverageCheck);
  const startReconstruction = useSessionStore((s) => s.startReconstruction);
  const zoomedView = useSessionStore((s) => s.zoomedView);
  const setZoomedView = useSessionStore((s) => s.setZoomedView);
  const busy = useSessionStore((s) => s.busy);

  if (!session) return null;
  const readOnly = selectIsReadOnly(session);

  const handleFilePick = (viewName: string, files: FileList | null) => {
    if (readOnly || !files || files.length === 0) return;
    void uploadView(viewName, files[0]);
  };

  const handleDrop = (e: React.DragEvent, viewName: string) => {
    e.preventDefault();
    if (readOnly) return;
    handleFilePick(viewName, e.dataTransfer.files);
  };

  const userOriginals = Object.values(session.views).filter(
    (v) => v.source === "USER" && v.url
  );
  const zoomedSlot: ViewSlot | undefined = zoomedView ? session.views[zoomedView] : undefined;

  const hasPendingAI = Object.values(session.views).some(
    (s) => s.status === "PENDING_REVIEW"
  );
  const hasApprovedViews = Object.values(session.views).some(
    (s) => s.status === "APPROVED"
  );

  return (
    <div className="canvas-panel">
      <div className="canvas-toolbar">
        <div>
          <h2 className="panel-title">Bộ góc chuẩn (5 cốt lõi + 3 tăng cường)</h2>
          <p className="panel-subtitle">
            Trạng thái: <strong>{session.state}</strong>
            {session.active_slot ? ` • Đang hỏi góc: ${session.active_slot}` : ""}
          </p>
        </div>

        <div className="toolbar-actions">
          {!readOnly && session.state === "INTAKE_ROUTER" && (
            <button
              type="button"
              className="btn btn-primary"
              disabled={busy || !hasApprovedViews}
              onClick={() => void runCoverageCheck()}
            >
              Kiểm tra độ phủ
            </button>
          )}
          {!readOnly &&
            (session.state === "USER_REVIEW_GATE" || session.state === "CORE_3D_ENGINE") &&
            !hasPendingAI &&
            hasApprovedViews && (
              <button
                type="button"
                className="btn btn-success"
                disabled={busy}
                onClick={() => void startReconstruction()}
              >
                Bắt đầu dựng 3D
              </button>
            )}
        </div>
      </div>

      {readOnly && (
        <div className="readonly-banner" data-testid="readonly-banner">
          <Lock size={15} />
          <span>
            Chế độ chỉ đọc (Read-Only):{" "}
            {session.engine_locked
              ? "Đã khóa AI tạo sinh (engine_locked = true), đang xử lý lõi 3D C++ thuần túy."
              : "Hệ thống đang xử lý tác vụ, tạm khóa chỉnh sửa ảnh."}
          </span>
        </div>
      )}

      <div className="slot-grid">
        {DISPLAY_VIEWS.map((viewName) => {
          const slot: ViewSlot = session.views[viewName] ?? {
            view_name: viewName,
            status: "EMPTY",
            source: "NONE",
          };
          const meta = VIEW_LABELS[viewName];
          const isCore = (CORE_CANONICAL_VIEWS as readonly string[]).includes(viewName);
          const isActive = !readOnly && session.active_slot === viewName;
          const isMissing =
            session.state === "WAIT_AI_CONSENT" &&
            session.missing_core_views.includes(viewName);
          const isDuplicate = slot.status === "DUPLICATE_REJECTED";
          const isApproved = slot.status === "APPROVED";
          const isAI = slot.source === "AI";
          const isPendingReview =
            session.state === "USER_REVIEW_GATE" &&
            isAI &&
            slot.status === "PENDING_REVIEW";

          const cardClasses = [
            "slot-card",
            isActive ? "slot-active" : "",
            isApproved ? "slot-approved" : "",
            isDuplicate ? "slot-duplicate" : "",
            isMissing ? "slot-missing" : "",
            readOnly ? "slot-readonly" : "",
          ]
            .filter(Boolean)
            .join(" ");

          return (
            <div
              key={viewName}
              data-testid={`slot-${viewName}`}
              data-active={isActive ? "true" : "false"}
              data-status={slot.status}
              className={cardClasses}
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => handleDrop(e, viewName)}
            >
              <div className="slot-header">
                <span className="slot-title">
                  {meta.title} <small>({meta.angle})</small>
                </span>
                <div className="slot-badges">
                  {isCore ? (
                    <span className="badge badge-core">Core</span>
                  ) : (
                    <span className="badge badge-opt">Tùy chọn</span>
                  )}
                  {isAI && <span className="badge badge-ai">AI Generated</span>}
                  {isMissing && <span className="badge badge-missing">Missing</span>}
                  {isApproved && <span className="badge badge-ok">✓ Đạt</span>}
                  {slot.status === "SKIPPED" && (
                    <span className="badge badge-skip">Đã bỏ qua</span>
                  )}
                </div>
              </div>

              <div className="slot-body">
                {slot.url ? (
                  <div className="slot-preview-wrap">
                    <img src={slot.url} alt={viewName} className="slot-preview" />
                    <button
                      type="button"
                      className="zoom-btn"
                      title="Phóng to đối chiếu"
                      onClick={() => setZoomedView(viewName)}
                    >
                      <Maximize2 size={14} />
                    </button>
                  </div>
                ) : (
                  <label className={`slot-drop-label ${readOnly ? "disabled" : ""}`}>
                    <Upload size={20} />
                    <span>{isMissing ? "Missing — chờ tạo bù" : "Thả ảnh hoặc bấm chọn"}</span>
                    <input
                      data-testid={`file-input-${viewName}`}
                      type="file"
                      accept="image/*"
                      disabled={readOnly}
                      className="sr-only"
                      onChange={(e) => handleFilePick(viewName, e.target.files)}
                    />
                  </label>
                )}

                {slot.url && (
                  <input
                    data-testid={`file-input-${viewName}`}
                    type="file"
                    accept="image/*"
                    disabled={readOnly}
                    className="sr-only"
                    onChange={(e) => handleFilePick(viewName, e.target.files)}
                  />
                )}
              </div>

              {isDuplicate && slot.duplicate_warning && (
                <div className="slot-error">
                  Trùng ảnh ({slot.duplicate_warning.tier}) với{" "}
                  <strong>
                    {slot.duplicate_warning.view_a === viewName
                      ? slot.duplicate_warning.view_b
                      : slot.duplicate_warning.view_a}
                  </strong>
                  {slot.duplicate_warning.tier === "PHASH"
                    ? ` (Hamming=${slot.duplicate_warning.hamming_distance})`
                    : ` (ORB=${(slot.duplicate_warning.orb_match_ratio * 100).toFixed(0)}%)`}
                </div>
              )}

              <div className="slot-footer">
                {isPendingReview ? (
                  <div className="review-actions">
                    <button
                      type="button"
                      data-testid={`approve-${viewName}`}
                      className="btn btn-sm btn-success"
                      disabled={readOnly || busy}
                      onClick={() => void reviewAIView(viewName, "approve")}
                    >
                      <Check size={14} /> Duyệt
                    </button>
                    <button
                      type="button"
                      data-testid={`regenerate-${viewName}`}
                      className="btn btn-sm btn-secondary"
                      disabled={readOnly || busy}
                      onClick={() => void reviewAIView(viewName, "regenerate")}
                    >
                      <RefreshCw size={14} /> Tạo lại
                    </button>
                  </div>
                ) : (
                  !readOnly &&
                  !isApproved &&
                  session.state === "INTAKE_ROUTER" && (
                    <button
                      type="button"
                      data-testid={`skip-${viewName}`}
                      className="btn btn-sm btn-ghost"
                      disabled={busy}
                      onClick={() => void skipSlot(viewName)}
                    >
                      <SkipForward size={14} /> Bỏ qua góc này
                    </button>
                  )
                )}
              </div>
            </div>
          );
        })}
      </div>

      {zoomedSlot && zoomedSlot.url && (
        <div className="modal-backdrop" onClick={() => setZoomedView(null)}>
          <div className="modal-content" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3>
                Đối chiếu góc: <strong>{zoomedSlot.view_name}</strong> ({zoomedSlot.source})
              </h3>
              <button
                type="button"
                className="btn btn-sm btn-ghost"
                onClick={() => setZoomedView(null)}
              >
                <X size={16} />
              </button>
            </div>
            <div className="compare-grid">
              <div className="compare-pane">
                <h4>Ảnh đang xem ({zoomedSlot.view_name})</h4>
                <img src={zoomedSlot.url} alt={zoomedSlot.view_name} />
              </div>
              {userOriginals.length > 0 && (
                <div className="compare-pane">
                  <h4>Ảnh gốc tham chiếu ({userOriginals[0].view_name})</h4>
                  <img
                    src={userOriginals[0].url ?? ""}
                    alt={userOriginals[0].view_name}
                  />
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
