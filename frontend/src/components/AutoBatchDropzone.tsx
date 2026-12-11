import React, { useEffect, useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, Lock, UploadCloud } from "lucide-react";
import { selectIsReadOnly, useSessionStore } from "../store/useSessionStore";
import { ALL_CANONICAL_VIEWS, VIEW_LABELS } from "../types/session";

const DEBOUNCE_MS = 300;

export function AutoBatchDropzone() {
  const session = useSessionStore((s) => s.session);
  const uploadBatch = useSessionStore((s) => s.uploadBatch);
  const relabelView = useSessionStore((s) => s.relabelView);
  const runCoverageCheck = useSessionStore((s) => s.runCoverageCheck);
  const busy = useSessionStore((s) => s.busy);

  const [isDragging, setIsDragging] = useState(false);
  const pendingFilesRef = useRef<File[]>([]);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current) clearTimeout(timerRef.current);
    };
  }, []);

  if (!session) return null;
  const readOnly = selectIsReadOnly(session);

  const queueFiles = (fileList: FileList | null) => {
    if (readOnly || !fileList || fileList.length === 0) return;
    pendingFilesRef.current.push(...Array.from(fileList));
    if (timerRef.current) clearTimeout(timerRef.current);
    timerRef.current = setTimeout(() => {
      const batch = [...pendingFilesRef.current];
      pendingFilesRef.current = [];
      if (batch.length > 0) {
        void uploadBatch(batch);
      }
    }, DEBOUNCE_MS);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    queueFiles(e.dataTransfer.files);
  };

  const assignedSlots = Object.values(session.views).filter(
    (slot) => slot.file_path && slot.status === "APPROVED"
  );

  return (
    <div className="canvas-panel" data-testid="auto-batch-dropzone">
      <div className="canvas-toolbar">
        <div>
          <h2 className="panel-title">Chế độ Tự động (Auto-Batch)</h2>
          <p className="panel-subtitle">
            Thả toàn bộ ảnh cùng lúc — hệ thống tự lọc ảnh trùng (pHash/ORB) và phân loại góc.
          </p>
        </div>
        {!readOnly && (
          <button
            type="button"
            className="btn btn-primary"
            disabled={busy || assignedSlots.length === 0}
            onClick={() => void runCoverageCheck()}
          >
            Xác nhận & Kiểm tra độ phủ
          </button>
        )}
      </div>

      {readOnly && (
        <div className="readonly-banner" data-testid="readonly-banner">
          <Lock size={15} />
          <span>Chế độ chỉ đọc (Read-Only) — không thể thay đổi ảnh hoặc nhãn góc.</span>
        </div>
      )}

      <label
        className={`batch-drop-area ${isDragging ? "dragging" : ""} ${readOnly ? "disabled" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          if (!readOnly) setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
      >
        <UploadCloud size={32} />
        <strong>Kéo thả nhiều ảnh vào đây hoặc bấm để chọn</strong>
        <span>Hỗ trợ gom nhiều lượt thả tự động (debounce 300ms)</span>
        <input
          type="file"
          multiple
          accept="image/*"
          disabled={readOnly}
          className="sr-only"
          onChange={(e) => queueFiles(e.target.files)}
        />
      </label>

      <div className="batch-summary-bar">
        <span className="summary-chip chip-ok">
          <CheckCircle2 size={14} /> {assignedSlots.length} góc hợp lệ
        </span>
        <span className="summary-chip chip-warn">
          <AlertTriangle size={14} /> {session.duplicate_warnings.length} ảnh trùng bị loại
        </span>
        <span className="summary-chip chip-miss">
          Thiếu {session.missing_core_views.length} góc cốt lõi
          {session.missing_core_views.length > 0
            ? `: ${session.missing_core_views.join(", ")}`
            : ""}
        </span>
      </div>

      {assignedSlots.length > 0 && (
        <table className="batch-table">
          <thead>
            <tr>
              <th>Ảnh</th>
              <th>Góc đã phân loại</th>
              <th>Nguồn</th>
              <th>Đổi nhãn góc</th>
            </tr>
          </thead>
          <tbody>
            {assignedSlots.map((slot) => (
              <tr key={slot.view_name}>
                <td>
                  {slot.url && (
                    <img
                      src={slot.url}
                      alt={slot.view_name}
                      className="batch-thumb"
                    />
                  )}
                </td>
                <td>
                  <strong>{slot.view_name}</strong>
                </td>
                <td>{slot.source}</td>
                <td>
                  <select
                    data-testid={`relabel-${slot.view_name}`}
                    value={slot.view_name}
                    disabled={readOnly || busy}
                    onChange={(e) => void relabelView(slot.view_name, e.target.value)}
                  >
                    {ALL_CANONICAL_VIEWS.map((v) => (
                      <option key={v} value={v}>
                        {VIEW_LABELS[v].title} ({VIEW_LABELS[v].angle})
                      </option>
                    ))}
                  </select>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
