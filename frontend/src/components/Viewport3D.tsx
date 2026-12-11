import React, { Suspense, useEffect, useMemo, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { Center, OrbitControls, useGLTF } from "@react-three/drei";
import { AlertTriangle, Box, Download, Grid, Loader2, OctagonX, RotateCcw } from "lucide-react";
import * as THREE from "three";
import { useSessionStore } from "../store/useSessionStore";

const PIPELINE_STAGES = [
  "PREPROCESS",
  "PASS_TRIPASS",
  "DEPTH_HULL",
  "VOLUMETRIC_FUSION",
  "EXPORTING",
  "COMPLETED",
] as const;

function GlbModel({ url, wireframe }: { url: string; wireframe: boolean }) {
  const gltf = useGLTF(url);
  const cloned = useMemo(() => gltf.scene.clone(), [gltf.scene]);

  useEffect(() => {
    cloned.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.isMesh && mesh.material) {
        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const m of mats) {
          if ("wireframe" in m) {
            (m as THREE.MeshStandardMaterial).wireframe = wireframe;
            m.needsUpdate = true;
          }
        }
      }
    });
  }, [cloned, wireframe]);

  return (
    <Center>
      <primitive object={cloned} />
    </Center>
  );
}

export function Viewport3D() {
  const session = useSessionStore((s) => s.session);
  const cancelReconstruction = useSessionStore((s) => s.cancelReconstruction);
  const startReconstruction = useSessionStore((s) => s.startReconstruction);
  const [wireframe, setWireframe] = useState(false);

  if (!session) return null;

  const isRunning = session.state === "CORE_3D_ENGINE";
  const isCompleted = session.state === "COMPLETED" && Boolean(session.output_glb_url);
  const isFailed = session.state === "FAILED";
  const isCancelled = session.state === "CANCELLED";
  const prog = session.progress;

  return (
    <div className="viewport-panel">
      <div className="canvas-toolbar">
        <div>
          <h2 className="panel-title">
            <Box size={18} /> 3D Viewport (Core C++20 Engine)
          </h2>
          <p className="panel-subtitle">
            Giai đoạn: <strong data-testid="progress-stage">{prog.stage}</strong>{" "}
            (<span data-testid="progress-percent">{prog.progress}%</span>)
            {prog.message ? ` — ${prog.message}` : ""}
          </p>
        </div>

        <div className="toolbar-actions">
          {isRunning && (
            <button
              type="button"
              data-testid="cancel-job-btn"
              className="btn btn-danger"
              onClick={() => void cancelReconstruction()}
            >
              <OctagonX size={15} /> Hủy tác vụ
            </button>
          )}

          {(isFailed || isCancelled) && (
            <button
              type="button"
              data-testid="retry-job-btn"
              className="btn btn-primary"
              onClick={() => void startReconstruction()}
            >
              <RotateCcw size={15} /> Thử dựng lại
            </button>
          )}

          {isCompleted && (
            <>
              <button
                type="button"
                data-testid="wireframe-toggle"
                aria-pressed={wireframe}
                className={`btn ${wireframe ? "btn-primary" : "btn-secondary"}`}
                onClick={() => setWireframe((w) => !w)}
              >
                <Grid size={15} /> Wireframe
              </button>
              <a
                data-testid="download-glb"
                href={session.output_glb_url ?? "#"}
                download="model.glb"
                className="btn btn-primary"
              >
                <Download size={15} /> Tải .GLB
              </a>
              {session.output_obj_url && (
                <a
                  data-testid="download-obj"
                  href={session.output_obj_url}
                  download="model.obj"
                  className="btn btn-secondary"
                >
                  <Download size={15} /> Tải .OBJ
                </a>
              )}
            </>
          )}
        </div>
      </div>

      <div className="progress-track-wrap">
        <div className="progress-bar-bg">
          <div
            className="progress-bar-fill"
            style={{ width: `${Math.min(100, Math.max(0, prog.progress))}%` }}
          />
        </div>
        <div className="stage-pills">
          {PIPELINE_STAGES.map((st) => {
            const active = prog.stage === st;
            return (
              <span key={st} className={`stage-pill ${active ? "active" : ""}`}>
                {st}
              </span>
            );
          })}
        </div>
      </div>

      <div className="viewport-canvas-wrap">
        {isCompleted && session.output_glb_url ? (
          <Canvas camera={{ position: [2.2, 1.8, 2.6], fov: 45 }}>
            <ambientLight intensity={0.7} />
            <directionalLight position={[5, 8, 5]} intensity={1.1} />
            <directionalLight position={[-5, -4, -5]} intensity={0.4} />
            <Suspense fallback={null}>
              <GlbModel url={session.output_glb_url} wireframe={wireframe} />
            </Suspense>
            <OrbitControls makeDefault enableDamping />
          </Canvas>
        ) : isFailed || isCancelled ? (
          <div className="viewport-loading" data-testid="viewport-error">
            <AlertTriangle size={40} color="#f87171" />
            <h3>{isFailed ? "Lỗi khi dựng lưới 3D" : "Đã hủy tiến trình dựng 3D"}</h3>
            <p>{session.error || prog.message || "Vui lòng thử dựng lại."}</p>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => void startReconstruction()}
            >
              <RotateCcw size={15} /> Thử dựng lại
            </button>
          </div>
        ) : (
          <div className="viewport-loading">
            <Loader2 size={40} className="spin" />
            <h3>Đang dựng lưới 3D bằng Core C++20 (CPU OpenMP)...</h3>
            <p>
              {prog.stage}: {prog.message || "Vui lòng chờ hoàn tất"} ({prog.progress}%)
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
