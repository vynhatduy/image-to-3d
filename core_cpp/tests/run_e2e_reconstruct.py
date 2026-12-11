#!/usr/bin/env python3
"""End-to-end smoke test & CPU benchmark for `core3d_worker --mode reconstruct` (Phase 2).

Generates 5 canonical synthetic views (front, right, back, left, top), runs the full
C++20 pipeline (BG Removal + BBox Align + Brightness Equalize + Tri-Pass Grid +
ONNX/Fallback Depth + Visual Hull + TSDF Volumetric Fusion + Selective Laplacian
Smoothing + GLB/OBJ export), validates the output `.glb` & `.obj`, and reports
CPU wall-clock latency and peak RSS memory.
"""

import json
import math
import os
import resource
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

WORKER_BIN = os.environ.get("CORE3D_WORKER_BIN", "/usr/local/bin/core3d_worker")


def make_canonical_object_view(view_name: str, color_bgr: tuple[int, int, int], size: int = 512) -> np.ndarray:
    img = np.full((size, size, 3), 235, dtype=np.uint8)
    cx, cy = size // 2, size // 2
    rx = int(size * 0.30) if view_name in ("front", "back", "top") else int(size * 0.24)
    ry = int(size * 0.34) if view_name != "top" else int(size * 0.24)

    y, x = np.mgrid[0:size, 0:size]
    nx = (x - cx) / float(rx)
    ny = (y - cy) / float(ry)
    r2 = nx * nx + ny * ny
    inside = r2 <= 1.0

    shade = np.zeros((size, size), dtype=np.float32)
    shade[inside] = 0.55 + 0.45 * np.sqrt(np.clip(1.0 - r2[inside], 0.0, 1.0))

    # Add subtle micro-texture stripes so Tri-Pass Grid extracts rich micro-detail
    ripple = 1.0 + 0.08 * np.sin(x * 0.12) * np.cos(y * 0.12)
    for c in range(3):
        ch = img[:, :, c].astype(np.float32)
        ch[inside] = np.clip(color_bgr[c] * shade[inside] * ripple[inside], 10, 250)
        img[:, :, c] = ch.astype(np.uint8)
    return img


def verify_glb_binary(glb_path: Path) -> dict:
    raw = glb_path.read_bytes()
    assert len(raw) > 1024, f"GLB too small: {len(raw)} bytes"
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF", f"Invalid GLB magic: {magic!r}"
    assert version == 2, f"Expected glTF version 2, got {version}"
    assert total_len == len(raw), f"GLB length mismatch: header={total_len}, file={len(raw)}"

    chunk0_len, chunk0_type = struct.unpack_from("<I4s", raw, 12)
    assert chunk0_type == b"JSON", f"Expected JSON chunk 0, got {chunk0_type!r}"
    gltf_json = json.loads(raw[20 : 20 + chunk0_len].decode("utf-8"))

    attrs = gltf_json["meshes"][0]["primitives"][0]["attributes"]
    assert "POSITION" in attrs and "NORMAL" in attrs and "COLOR_0" in attrs, (
        f"Missing mesh attributes in GLB: {attrs}"
    )
    return gltf_json


def main() -> int:
    work_dir = Path(tempfile.mkdtemp(prefix="core3d_e2e_reconstruct_"))
    try:
        inputs_dir = work_dir / "inputs"
        inter_dir = work_dir / "intermediate"
        output_dir = work_dir / "output"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        inter_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        canonical_views = [
            ("front", (60, 120, 210)),
            ("right", (80, 180, 90)),
            ("back",  (200, 90, 70)),
            ("left",  (180, 170, 60)),
            ("top",   (90, 190, 200)),
        ]

        view_entries = []
        for name, bgr in canonical_views:
            img_path = inputs_dir / f"{name}.png"
            cv2.imwrite(str(img_path), make_canonical_object_view(name, bgr, 512))
            view_entries.append({"view_name": name, "file_path": str(img_path)})

        glb_path = output_dir / "model.glb"
        obj_path = output_dir / "model.obj"
        cfg_path = work_dir / "reconstruct_cfg.json"
        cfg = {
            "grid_size": 512,
            "voxel_resolution": 80,
            "intermediate_dir": str(inter_dir),
            "output_glb_path": str(glb_path),
            "output_obj_path": str(obj_path),
            "models_dir": os.environ.get("MODELS_DIR", "/app/models"),
            "views": view_entries,
        }
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        t0 = time.perf_counter()
        proc = subprocess.run(
            [WORKER_BIN, "--mode", "reconstruct", "--config", str(cfg_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        elapsed_s = time.perf_counter() - t0
        peak_rss_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0

        assert proc.returncode == 0, (
            f"reconstruct failed (rc={proc.returncode})\nstdout={proc.stdout}\nstderr={proc.stderr}"
        )

        events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        stages = [e["stage"] for e in events if e.get("type") == "progress"]
        required_stages = {
            "PREPROCESS",
            "PASS_TRIPASS",
            "DEPTH_HULL",
            "VOLUMETRIC_FUSION",
            "EXPORTING",
            "COMPLETED",
        }
        assert required_stages.issubset(set(stages)), (
            f"Missing required stages: {required_stages - set(stages)}; got {stages}"
        )

        results = [e for e in events if e.get("type") == "result"]
        assert len(results) == 1 and results[0]["status"] == "ok" and results[0]["mode"] == "reconstruct"
        data = results[0]["data"]

        assert data["vertex_count"] > 500, f"Too few vertices: {data['vertex_count']}"
        assert data["triangle_count"] > 500, f"Too few triangles: {data['triangle_count']}"
        assert data["locked_vertex_count"] > 0
        assert data["smoothed_vertex_count"] > 0
        assert data["execution_provider"] in ("CPUExecutionProvider", "CUDAExecutionProvider")

        assert glb_path.exists() and obj_path.exists()
        verify_glb_binary(glb_path)

        glb_kb = glb_path.stat().st_size / 1024.0
        obj_kb = obj_path.stat().st_size / 1024.0
        print("[PASS] --mode reconstruct E2E & CPU Benchmark")
        print(
            f"  Wall time       : {elapsed_s:.3f} s (OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', '4')})\n"
            f"  Peak RSS RAM    : {peak_rss_mb:.1f} MB\n"
            f"  Provider        : {data['execution_provider']}\n"
            f"  Voxel grid      : {cfg['voxel_resolution']}^3\n"
            f"  Mesh geometry   : {data['vertex_count']} vertices, {data['triangle_count']} triangles\n"
            f"  Selective lock  : {data['locked_vertex_count']} locked (real views), "
            f"{data['smoothed_vertex_count']} smoothed (unobserved)\n"
            f"  Output files    : model.glb ({glb_kb:.1f} KB), model.obj ({obj_kb:.1f} KB)"
        )
        return 0
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
