# Changelog

All notable changes to the **Local-First 2D-to-3D Reconstructor** project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- **Phase 2 / Task 2.4 (`feat/phase2-reconstruct-cli-e2e`)**:
  - Wired `--mode reconstruct` into `core_cpp/src/main.cpp` streaming JSON-lines stages (`PREPROCESS` -> `PASS_TRIPASS` -> `DEPTH_HULL` -> `VOLUMETRIC_FUSION` -> `EXPORTING` -> `COMPLETED`) with `SIGTERM` cancellation safety.
  - Added `core_cpp/tests/run_e2e_reconstruct.py` E2E smoke test & CPU benchmark from 5 synthetic canonical views (`512x512`, `80³` voxel grid) -> verified valid `model.glb` (`781.5 KB`, 13,318 vertices, 26,632 triangles) and `model.obj` in **0.258s** wall time and **155.6 MB** peak RSS on CPU (`OMP_NUM_THREADS=4`).
  - Verified 22/22 GoogleTest + Phase 1 E2E + Phase 2 E2E all passing inside Docker.
- **Phase 2 / Task 2.3 (`feat/phase2-mesh-fusion`)**:
  - Implemented `core_cpp/src/mesh_fusion.hpp/cpp` via TDD (Red -> Green):
    - TSDF Volumetric Fusion combining Visual Hull SDF with `Z_macro` (ONNX Depth) and `Z_micro` (Tri-Pass Grid).
    - Watertight Surface Nets indexed mesh extraction on CPU with OpenMP.
    - Selective Laplacian Smoothing strictly locking vertices observed by real views and smoothing only unobserved/missing-view regions.
    - Camera Vertex-Color Projection from real views + binary glTF 2.0 (`.glb` via `tinygltf`) and Wavefront `.obj` export.
  - Verified 22/22 GoogleTest cases passing (including `.glb` binary magic/version/length verification and strict vertex-lock test).
- **Phase 2 / Task 2.2 (`feat/phase2-visual-hull`)**:
  - Implemented `core_cpp/src/visual_hull.hpp/cpp` via TDD (Red -> Green):
    - Canonical camera basis for 5 core + 3 optional views (`front`, `right`, `back`, `left`, `top`, `front_right`, `front_left`, `bottom`).
    - OpenMP parallel 3D voxel ray-carving via 2D silhouette signed-distance intersection (`64³–96³` configurable CPU grid or `voxel_size`), locking exact `(X, Y, Z)` proportions and generating watertight SDF volume.
  - Verified 20/20 GoogleTest cases passing (exact box `(X, Y, Z)` proportions, symmetric sphere SDF, cancellation safety).
- **Phase 2 / Task 2.1 (`feat/phase2-onnx-runtime`)**:
  - Added `scripts/download_models.sh` to download lightweight CPU-friendly `.onnx` models (`u2netp.onnx`, `depth_anything_v2_vits.onnx`) into `./models/` (mounted volume, excluded from Docker image).
  - Updated `Dockerfile` and `core_cpp/CMakeLists.txt` to integrate pre-built **ONNX Runtime C++ v1.20.1** (Linux x64) and header-only **tinygltf v2.9.3** (zero source compilation).
  - Implemented `core_cpp/src/bg_remover.hpp/cpp` (ONNX Runtime `CUDA -> CPUExecutionProvider`, `IntraOpNumThreads` from `OMP_NUM_THREADS`, bounding box alignment, multi-view brightness equalization, CPU fallback) and `core_cpp/src/depth_estimator.hpp/cpp` (ONNX Depth + deterministic synthetic macro-depth fallback) via TDD (Red -> Green).
  - Verified 17/17 GoogleTest cases passing inside CPU-only Docker container.
- **Phase 1 / Task 1.4 (`feat/phase1-core-cli-e2e`)**:
  - Implemented `core_cpp/src/main.cpp` standalone worker binary (`/usr/local/bin/core3d_worker`) via TDD (Red -> Green):
    - Supports `--mode validate`, `--mode tripass`, `--config <json>`, and `--help`.
    - Streams structured JSON-lines progress to `stdout` and supports safe `SIGTERM`/`SIGINT` cancellation.
  - Added Python E2E smoke test (`core_cpp/tests/run_e2e_smoke.py`) generating synthetic multi-view images and verifying both `--mode validate` (pHash + ORB + missing views) and `--mode tripass` (`512x512` intermediate PNGs).
  - Verified 13/13 GoogleTest unit tests + all E2E smoke tests passing inside CPU-only Docker container.
- **Phase 1 / Task 1.3 (`feat/phase1-core-tripass`)**:
  - Implemented `core_cpp/src/tri_pass_grid.hpp` & `tri_pass_grid.cpp` via TDD (Red -> Green):
    - OpenMP parallel 3-pass pipeline on CPU-capped `512x512` normalized grid.
    - Pass 1 (RGB): 3-channel Sobel edge extraction (`Z_rgb`).
    - Pass 2 (Negative `255 - RGB`): High-pass Gaussian detail extraction multiplied by `sign(Laplacian_gray)` to prevent depth inversion.
    - Pass 3 (Gray/Luminance): physical shading preservation (`Z_gray`).
    - Weighted fusion `Z_micro = 0.55 * Z_gray + 0.30 * Z_rgb + 0.15 * sign(Laplacian_gray) * |D_neg|`, intermediate debug PNG output, progress callbacks, and cancellation flag support.
  - Verified 13/13 GoogleTest cases passing inside CPU-only Docker container (`OMP_NUM_THREADS=4`).
- **Phase 1 / Task 1.2 (`feat/phase1-core-validator`)**:
  - Added `core_cpp/CMakeLists.txt` (C++20, `-O3`, OpenMP, OpenCV, Eigen3, nlohmann_json, GoogleTest/CTest).
  - Implemented `core_cpp/src/validator.hpp` & `validator.cpp` via TDD (Red -> Green):
    - Tier 1 duplicate file/crop detection via 64-bit DCT pHash (Hamming distance `<= 6`).
    - Tier 2 duplicate viewpoint detection via ORB + BFMatcher with Lowe's ratio test (`> 0.35`).
    - Canonical 5-view coverage check (`front`, `right`, `back`, `left`, `top`) and JSON serialization.
  - Verified 8/8 GoogleTest cases passing inside CPU-only Docker container (`OMP_NUM_THREADS=4`).
- **Phase 1 / Task 1.1 (`feat/phase1-monorepo-bootstrap`)**:
  - Initialized monorepo directory structure (`core_cpp/`, `backend/`, `frontend/`, `workspace/`, `models/`).
  - Added standard `.gitignore`, `.env.example`, multi-stage `Dockerfile` (CPU-only Ubuntu 24.04 + C++20 + OpenMP), and `docker-compose.yml` (port `8000`, mounted `./workspace` and `./models`).
  - Added `CHANGELOG.md` to track all phased milestones and TDD iterations.
