# Changelog

All notable changes to the **Local-First 2D-to-3D Reconstructor** project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.0.1] - 2026-12-11

### Fixed
- **Auto-Trigger 3D Reconstruction (`fix/auto-reconstruct-webp-error-handling`)**:
  - Automatically schedule background `core3d_worker --mode reconstruct` (with duplicate-job guard) on every state transition into `CORE_3D_ENGINE` (`POST /coverage-check`, `POST /ai-consent`, `POST /review/{view}`, and WebSocket actions), fixing the UI hanging at `0%`.
  - Normalized uploaded images (`.webp`, RGBA, EXIF-rotated) to clean RGB `.png` via Pillow on ingest so `core3d_worker` reliably processes all 8 canonical `.webp` views.
  - Added explicit `std::flush` on every JSON-lines output in `core_cpp/src/main.cpp`.
  - Ensured background worker crashes/exceptions are never swallowed: full `stderr` & traceback are logged to `uvicorn` stdout, persisted as `FAILED`, and broadcast via WebSocket; added error + `[Thử dựng lại]` retry UI in `Viewport3D`.
  - Added regression tests (`test_coverage_check_auto_triggers_reconstruct_with_8_webp_views`, `test_background_worker_error_never_swallowed_and_broadcasts_failed`) — **27/27 Pytest** and **12/12 Vitest** passing.

## [1.0.0] - 2026-12-11

### Added
- **Phase 5 / Task 5.4 (`feat/phase5-release-v1`)**:
  - Added comprehensive operational documentation in `README.md` (architecture, 1-command `docker compose up --build -d`, `.env` AI provider setup, `scripts/download_models.sh`, and full test/benchmark commands).
  - Completed final full-stack regression verification across all suites: **22/22 C++ GoogleTest**, **25/25 Backend Pytest**, **12/12 Frontend Vitest**, and **7/7 Live 1-Container E2E checks**.
  - Tagged and released **`v1.0.0`**.
- **Phase 5 / Task 5.3 (`feat/phase5-docker-compose-healthcheck`)**:
  - Updated `docker-compose.yml` with built-in HTTP healthcheck (`GET /api/health`), `DEFAULT_VOXEL_RESOLUTION`, `AI_PROVIDER`, volume mounts (`./workspace`, `./models`), and `restart: unless-stopped`.
  - Verified clean end-to-end startup with `docker compose up --build -d` reaching `healthy` state and serving SPA + API on port `8000`.
- **Phase 5 / Task 5.2 (`feat/phase5-cpu-benchmark-tuning`)**:
  - Added `scripts/benchmark_cpu.py` and published `docs/BENCHMARK.md` measuring CPU-only performance (`512x512`, 5 canonical views): `0.938s` wall time, `104.3 MB` peak RSS, `43,074` vertices / `88,488` triangles at default `80³` (`voxel_size=0.025`, `OMP_NUM_THREADS=4`, Tri-Pass weights `0.55 / 0.30 / 0.15`).
- **Phase 5 / Task 5.1 (`feat/phase5-live-e2e-suite`)**:
  - Added `tests/e2e_container_suite.py` verifying all 4 intake branches (`PROMPT`, `SINGLE_IMAGE`, `MULTI_GUIDED`, `MULTI_AUTO`), `engine_locked = true` read-only enforcement, `SIGTERM` cancellation with zero zombie `core3d_worker` processes, and SQLite + `./workspace` persistence across container restarts.
- **Phase 4 / Task 4.4 (`feat/phase4-docker-spa-integration`)**:
  - Updated `Dockerfile` with `frontend-builder` (`node:20-slim`, `npm ci && npm run build`) and `frontend-tester` stages, copying `frontend/dist` directly into the single `runtime` container served by FastAPI on port `8000`; added `.dockerignore`.
  - Added SPA root serving test (`test_spa_root_serves_react_index_html`) in `backend/tests/test_api_e2e.py`.
  - Verified full Docker suite: **12/12 Vitest**, **25/25 Pytest**, and live container verification (`GET /` React SPA `200 OK`, `GET /api/health`, `POST /api/sessions`, and live `ws://127.0.0.1:8000/ws/sessions/{id}`).
- **Phase 4 / Task 4.3 (`feat/phase4-chat-and-3d-viewport`)**:
  - Implemented `ChatPanel` (`frontend/src/components/ChatPanel.tsx`) with Prompt/image drag-drop input, quick Guided/Auto mode buttons, inline `WAIT_AI_CONSENT` action cards (`[Đồng ý gọi AI tạo bù]` / `[Bỏ qua, dựng 3D ngay]`), and `engine_locked = true` download status card.
  - Implemented `Viewport3D` (`frontend/src/components/Viewport3D.tsx`) using `@react-three/fiber` + `@react-three/drei` (`OrbitControls`, `useGLTF`), wireframe toggle, real-time C++ stage progress bar, `[Hủy tác vụ]` (`SIGTERM`), and `.glb` / `.obj` downloads; assembled Split-Screen layout (68% Left / 32% Right) in `App.tsx`.
- **Phase 4 / Task 4.2 (`feat/phase4-visual-canvas`)**:
  - Implemented `GuidedSlotGrid` (5 core + 3 optional views, active highlight, green approved, red duplicate warning with pHash/ORB reason, dashed `Missing` badge, `AI Generated` granular `[✓ Duyệt]` / `[↻ Tạo lại]` & zoom comparison modal, `skip_slot`, and `read-only` State Guardrails).
  - Implemented `AutoBatchDropzone` (300ms debounced multi-image dropzone, classified summary table, duplicate count, missing list, and relabel dropdown).
- **Phase 4 / Task 4.1 (`feat/phase4-frontend-store`)**:
  - Scaffolded `frontend/` (Vite + React 18 + TypeScript + Zustand + Three.js + Vitest + React Testing Library).
  - Implemented Unified Session Schema TypeScript types (`src/types/session.ts`), REST client (`src/api/client.ts`), and 2-way auto-reconnecting WebSocket Zustand store (`src/store/useSessionStore.ts`) via TDD (Red -> Green).
- **Phase 3 / Task 3.4 (`feat/phase3-fastapi-ws-e2e`)**:
  - Implemented `backend/main.py` FastAPI REST + WebSocket (`/ws/sessions/{session_id}`) server with 2-way Unified Session Schema sync, real-time progress streaming from `core3d_worker`, safe file serving (path-traversal blocked), HTTP `409 Conflict` when `engine_locked=true`, and conditional `frontend/dist` static mount.
  - Added full E2E integration test (`backend/tests/test_api_e2e.py`): create session -> upload 4 views -> missing `top` -> consent Mock AI -> granular regenerate & approve -> real `core3d_worker --mode reconstruct` -> WebSocket progress stages -> valid binary glTF 2.0 `model.glb` & `model.obj` download.
  - Verified **24/24 pytest** tests passing inside `backend-tester` Docker image and verified `uvicorn backend.main:app` live healthcheck inside `runtime` image.
- **Phase 3 / Task 3.3 (`feat/phase3-state-machine`)**:
  - Implemented 6-step `StateMachine` (`backend/state_machine.py`) via TDD (Red -> Green): `INTAKE_ROUTER` -> `COVERAGE_CHECK` -> `WAIT_AI_CONSENT` -> `AI_VIEW_GEN` -> `USER_REVIEW_GATE` -> `CORE_3D_ENGINE` -> `COMPLETED`.
  - Covered all 4 intake modes (`PROMPT`, `SINGLE_IMAGE`, `MULTI_GUIDED` with instant duplicate blocking & `skip_slot`, `MULTI_AUTO` with batch duplicate filtering & `relabel_view`), granular per-view AI approval/regeneration, and strict `engine_locked=true` read-only + AI lock (`SessionLockedError`).
- **Phase 3 / Task 3.2 (`feat/phase3-runner-ai-gateway`)**:
  - Implemented `JobRunner` ABC & `LocalSubprocessRunner` (`backend/job_runner.py`) invoking `/usr/local/bin/core3d_worker` via `asyncio.create_subprocess_exec`, `asyncio.Semaphore(1)` CPU serialization, JSON-lines `stdout` streaming, and safe `SIGTERM` cancellation.
  - Implemented `AIGateway` ABC, `MockAIGateway` (offline Pillow multi-view generator with distinct pHash/ORB features), `OpenAICompatibleGateway`, `ComfyUIGateway`, and strict `EngineLockedError` guard (`backend/ai_gateway.py`).
- **Phase 3 / Task 3.1 (`feat/phase3-storage-sqlite`)**:
  - Added `backend/requirements.txt`, `backend/requirements-dev.txt`, `backend/config.py`, Pydantic v2 Unified Session Schema (`backend/schemas.py`), `StorageAdapter` + `LocalDiskStorage` with path-traversal protection (`backend/storage.py`), and SQLite persistence (`backend/database.py` at `workspace/app.db`).
  - Updated `Dockerfile` with Python backend dependencies in `runtime` (`uvicorn`) and `backend-tester` (`pytest`) stage; updated `.env.example` with `AI_PROVIDER=mock`.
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
