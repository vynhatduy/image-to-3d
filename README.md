# Local-First 2D-to-3D Reconstructor (`v1.0.0`)

Hệ thống dựng mô hình 3D (`.glb` / `.obj`) từ ảnh đa góc nhìn hoặc Prompt, thiết kế theo triết lý **Local-First, CPU-Only First & Single Docker Container** trên cổng `8000`, với toàn bộ lõi xử lý ảnh & dựng lưới 3D viết bằng **C++20 + OpenMP** cô lập hoàn toàn khỏi AI tạo sinh.

---

## 1. Kiến trúc tổng quan

```text
Browser (Split-Screen: 68% Visual Canvas & Three.js 3D | 32% AI Chat)
   │  HTTP REST + WebSocket /ws/sessions/{id} (Unified Session Schema)
   ▼
Single Docker Container (Port 8000)
├── FastAPI Backend (backend/)
│   ├── 6-Step State Machine: INTAKE_ROUTER -> COVERAGE_CHECK -> WAIT_AI_CONSENT
│   │                         -> AI_VIEW_GEN -> USER_REVIEW_GATE -> CORE_3D_ENGINE -> COMPLETED
│   ├── StorageAdapter (LocalDiskStorage -> ./workspace/sessions/<id>/...) + SQLite (app.db)
│   ├── AIGateway (mock | openai_compatible | comfyui) — KHÓA CỨNG khi engine_locked = true
│   └── JobRunner (LocalSubprocessRunner, asyncio.Semaphore(1), JSON-lines, SIGTERM)
│          │
│          ▼ asyncio.create_subprocess_exec
└── Isolated Core C++20 Worker (/usr/local/bin/core3d_worker)
    ├── Validator: Tier 1 pHash 64-bit DCT (<= 6) + Tier 2 ORB/BFMatcher (> 0.35)
    ├── Preprocess: ONNX Runtime (CUDA -> CPUExecutionProvider) BG Removal + BBox Align
    ├── Tri-Pass Grid (512x512 OpenMP): 0.55*Z_gray + 0.30*Z_rgb + 0.15*sign(Laplacian)*|D_neg|
    ├── Visual Hull: 3D Voxel Ray-Carving (80³ mặc định) khóa chuẩn kích thước (X, Y, Z)
    └── Mesh Fusion: TSDF + Surface Nets + Selective Laplacian Smoothing + tinygltf (.glb / .obj)
```

---

## 2. Khởi chạy nhanh bằng 1 lệnh Docker

```bash
# 1. (Tùy chọn) Tạo file .env từ mẫu
cp .env.example .env

# 2. (Tùy chọn) Tải model .onnx lượng tử hóa/nhẹ vào ./models/ (mount volume, không build vào image)
bash scripts/download_models.sh

# 3. Build và chạy toàn bộ hệ thống (Frontend + Backend + Core C++20) trên cổng 8000
docker compose up --build -d

# 4. Kiểm tra trạng thái healthy
docker compose ps
curl http://localhost:8000/api/health
```

Mở trình duyệt tại: **`http://localhost:8000`**

Dừng hệ thống:
```bash
docker compose down
```

---

## 3. Cấu hình `.env` & Cổng AI (`AIGateway`)

Hệ thống chạy **100% offline ngay lập tức** với `AI_PROVIDER=mock`. Khi cần kết nối dịch vụ sinh ảnh ngoài cho bước tạo bù góc thiếu (`WAIT_AI_CONSENT`), cấu hình `.env`:

| Biến môi trường | Mặc định | Mô tả |
|---|---|---|
| `APP_PORT` | `8000` | Cổng phục vụ SPA + REST + WebSocket |
| `OMP_NUM_THREADS` | `4` | Số luồng OpenMP C++20 & ONNX `IntraOpNumThreads` |
| `CPU_GRID_SIZE` | `512` | Độ phân giải lưới chuẩn CPU |
| `DEFAULT_VOXEL_RESOLUTION` | `80` | Độ phân giải lưới voxel Visual Hull (`80³`, `voxel_size=0.025`) |
| `AI_PROVIDER` | `mock` | `mock` \| `openai_compatible` \| `comfyui` |
| `AI_API_KEY` | *(trống)* | API key cho `openai_compatible` hoặc `comfyui` |
| `AI_BASE_URL` | *(trống)* | Base URL endpoint (ví dụ `https://api.openai.com/v1` hoặc `http://host.docker.internal:8188`) |
| `AI_MODEL` | *(trống)* | Tên model (ví dụ `gpt-image-1`) |

> **Cam kết kiến trúc:** Khi người dùng bắt đầu dựng 3D (`CORE_3D_ENGINE`), cờ `engine_locked = true` được khóa cứng ở cả SQLite, State Machine, API (`409 Conflict`) và `AIGateway` (`EngineLockedError`).

---

## 4. Nạp Model `.onnx` thật (CPU-Only Friendly)

Thư mục `./models/` được mount trực tiếp vào `/app/models` (không bao giờ copy vào Docker image):

```bash
bash scripts/download_models.sh
```

Script tự động tải:
- `models/u2netp.onnx` (~4.7 MB) — tách nền nhanh trên CPU
- `models/depth_anything_v2_vits.onnx` — ước lượng chiều sâu $Z_{\text{macro}}$ trên CPU

Nếu chưa tải model, `core3d_worker` tự động dùng cơ chế fallback CPU thuần túy để vẫn hoạt động mượt mà offline.

---

## 5. Chạy toàn bộ Bộ Kiểm thử & Benchmark CPU

### A. Core C++20 Unit Tests (22 GoogleTest via CTest)
```bash
docker build --target cpp-tester -t image-to-3d-test:latest .
docker run --rm image-to-3d-test:latest
```

### B. Backend FastAPI & State Machine Tests (25 Pytest)
```bash
docker build --target backend-tester -t image-to-3d-backend-test:latest .
docker run --rm image-to-3d-backend-test:latest
```

### C. Frontend React & Zustand Tests (12 Vitest)
```bash
docker build --target frontend-tester -t image-to-3d-frontend-test:latest .
docker run --rm image-to-3d-frontend-test:latest
```

### D. Live Full-Stack 1-Container E2E Suite
```bash
docker compose up -d
docker exec image-to-3d-reconstructor python3 /app/tests/e2e_container_suite.py
```

### E. Benchmark CPU-Only
Xem kết quả đo đạc chi tiết (thời gian chạy **`0.938 s`** và **`104.3 MB` RAM** tại `80³` trên CPU-only) trong [`docs/BENCHMARK.md`](docs/BENCHMARK.md), hoặc tự chạy lại:
```bash
docker run --rm -v "$PWD/scripts:/app/scripts:ro" image-to-3d-reconstructor:local python3 /app/scripts/benchmark_cpu.py
```
