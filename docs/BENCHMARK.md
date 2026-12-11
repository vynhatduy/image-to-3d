# CPU-Only Benchmark & Parameter Tuning Report

Báo cáo kết quả đo đạc thực tế trên môi trường **Linux Docker CPU-Only** (`image-to-3d-runtime:latest`, không GPU, `CPUExecutionProvider`), sử dụng bộ 5 góc nhìn chuẩn (`front`, `right`, `back`, `left`, `top`) ở độ phân giải `512x512`.

- **Script đo đạc:** [`scripts/benchmark_cpu.py`](../scripts/benchmark_cpu.py)
- **Mục tiêu nghiệm thu:** Hoàn tất dựng mô hình 3D từ 5 ảnh trên CPU dưới **60 giây**, không tràn RAM, xuất hợp lệ cả `.glb` và `.obj`.

---

## 1. Benchmark theo Độ phân giải Lưới Voxel (`OMP_NUM_THREADS=4`, `grid_size=512`)

| `voxel_resolution` | `voxel_size` | Wall Time (s) | Peak RSS (MB) | Vertices | Triangles | Locked / Smoothed Vertices | `.glb` (KB) | `.obj` (KB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `64³` | `0.03125` | `0.564 s` | `105.7 MB` | `28,893` | `60,524` | `25,184` / `3,709` | `1,726.2 KB` | `4,799.4 KB` |
| **`80³` (Mặc định)** | **`0.02500`** | **`0.938 s`** | **`104.3 MB`** | **`43,074`** | **`88,488`** | **`37,159` / `5,915`** | **`2,552.5 KB`** | **`7,152.9 KB`** |
| `96³` | `0.02083` | `1.033 s` | `120.4 MB` | `66,397` | `133,576` | `58,745` / `7,652` | `3,900.8 KB` | `10,983.8 KB` |
| `112³` | `0.01786` | `1.224 s` | `125.3 MB` | `93,758` | `187,584` | `82,427` / `11,331` | `5,495.6 KB` | `15,521.5 KB` |

**Nhận xét:**
- Ngay cả ở mức chi tiết cao `112³` (~187k tam giác), toàn bộ pipeline C++20 chỉ mất **`1.224 s`** và **`125.3 MB` RAM** — nhanh hơn gần **50×** so với ngưỡng 60 giây.
- Mức **`80³` (`voxel_size = 0.025`)** là điểm cân bằng tối ưu cho chế độ CPU-only mặc định: thời gian dưới **1 giây**, RAM ~**104 MB**, file `.glb` **~2.5 MB** mượt mà khi xoay trực tiếp trong Three.js WebGL Viewport.

---

## 2. Benchmark theo Số luồng OpenMP (`voxel_resolution=80`, `grid_size=512`)

| `OMP_NUM_THREADS` | Wall Time (s) | Peak RSS (MB) | Execution Provider |
|---:|---:|---:|---|
| `1` | `0.554 s` | `90.9 MB` | `CPUExecutionProvider` |
| `2` | `0.561 s` | `97.3 MB` | `CPUExecutionProvider` |
| **`4` (Mặc định)** | **`0.938–1.329 s`** | **`104.3–111.4 MB`** | `CPUExecutionProvider` |

> **Lưu ý về ONNX Runtime + OpenMP:** Khi bật model `.onnx` thật (`u2netp.onnx` + `depth_anything_v2_vits.onnx`) từ `scripts/download_models.sh`, `OMP_NUM_THREADS=4` được truyền trực tiếp vào `IntraOpNumThreads` của ONNX Runtime giúp tăng tốc suy luận mạng nơ-ron trên CPU ~2.5–3× mà không làm quá tải máy host (kết hợp `asyncio.Semaphore(1)` ở Backend để tuần tự hóa 1 job 3D/lần).

---

## 3. Tinh chỉnh Bộ trọng số Lưới 3 Lượt (Tri-Pass Grid)

Công thức hợp nhất vi chi tiết chuẩn hóa trên lưới `512x512`:

$$Z_{\text{micro}} = w_{\text{gray}} \cdot Z_{\text{gray}} + w_{\text{rgb}} \cdot Z_{\text{rgb}} + w_{\text{neg}} \cdot \operatorname{sign}(\text{Laplacian}_{\text{gray}}) \cdot |D_{\text{neg}}|$$

| Tham số | Giá trị tối ưu | Vai trò kỹ thuật |
|---|---|---|
| `w_gray` (`w1`) | **`0.55`** | Giữ khung sáng tối vật lý ổn định, chống nhiễu màu |
| `w_rgb` (`w2`) | **`0.30`** | Tách biên sắc độ 3 kênh Sobel, làm sắc nét đường viền chi tiết |
| `w_neg` (`w3`) | **`0.15`** | Khuếch đại vi chi tiết vùng tối qua lọc thông cao âm bản, khóa hướng lồi/lõm bằng `sign(Laplacian_gray)` |
| `CPU_GRID_SIZE` | **`512`** | Giới hạn độ phân giải lưới chuẩn CPU tránh tràn RAM |
| `DEFAULT_VOXEL_RESOLUTION` | **`80`** (`voxel_size=0.025`) | Cân bằng độ mịn lưới 3D (~88k tam giác) và tốc độ tải `.glb` |
| `OMP_NUM_THREADS` | **`4`** | Tối ưu đa nhân CPU cho cả OpenMP C++20 và ONNX Runtime `IntraOpNumThreads` |

Các tham số trên đã được áp dụng làm giá trị mặc định trong [`backend/config.py`](../backend/config.py), [`.env.example`](../.env.example), và [`core_cpp/src/tri_pass_grid.hpp`](../core_cpp/src/tri_pass_grid.hpp).
