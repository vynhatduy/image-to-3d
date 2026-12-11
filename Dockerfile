# ==============================================================================
# Multi-stage Dockerfile for Local-First 2D-to-3D Reconstructor (CPU-Only First)
# Stage 1: frontend-builder - Node 20 build React + Vite SPA -> frontend/dist
# Stage 2: frontend-tester  - Run Vitest unit & component tests
# Stage 3: cpp-builder      - Pre-built ONNX Runtime + tinygltf + C++20 Core
# Stage 4: cpp-tester       - Run GoogleTest (CTest) & Python E2E smoke tests
# Stage 5: runtime          - Single-container runtime on port 8000 (SPA + API + C++)
# Stage 6: backend-tester   - Run Pytest unit & E2E integration tests
# ==============================================================================

FROM node:20-slim AS frontend-builder

WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM frontend-builder AS frontend-tester
CMD ["npm", "test"]

FROM ubuntu:24.04 AS cpp-builder

ENV DEBIAN_FRONTEND=noninteractive
ENV OMP_NUM_THREADS=4
ARG ONNXRUNTIME_VERSION=1.20.1
ARG TINYGLTF_VERSION=v2.9.3

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ninja-build \
    pkg-config \
    curl \
    ca-certificates \
    libopencv-dev \
    libeigen3-dev \
    nlohmann-json3-dev \
    libgtest-dev \
    libomp-dev \
    python3 \
    python3-numpy \
    python3-opencv \
    && rm -rf /var/lib/apt/lists/*

# Install pre-built ONNX Runtime C++ (Linux x86_64 CPU) — NO source build!
RUN curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}.tgz" \
        -o /tmp/onnxruntime.tgz \
    && mkdir -p /usr/local/onnxruntime \
    && tar -xzf /tmp/onnxruntime.tgz --strip-components=1 -C /usr/local/onnxruntime \
    && rm -f /tmp/onnxruntime.tgz \
    && cp -a /usr/local/onnxruntime/lib/libonnxruntime.so* /usr/local/lib/ \
    && ldconfig

# Install header-only tinygltf for binary glTF 2.0 (.glb) export
RUN curl -fsSL "https://raw.githubusercontent.com/syoyo/tinygltf/${TINYGLTF_VERSION}/tiny_gltf.h" \
        -o /usr/local/include/tiny_gltf.h

WORKDIR /src
COPY core_cpp/ /src/core_cpp/

RUN cmake -S /src/core_cpp -B /build/core_cpp \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_TESTING=ON \
        -DONNXRUNTIME_ROOT=/usr/local/onnxruntime \
    && cmake --build /build/core_cpp --parallel \
    && cmake --install /build/core_cpp --prefix /usr/local

# ------------------------------------------------------------------------------
# Stage 2: Test runner (CTest + E2E smoke tests)
# ------------------------------------------------------------------------------
FROM cpp-builder AS cpp-tester

WORKDIR /src
ENV OMP_NUM_THREADS=4
CMD ["ctest", "--test-dir", "/build/core_cpp", "--output-on-failure", "-V"]

# ------------------------------------------------------------------------------
# Stage 3: Lightweight Runtime Container (Port 8000)
# ------------------------------------------------------------------------------
FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV OMP_NUM_THREADS=4
ENV WORKSPACE_DIR=/app/workspace
ENV MODELS_DIR=/app/models
ENV CORE3D_WORKER_BIN=/usr/local/bin/core3d_worker

RUN apt-get update && apt-get install -y --no-install-recommends \
    libopencv-core406t64 \
    libopencv-imgproc406t64 \
    libopencv-imgcodecs406t64 \
    libopencv-features2d406t64 \
    libgomp1 \
    python3 \
    python3-pip \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN mkdir -p /app/workspace /app/models

COPY --from=cpp-builder /usr/local/bin/core3d_worker /usr/local/bin/core3d_worker
COPY --from=cpp-builder /usr/local/onnxruntime/lib/libonnxruntime.so* /usr/local/lib/
RUN ldconfig

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip3 install --no-cache-dir --break-system-packages -r /app/backend/requirements.txt

COPY backend/ /app/backend/
COPY --from=frontend-builder /frontend/dist /app/frontend/dist

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ------------------------------------------------------------------------------
# Stage 4: Backend Test Runner (pytest + real core3d_worker binary)
# ------------------------------------------------------------------------------
FROM runtime AS backend-tester

COPY backend/requirements-dev.txt /app/backend/requirements-dev.txt
RUN pip3 install --no-cache-dir --break-system-packages -r /app/backend/requirements-dev.txt

CMD ["pytest", "-v", "/app/backend/tests"]
