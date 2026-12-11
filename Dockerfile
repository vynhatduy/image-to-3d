# ==============================================================================
# Multi-stage Dockerfile for Local-First 2D-to-3D Reconstructor (CPU-Only First)
# Stage 1: cpp-builder  - Compile C++20 Core (/usr/local/bin/core3d_worker) & tests
# Stage 2: cpp-tester   - Run GoogleTest (CTest) & Python E2E smoke tests
# Stage 3: runtime      - Lightweight single-container runtime on port 8000
# (Frontend Node build stage & FastAPI backend will be wired in Phases 3-5)
# ==============================================================================

FROM ubuntu:24.04 AS cpp-builder

ENV DEBIAN_FRONTEND=noninteractive
ENV OMP_NUM_THREADS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ninja-build \
    pkg-config \
    libopencv-dev \
    libeigen3-dev \
    nlohmann-json3-dev \
    libgtest-dev \
    libomp-dev \
    python3 \
    python3-numpy \
    python3-opencv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY core_cpp/ /src/core_cpp/

RUN cmake -S /src/core_cpp -B /build/core_cpp \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_TESTING=ON \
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
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN mkdir -p /app/workspace /app/models

COPY --from=cpp-builder /usr/local/bin/core3d_worker /usr/local/bin/core3d_worker

EXPOSE 8000

CMD ["/usr/local/bin/core3d_worker", "--help"]
