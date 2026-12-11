# Changelog

All notable changes to the **Local-First 2D-to-3D Reconstructor** project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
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
