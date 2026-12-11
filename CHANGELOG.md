# Changelog

All notable changes to the **Local-First 2D-to-3D Reconstructor** project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- **Phase 1 / Task 1.1 (`feat/phase1-monorepo-bootstrap`)**:
  - Initialized monorepo directory structure (`core_cpp/`, `backend/`, `frontend/`, `workspace/`, `models/`).
  - Added standard `.gitignore`, `.env.example`, multi-stage `Dockerfile` (CPU-only Ubuntu 24.04 + C++20 + OpenMP), and `docker-compose.yml` (port `8000`, mounted `./workspace` and `./models`).
  - Added `CHANGELOG.md` to track all phased milestones and TDD iterations.
