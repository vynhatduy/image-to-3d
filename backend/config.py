"""Runtime configuration loaded from environment variables (.env)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    omp_num_threads: int = 4
    cpu_grid_size: int = 512
    default_voxel_resolution: int = 112

    workspace_dir: Path = Path("/app/workspace")
    models_dir: Path = Path("/app/models")
    core3d_worker_bin: Path = Path("/usr/local/bin/core3d_worker")
    frontend_dist_dir: Path = Path("/app/frontend/dist")

    ai_provider: str = "mock"
    ai_api_key: str = ""
    ai_base_url: str = ""
    ai_model: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        ai_provider = (
            os.getenv("AI_PROVIDER")
            or os.getenv("AI_GATEWAY_PROVIDER")
            or "mock"
        ).strip().lower()
        ai_api_key = os.getenv("AI_API_KEY") or os.getenv("AI_GATEWAY_API_KEY") or ""
        ai_base_url = os.getenv("AI_BASE_URL") or os.getenv("AI_GATEWAY_BASE_URL") or ""
        ai_model = os.getenv("AI_MODEL") or os.getenv("AI_GATEWAY_MODEL") or ""

        return cls(
            app_host=os.getenv("APP_HOST", "0.0.0.0"),
            app_port=int(os.getenv("APP_PORT", "8000")),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            omp_num_threads=int(os.getenv("OMP_NUM_THREADS", "4")),
            cpu_grid_size=int(os.getenv("CPU_GRID_SIZE", "512")),
            default_voxel_resolution=int(os.getenv("DEFAULT_VOXEL_RESOLUTION", "112")),
            workspace_dir=Path(os.getenv("WORKSPACE_DIR", "/app/workspace")),
            models_dir=Path(os.getenv("MODELS_DIR", "/app/models")),
            core3d_worker_bin=Path(os.getenv("CORE3D_WORKER_BIN", "/usr/local/bin/core3d_worker")),
            frontend_dist_dir=Path(os.getenv("FRONTEND_DIST_DIR", "/app/frontend/dist")),
            ai_provider=ai_provider,
            ai_api_key=ai_api_key,
            ai_base_url=ai_base_url,
            ai_model=ai_model,
        )
