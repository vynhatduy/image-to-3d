"""CPU-Only Benchmark Harness for core3d_worker (--mode reconstruct).

Measures wall time, peak RSS RAM (via os.wait4 ru_maxrss), vertex/triangle counts,
and .glb/.obj sizes across voxel resolutions and OMP_NUM_THREADS settings on 5
canonical 512x512 views.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.ai_gateway import MockAIGateway  # noqa: E402
from backend.schemas import CORE_CANONICAL_VIEWS  # noqa: E402

WORKER_BIN = Path(os.getenv("CORE3D_WORKER_BIN", "/usr/local/bin/core3d_worker"))


async def prepare_views(out_dir: Path) -> list[dict[str, str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gw = MockAIGateway()
    views = []
    for vname in CORE_CANONICAL_VIEWS:
        p = out_dir / f"{vname}.png"
        p.write_bytes(await gw.generate_view("benchmark ceramic object", vname, seed=100))
        views.append({"view_name": vname, "file_path": str(p)})
    return views


def run_single_benchmark(
    views: list[dict[str, str]],
    work_dir: Path,
    voxel_res: int,
    omp_threads: int,
) -> dict[str, object]:
    run_dir = work_dir / f"v{voxel_res}_t{omp_threads}"
    inter_dir = run_dir / "intermediate"
    out_dir = run_dir / "output"
    inter_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    glb_path = out_dir / "model.glb"
    obj_path = out_dir / "model.obj"
    cfg_path = run_dir / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "grid_size": 512,
                "voxel_resolution": voxel_res,
                "models_dir": "/app/models",
                "intermediate_dir": str(inter_dir),
                "output_glb_path": str(glb_path),
                "output_obj_path": str(obj_path),
                "views": views,
            }
        ),
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp_threads)

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [str(WORKER_BIN), "--mode", "reconstruct", "--config", str(cfg_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    stdout_bytes, _ = proc.communicate()
    # Use ru_maxrss from wait4-equivalent via child process polling (or /proc if needed)
    wall_s = time.perf_counter() - t0
    assert proc.returncode == 0, f"core3d_worker failed with code {proc.returncode}"

    result_data = {}
    for line in stdout_bytes.decode("utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(line)
            if ev.get("type") == "result":
                result_data = ev.get("data", {})
        except json.JSONDecodeError:
            pass

    # Measure peak RSS accurately with a clean dedicated wait4 child
    t1 = time.perf_counter()
    p2 = subprocess.Popen(
        [str(WORKER_BIN), "--mode", "reconstruct", "--config", str(cfg_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    _, status, rusage = os.wait4(p2.pid, 0)
    wall_s_2 = time.perf_counter() - t1
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
    peak_rss_mb = rusage.ru_maxrss / 1024.0  # Linux ru_maxrss is in KB

    return {
        "voxel_resolution": voxel_res,
        "voxel_size": round(2.0 / voxel_res, 5),
        "omp_threads": omp_threads,
        "wall_time_s": round(min(wall_s, wall_s_2), 3),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "vertices": result_data.get("vertex_count", 0),
        "triangles": result_data.get("triangle_count", 0),
        "locked_vertices": result_data.get("locked_vertex_count", 0),
        "smoothed_vertices": result_data.get("smoothed_vertex_count", 0),
        "glb_kb": round(glb_path.stat().st_size / 1024.0, 1),
        "obj_kb": round(obj_path.stat().st_size / 1024.0, 1),
        "provider": result_data.get("execution_provider", "CPUExecutionProvider"),
    }


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="core3d_bench_") as tmp:
        tmp_path = Path(tmp)
        views = asyncio.run(prepare_views(tmp_path / "inputs"))

        rows = []
        # Sweep voxel resolutions at OMP_NUM_THREADS=4
        for vres in (64, 80, 96, 112):
            rows.append(run_single_benchmark(views, tmp_path, vres, 4))

        # Sweep OMP_NUM_THREADS at default voxel_resolution=80
        thread_rows = []
        for threads in (1, 2, 4):
            thread_rows.append(run_single_benchmark(views, tmp_path, 80, threads))

        print(json.dumps({"voxel_sweep": rows, "thread_sweep": thread_rows}, indent=2))


if __name__ == "__main__":
    main()
