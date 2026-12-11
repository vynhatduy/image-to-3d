#!/usr/bin/env python3
"""End-to-end smoke test for /usr/local/bin/core3d_worker (Phase 1).

Generates synthetic test images, runs `--mode validate` and `--mode tripass`,
and verifies JSON-lines stdout progress streaming, duplicate detection (pHash + ORB),
canonical coverage checking, and 512x512 Tri-Pass Grid intermediate outputs.
"""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

WORKER_BIN = os.environ.get("CORE3D_WORKER_BIN", "/usr/local/bin/core3d_worker")


def make_synthetic_scene(seed: int, size: int = 320) -> np.ndarray:
    rng = np.random.default_rng(seed * 1337 + 42)
    y, x = np.mgrid[0:size, 0:size]
    angle = (seed % 6) * 0.55
    v = 0.5 + 0.5 * np.sin((x * math.cos(angle) + y * math.sin(angle)) * 0.04 + seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :, 0] = np.clip(30 + 90 * v, 0, 255).astype(np.uint8)
    img[:, :, 1] = np.clip(30 + 90 * (1.0 - v), 0, 255).astype(np.uint8)
    img[:, :, 2] = np.clip(40 + 80 * (v if seed % 3 == 0 else (1.0 - v)), 0, 255).astype(np.uint8)

    for i in range(40):
        x1 = int(rng.integers(16, size - 50))
        y1 = int(rng.integers(16, size - 50))
        w = int(rng.integers(14, 44))
        h = int(rng.integers(14, 44))
        color = tuple(int(c) for c in rng.integers(0, 256, size=3))
        if i % 3 == 0:
            cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), color, -1)
            cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), (255, 255, 255), 1)
        elif i % 3 == 1:
            pts = np.array([[x1, y1], [x1 + w, y1 + h // 2], [x1 + w // 3, y1 + h]], dtype=np.int32)
            cv2.fillConvexPoly(img, pts, color)
        else:
            cv2.circle(img, (x1 + w // 2, y1 + h // 2), max(5, w // 3), color, -1)
            cv2.line(img, (x1, y1), (x1 + w, y1 + h), (10, 10, 10), 2)
    return img


def run_worker(args: list[str]) -> tuple[int, list[dict], str]:
    proc = subprocess.run(
        [WORKER_BIN, *args],
        capture_output=True,
        text=True,
        check=False,
    )
    events = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        events.append(json.loads(line))
    return proc.returncode, events, proc.stderr


def test_help() -> None:
    proc = subprocess.run([WORKER_BIN, "--help"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"--help failed: {proc.returncode}"
    assert "--mode" in proc.stdout and "--config" in proc.stdout, (
        f"--help output missing flags: {proc.stdout!r}"
    )
    print("[PASS] --help CLI usage")


def test_validate_mode(work_dir: Path) -> None:
    inputs_dir = work_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    front = make_synthetic_scene(101)
    right = make_synthetic_scene(202)
    back = make_synthetic_scene(303)
    left = make_synthetic_scene(404)

    # Tier 1 duplicate (identical copy of front)
    dup_phash = front.copy()

    # Tier 2 duplicate (rotated 25 deg copy of right -> different pHash, high ORB match)
    rot_m = cv2.getRotationMatrix2D((right.shape[1] / 2.0, right.shape[0] / 2.0), 25.0, 0.95)
    dup_orb = cv2.warpAffine(right, rot_m, (right.shape[1], right.shape[0]), borderMode=cv2.BORDER_REFLECT)

    files = {
        "front": inputs_dir / "front.png",
        "right": inputs_dir / "right.png",
        "back": inputs_dir / "back.png",
        "left": inputs_dir / "left.png",
        "front_dup": inputs_dir / "front_dup.png",
        "right_rot": inputs_dir / "right_rot.png",
    }
    cv2.imwrite(str(files["front"]), front)
    cv2.imwrite(str(files["right"]), right)
    cv2.imwrite(str(files["back"]), back)
    cv2.imwrite(str(files["left"]), left)
    cv2.imwrite(str(files["front_dup"]), dup_phash)
    cv2.imwrite(str(files["right_rot"]), dup_orb)

    cfg_path = work_dir / "validate_cfg.json"
    cfg = {
        "views": [
            {"view_name": name, "file_path": str(path)}
            for name, path in files.items()
        ]
    }
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    rc, events, stderr = run_worker(["--mode", "validate", "--config", str(cfg_path)])
    assert rc == 0, f"validate exited {rc}, stderr={stderr}"

    progress_stages = {e["stage"] for e in events if e.get("type") == "progress"}
    assert {"VALIDATE_PHASH", "VALIDATE_ORB", "VALIDATE_COVERAGE"}.issubset(progress_stages), (
        f"Missing progress stages: {progress_stages}"
    )

    results = [e for e in events if e.get("type") == "result"]
    assert len(results) == 1, f"Expected 1 result event, got {len(results)}"
    res = results[0]
    assert res["status"] == "ok" and res["mode"] == "validate"

    data = res["data"]
    assert data["passed"] is False
    assert data["has_duplicates"] is True
    assert data["missing_core_views"] == ["top"], f"Unexpected missing views: {data['missing_core_views']}"

    tiers = {p["tier"] for p in data["duplicate_pairs"]}
    assert "PHASH" in tiers and "ORB" in tiers, f"Expected PHASH & ORB duplicates, got {data['duplicate_pairs']}"
    print("[PASS] --mode validate JSON-lines:", json.dumps(data))


def test_tripass_mode(work_dir: Path) -> None:
    inputs_dir = work_dir / "inputs"
    inter_dir = work_dir / "intermediate"

    cfg_path = work_dir / "tripass_cfg.json"
    cfg = {
        "grid_size": 512,
        "intermediate_dir": str(inter_dir),
        "views": [
            {"view_name": "front", "file_path": str(inputs_dir / "front.png")},
            {"view_name": "right", "file_path": str(inputs_dir / "right.png")},
        ],
    }
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    rc, events, stderr = run_worker(["--mode", "tripass", "--config", str(cfg_path)])
    assert rc == 0, f"tripass exited {rc}, stderr={stderr}"

    progress_stages = {e["stage"] for e in events if e.get("type") == "progress"}
    assert {"PASS_RGB", "PASS_NEG", "PASS_GRAY", "FUSION"}.issubset(progress_stages), (
        f"Missing tripass stages: {progress_stages}"
    )

    results = [e for e in events if e.get("type") == "result"]
    assert len(results) == 1
    res = results[0]
    assert res["status"] == "ok" and res["mode"] == "tripass"

    view_results = res["data"]["results"]
    assert len(view_results) == 2
    for vr in view_results:
        assert vr["success"] is True
        assert vr["grid_width"] == 512 and vr["grid_height"] == 512
        assert len(vr["intermediate_files"]) == 4
        for fp in vr["intermediate_files"]:
            img = cv2.imread(fp, cv2.IMREAD_UNCHANGED)
            assert img is not None, f"Failed to read intermediate image: {fp}"
            assert img.shape[:2] == (512, 512), f"Expected 512x512, got {img.shape}"
    print("[PASS] --mode tripass JSON-lines:", json.dumps(res["data"]))


def main() -> int:
    work_dir = Path(tempfile.mkdtemp(prefix="core3d_e2e_"))
    try:
        test_help()
        test_validate_mode(work_dir)
        test_tripass_mode(work_dir)
        print("ALL E2E SMOKE TESTS PASSED!")
        return 0
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
