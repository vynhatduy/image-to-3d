"""TDD tests for Task 3.2: JobRunner (real core3d_worker + SIGTERM + Semaphore) & AIGateway."""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path
import stat
import sys
from PIL import Image
import pytest

from backend.ai_gateway import (
    AIGateway,
    ComfyUIGateway,
    EngineLockedError,
    MockAIGateway,
    OpenAICompatibleGateway,
    create_ai_gateway,
)
from backend.config import Settings
from backend.job_runner import JobRunner, LocalSubprocessRunner
from backend.schemas import CORE_CANONICAL_VIEWS


@pytest.mark.asyncio
async def test_mock_ai_gateway_generates_distinct_valid_pngs() -> None:
    gw: AIGateway = MockAIGateway()
    front_bytes = await gw.generate_view(prompt="ceramic vase", view_name="front", seed=1)
    top_bytes = await gw.generate_view(prompt="ceramic vase", view_name="top", seed=1)
    front_regen = await gw.generate_view(prompt="ceramic vase", view_name="front", seed=2)

    img_front = Image.open(BytesIO(front_bytes))
    img_top = Image.open(BytesIO(top_bytes))
    assert img_front.size == (512, 512)
    assert img_top.size == (512, 512)
    assert front_bytes != top_bytes
    assert front_bytes != front_regen


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gateway",
    [
        MockAIGateway(),
        OpenAICompatibleGateway(api_key="dummy", base_url="http://localhost:9999"),
        ComfyUIGateway(base_url="http://localhost:8188"),
    ],
)
async def test_ai_gateway_blocks_when_engine_locked(gateway: AIGateway) -> None:
    with pytest.raises(EngineLockedError):
        await gateway.generate_view(
            prompt="should fail",
            view_name="top",
            engine_locked=True,
        )


def test_create_ai_gateway_factory() -> None:
    assert isinstance(create_ai_gateway(Settings(ai_provider="mock")), MockAIGateway)
    assert isinstance(
        create_ai_gateway(Settings(ai_provider="openai_compatible", ai_api_key="k", ai_base_url="http://x")),
        OpenAICompatibleGateway,
    )
    assert isinstance(
        create_ai_gateway(Settings(ai_provider="comfyui", ai_base_url="http://x")),
        ComfyUIGateway,
    )


@pytest.mark.asyncio
async def test_local_subprocess_runner_real_validate_pass_and_duplicate(tmp_path: Path) -> None:
    worker_bin = Path("/usr/local/bin/core3d_worker")
    assert worker_bin.is_file(), "core3d_worker binary must exist in container"

    runner: JobRunner = LocalSubprocessRunner(worker_bin=worker_bin, work_dir=tmp_path)
    gw = MockAIGateway()

    views_cfg = []
    for vname in CORE_CANONICAL_VIEWS:
        p = tmp_path / f"{vname}.png"
        p.write_bytes(await gw.generate_view(prompt="robot toy", view_name=vname, seed=10))
        views_cfg.append({"view_name": vname, "file_path": str(p)})

    stages: list[str] = []

    async def on_progress(stage: str, progress: int, message: str) -> None:
        stages.append(stage)

    res = await runner.run_validate("sess-val-1", {"views": views_cfg}, progress_cb=on_progress)
    assert res["status"] == "ok"
    assert res["data"]["passed"] is True
    assert res["data"]["has_duplicates"] is False
    assert res["data"]["missing_core_views"] == []
    assert "VALIDATE_DONE" in stages

    # Now duplicate front into right -> must flag duplicate
    dup_cfg = [
        {"view_name": "front", "file_path": views_cfg[0]["file_path"]},
        {"view_name": "right", "file_path": views_cfg[0]["file_path"]},
    ]
    dup_res = await runner.run_validate("sess-val-2", {"views": dup_cfg})
    assert dup_res["status"] == "ok"
    assert dup_res["data"]["has_duplicates"] is True
    assert dup_res["data"]["passed"] is False


@pytest.mark.asyncio
async def test_local_subprocess_runner_sigterm_cancellation(tmp_path: Path) -> None:
    fake_worker = tmp_path / "slow_worker.py"
    fake_worker.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import json, signal, sys, time",
                "cancelled = False",
                "def handler(sig, frame):",
                "    global cancelled",
                "    cancelled = True",
                "signal.signal(signal.SIGTERM, handler)",
                'print(json.dumps({"type": "progress", "stage": "PREPROCESS", "progress": 10, "message": "working"}), flush=True)',
                "for _ in range(100):",
                "    if cancelled:",
                '        print(json.dumps({"type": "result", "status": "cancelled", "mode": "reconstruct"}), flush=True)',
                "        sys.exit(143)",
                "    time.sleep(0.05)",
                'print(json.dumps({"type": "result", "status": "ok", "mode": "reconstruct", "data": {}}), flush=True)',
            ]
        ),
        encoding="utf-8",
    )
    fake_worker.chmod(fake_worker.stat().st_mode | stat.S_IEXEC)

    runner = LocalSubprocessRunner(worker_bin=fake_worker, work_dir=tmp_path)
    started = asyncio.Event()

    async def on_progress(stage: str, progress: int, message: str) -> None:
        started.set()

    task = asyncio.create_task(
        runner.run_reconstruct("sess-cancel", {"views": []}, progress_cb=on_progress)
    )
    await asyncio.wait_for(started.wait(), timeout=3.0)
    cancelled_ok = await runner.cancel_job("sess-cancel")
    assert cancelled_ok is True

    result = await asyncio.wait_for(task, timeout=5.0)
    assert result["status"] == "cancelled"


@pytest.mark.asyncio
async def test_local_subprocess_runner_serializes_reconstruct_with_semaphore(tmp_path: Path) -> None:
    fake_worker = tmp_path / "timed_worker.py"
    fake_worker.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import json, sys, time",
                'print(json.dumps({"type": "progress", "stage": "START", "progress": 10, "message": "s"}), flush=True)',
                "time.sleep(0.25)",
                'print(json.dumps({"type": "result", "status": "ok", "mode": "reconstruct", "data": {"ts": time.monotonic()}}), flush=True)',
            ]
        ),
        encoding="utf-8",
    )
    fake_worker.chmod(fake_worker.stat().st_mode | stat.S_IEXEC)

    runner = LocalSubprocessRunner(worker_bin=fake_worker, work_dir=tmp_path)
    events: list[tuple[str, str]] = []

    async def run_one(sid: str) -> dict:
        async def cb(stage: str, progress: int, msg: str) -> None:
            events.append((sid, stage))

        res = await runner.run_reconstruct(sid, {"views": []}, progress_cb=cb)
        events.append((sid, "END"))
        return res

    await asyncio.gather(run_one("job-a"), run_one("job-b"))
    # Because Semaphore(1) serializes jobs, first job's END must occur before second job's START
    first_sid = events[0][0]
    first_end_idx = events.index((first_sid, "END"))
    second_sid = "job-b" if first_sid == "job-a" else "job-a"
    second_start_idx = events.index((second_sid, "START"))
    assert first_end_idx < second_start_idx
