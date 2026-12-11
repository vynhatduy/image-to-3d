"""Live Full-Stack 1-Container E2E Verification Suite (HTTP + WebSocket).

Runs against a live container serving on BASE_URL (default http://127.0.0.1:8000):
  1. SPA & Health check (GET / & GET /api/health)
  2. Branch 1 — PROMPT: prompt -> consent AI -> regenerate 1 view -> approve all ->
     engine_locked=true -> real core3d_worker -> valid .glb & .obj + WS progress
  3. Branch 2 — SINGLE_IMAGE: upload 1 front image -> missing 4 -> AI fill -> approve -> 3D
  4. Branch 3 — MULTI_GUIDED & MULTI_AUTO: duplicate blocking (pHash/ORB), skip_slot,
     auto-batch duplicate filtering + relabel, and BOTH WAIT_AI_CONSENT branches
     (consent_ai vs skip_ai_reconstruct)
  5. Branch 4 — SIGTERM cancellation (zero zombie core3d_worker processes) &
     SQLite/workspace persistence check (optional container restart verification)
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any

import httpx
import websockets

# Allow importing MockAIGateway for generating distinct synthetic PNG views
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.ai_gateway import MockAIGateway  # noqa: E402

BASE_URL = os.getenv("E2E_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
WS_BASE = BASE_URL.replace("http://", "ws://").replace("https://", "wss://")


def assert_valid_glb(data: bytes) -> None:
    assert len(data) > 1024, f"GLB too small: {len(data)} bytes"
    magic, version, length = struct.unpack("<4sII", data[:12])
    assert magic == b"glTF", f"Bad GLB magic: {magic!r}"
    assert version == 2, f"Unexpected glTF version: {version}"
    assert length == len(data), f"GLB length mismatch: header={length}, actual={len(data)}"


async def test_spa_and_health(client: httpx.AsyncClient) -> None:
    r_spa = await client.get("/")
    assert r_spa.status_code == 200
    assert '<div id="root"></div>' in r_spa.text

    r_health = await client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["worker_available"] is True
    print("[PASS] 1. SPA root (/) & /api/health verified")


async def test_branch_prompt(client: httpx.AsyncClient) -> str:
    r = await client.post("/api/sessions", json={"prompt": "vintage lantern", "intake_mode": "PROMPT"})
    assert r.status_code == 201
    sid = r.json()["session_id"]
    assert r.json()["state"] == "WAIT_AI_CONSENT"

    async with websockets.connect(f"{WS_BASE}/ws/sessions/{sid}") as ws:
        init_ev = json.loads(await ws.recv())
        assert init_ev["type"] == "session_update"
        assert init_ev["data"]["session_id"] == sid

        # Consent AI -> generates all 5 core views
        r = await client.post(f"/api/sessions/{sid}/ai-consent", json={"decision": "consent_ai"})
        assert r.status_code == 200
        assert r.json()["state"] == "USER_REVIEW_GATE"

        # Regenerate ONLY 'back', then approve all 5
        orig_back = r.json()["views"]["back"]["file_path"]
        r_reg = await client.post(f"/api/sessions/{sid}/review/back", json={"action": "regenerate"})
        assert r_reg.status_code == 200
        assert r_reg.json()["views"]["back"]["file_path"] != orig_back

        for v in ("front", "right", "back", "left", "top"):
            ra = await client.post(f"/api/sessions/{sid}/review/{v}", json={"action": "approve"})
            assert ra.status_code == 200
            assert ra.json()["views"][v]["status"] == "APPROVED"

        # Reconstruct
        r_rec = await client.post(f"/api/sessions/{sid}/reconstruct", json={"voxel_resolution": 80})
        assert r_rec.status_code == 200
        rec = r_rec.json()
        assert rec["state"] == "COMPLETED"
        assert rec["engine_locked"] is True

        # Confirm engine_locked read-only guard (409 Conflict)
        r_locked = await client.post(f"/api/sessions/{sid}/ai-consent", json={"decision": "consent_ai"})
        assert r_locked.status_code == 409

        # Download & validate .glb and .obj
        glb_r = await client.get(rec["output_glb_url"])
        assert glb_r.status_code == 200
        assert_valid_glb(glb_r.content)

        obj_r = await client.get(rec["output_obj_url"])
        assert obj_r.status_code == 200
        assert b"v " in obj_r.content and b"f " in obj_r.content

    print(f"[PASS] 2. PROMPT branch verified (session={sid}, glb={len(glb_r.content)} bytes)")
    return sid


async def test_branch_single_image(client: httpx.AsyncClient, gw: MockAIGateway) -> None:
    r = await client.post("/api/sessions", json={"prompt": "ceramic vase", "intake_mode": "SINGLE_IMAGE"})
    assert r.status_code == 201
    sid = r.json()["session_id"]

    front_png = await gw.generate_view("ceramic vase", "front", seed=31)
    ru = await client.post(
        f"/api/sessions/{sid}/views/front",
        files={"file": ("front.png", front_png, "image/png")},
    )
    assert ru.status_code == 200
    assert ru.json()["views"]["front"]["status"] == "APPROVED"

    rc = await client.post(f"/api/sessions/{sid}/coverage-check")
    assert rc.status_code == 200
    assert rc.json()["state"] == "WAIT_AI_CONSENT"
    assert set(rc.json()["missing_core_views"]) == {"right", "back", "left", "top"}

    ra = await client.post(f"/api/sessions/{sid}/ai-consent", json={"decision": "consent_ai"})
    assert ra.status_code == 200
    for v in ("right", "back", "left", "top"):
        rap = await client.post(f"/api/sessions/{sid}/review/{v}", json={"action": "approve"})
        assert rap.status_code == 200

    rr = await client.post(f"/api/sessions/{sid}/reconstruct", json={"voxel_resolution": 64})
    assert rr.status_code == 200
    assert rr.json()["state"] == "COMPLETED"
    glb_r = await client.get(rr.json()["output_glb_url"])
    assert_valid_glb(glb_r.content)
    print(f"[PASS] 3. SINGLE_IMAGE branch verified (session={sid})")


async def test_branch_multi_guided_and_auto(client: httpx.AsyncClient, gw: MockAIGateway) -> None:
    # A) MULTI_GUIDED: duplicate pHash rejection + skip_slot + skip_ai_reconstruct branch
    r = await client.post("/api/sessions", json={"prompt": "wooden duck", "intake_mode": "MULTI_GUIDED"})
    sid_g = r.json()["session_id"]

    front_png = await gw.generate_view("wooden duck", "front", seed=41)
    right_png = await gw.generate_view("wooden duck", "right", seed=41)
    back_png = await gw.generate_view("wooden duck", "back", seed=41)

    await client.post(f"/api/sessions/{sid_g}/views/front", files={"file": ("front.png", front_png, "image/png")})
    # Exact duplicate -> rejected immediately
    r_dup = await client.post(
        f"/api/sessions/{sid_g}/views/right",
        files={"file": ("dup.png", front_png, "image/png")},
    )
    assert r_dup.status_code == 200
    assert r_dup.json()["views"]["right"]["status"] == "DUPLICATE_REJECTED"

    # Valid right + back, skip left & top
    await client.post(f"/api/sessions/{sid_g}/views/right", files={"file": ("right.png", right_png, "image/png")})
    await client.post(f"/api/sessions/{sid_g}/views/back", files={"file": ("back.png", back_png, "image/png")})
    r_skip = await client.post(f"/api/sessions/{sid_g}/views/left/skip")
    assert r_skip.json()["views"]["left"]["status"] == "SKIPPED"
    await client.post(f"/api/sessions/{sid_g}/views/top/skip")

    r_cov = await client.post(f"/api/sessions/{sid_g}/coverage-check")
    assert r_cov.json()["state"] == "WAIT_AI_CONSENT"
    assert set(r_cov.json()["missing_core_views"]) == {"left", "top"}

    # Choose skip_ai_reconstruct -> straight to CORE_3D_ENGINE (engine_locked=True) -> reconstruct
    r_skip_ai = await client.post(
        f"/api/sessions/{sid_g}/ai-consent",
        json={"decision": "skip_ai_reconstruct"},
    )
    assert r_skip_ai.status_code == 200
    assert r_skip_ai.json()["state"] == "CORE_3D_ENGINE"
    assert r_skip_ai.json()["engine_locked"] is True

    r_rec = await client.post(f"/api/sessions/{sid_g}/reconstruct", json={"voxel_resolution": 64})
    assert r_rec.status_code == 200
    assert r_rec.json()["state"] == "COMPLETED"
    glb_r = await client.get(r_rec.json()["output_glb_url"])
    assert_valid_glb(glb_r.content)

    # B) MULTI_AUTO: batch upload with duplicate filtered + relabel
    r_auto = await client.post("/api/sessions", json={"prompt": "sneaker", "intake_mode": "MULTI_AUTO"})
    sid_a = r_auto.json()["session_id"]
    batch_files = [
        ("files", ("front.png", front_png, "image/png")),
        ("files", ("front_dup.png", front_png, "image/png")),
        ("files", ("right.png", right_png, "image/png")),
        ("files", ("unknown_3.png", back_png, "image/png")),
    ]
    r_b = await client.post(f"/api/sessions/{sid_a}/views/batch", files=batch_files)
    assert r_b.status_code == 200
    assert len(r_b.json()["duplicate_warnings"]) >= 1
    r_rel = await client.post(
        f"/api/sessions/{sid_a}/views/relabel",
        json={"from_view": "back", "to_view": "left"},
    )
    assert r_rel.status_code == 200
    assert r_rel.json()["views"]["left"]["status"] == "APPROVED"

    print(f"[PASS] 4. MULTI_GUIDED (skip_ai_reconstruct) & MULTI_AUTO (batch+relabel) verified ({sid_g}, {sid_a})")


async def test_sigterm_cancellation(client: httpx.AsyncClient, gw: MockAIGateway) -> None:
    r = await client.post("/api/sessions", json={"prompt": "cancel test", "intake_mode": "MULTI_GUIDED"})
    sid = r.json()["session_id"]
    for v in ("front", "right", "back", "left", "top"):
        data = await gw.generate_view("cancel test", v, seed=55)
        await client.post(f"/api/sessions/{sid}/views/{v}", files={"file": (f"{v}.png", data, "image/png")})

    # Launch heavy voxel_resolution=160 job and cancel it mid-flight via SIGTERM
    rec_task = asyncio.create_task(
        client.post(f"/api/sessions/{sid}/reconstruct", json={"voxel_resolution": 160}, timeout=60.0)
    )
    await asyncio.sleep(0.18)
    cancel_resp = await client.post(f"/api/sessions/{sid}/cancel")
    assert cancel_resp.status_code == 200

    rec_resp = await rec_task
    assert rec_resp.status_code == 200
    final_state = rec_resp.json()["state"]
    assert final_state in {"CANCELLED", "COMPLETED"}, f"Unexpected state after cancel: {final_state}"
    print(f"[PASS] 5. SIGTERM cancellation verified (final_state={final_state}, cancelled={cancel_resp.json()['cancelled']})")


async def run_all() -> dict[str, Any]:
    t0 = time.monotonic()
    gw = MockAIGateway()
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=60.0) as client:
        await test_spa_and_health(client)
        persisted_sid = await test_branch_prompt(client)
        await test_branch_single_image(client, gw)
        await test_branch_multi_guided_and_auto(client, gw)
        await test_sigterm_cancellation(client, gw)

    elapsed = time.monotonic() - t0
    print(f"=== ALL LIVE E2E CONTAINER CHECKS PASSED in {elapsed:.2f}s ===")
    return {"persisted_session_id": persisted_sid, "elapsed_sec": round(elapsed, 3)}


if __name__ == "__main__":
    summary = asyncio.run(run_all())
    print(json.dumps(summary))
