"""Task 3.4 E2E Integration Tests: FastAPI REST + WebSocket + real core3d_worker -> .glb."""

from __future__ import annotations

from pathlib import Path
import struct

from fastapi.testclient import TestClient
import pytest

from backend.ai_gateway import MockAIGateway
from backend.config import Settings
from backend.main import create_app


def _make_test_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        workspace_dir=tmp_path,
        models_dir=tmp_path / "models",
        core3d_worker_bin=Path("/usr/local/bin/core3d_worker"),
        frontend_dist_dir=tmp_path / "nonexistent_frontend_dist",
        ai_provider="mock",
        default_voxel_resolution=64,
    )
    app = create_app(settings)
    return TestClient(app)


def test_health_endpoint(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["worker_available"] is True
    assert body["ai_provider"] == "mock"


@pytest.mark.asyncio
async def test_full_e2e_guided_4_views_ai_fill_top_review_ws_and_glb(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    gw = MockAIGateway()

    # 1. Create session in MULTI_GUIDED mode
    res = client.post(
        "/api/sessions",
        json={"prompt": "studio ceramic trophy", "intake_mode": "MULTI_GUIDED"},
    )
    assert res.status_code == 201
    session = res.json()
    sid = session["session_id"]
    assert session["state"] == "INTAKE_ROUTER"
    assert session["active_slot"] == "front"

    # 2. Connect WebSocket & receive initial Unified Session Schema snapshot
    with client.websocket_connect(f"/ws/sessions/{sid}") as ws:
        init_msg = ws.receive_json()
        assert init_msg["type"] == "session_update"
        assert init_msg["data"]["session_id"] == sid

        # 3. Upload 4 core views (front, right, back, left) -> missing 'top'
        for vname in ("front", "right", "back", "left"):
            png_bytes = await gw.generate_view("studio ceramic trophy", vname, seed=21)
            up = client.post(
                f"/api/sessions/{sid}/views/{vname}",
                files={"file": (f"{vname}.png", png_bytes, "image/png")},
            )
            assert up.status_code == 200
            assert up.json()["views"][vname]["status"] == "APPROVED"

        # 4. Run COVERAGE_CHECK -> WAIT_AI_CONSENT with missing ['top']
        cov = client.post(f"/api/sessions/{sid}/coverage-check")
        assert cov.status_code == 200
        cov_data = cov.json()
        assert cov_data["state"] == "WAIT_AI_CONSENT"
        assert cov_data["missing_core_views"] == ["top"]

        # 5. Consent to AI view synthesis via REST -> USER_REVIEW_GATE
        cons = client.post(f"/api/sessions/{sid}/ai-consent", json={"decision": "consent_ai"})
        assert cons.status_code == 200
        cons_data = cons.json()
        assert cons_data["state"] == "USER_REVIEW_GATE"
        assert cons_data["views"]["top"]["status"] == "PENDING_REVIEW"
        assert cons_data["views"]["top"]["source"] == "AI"

        # 6. Granular approval: regenerate ONLY 'top', then approve 'top'
        regen = client.post(f"/api/sessions/{sid}/review/top", json={"action": "regenerate"})
        assert regen.status_code == 200
        assert regen.json()["views"]["top"]["status"] == "PENDING_REVIEW"

        appr = client.post(f"/api/sessions/{sid}/review/top", json={"action": "approve"})
        assert appr.status_code == 200
        assert appr.json()["views"]["top"]["status"] == "APPROVED"

        # 7. Run real core3d_worker --mode reconstruct and verify WebSocket progress stream
        rec = client.post(f"/api/sessions/{sid}/reconstruct", json={"voxel_resolution": 64})
        assert rec.status_code == 200
        rec_data = rec.json()
        assert rec_data["state"] == "COMPLETED"
        assert rec_data["engine_locked"] is True
        assert rec_data["output_glb_url"] == f"/api/sessions/{sid}/files/output/model.glb"
        assert rec_data["output_obj_url"] == f"/api/sessions/{sid}/files/output/model.obj"

        # Drain WebSocket messages and verify we received real C++ worker progress stages
        ws_stages: list[str] = []
        seen_completed_snapshot = False
        for _ in range(120):
            ev = ws.receive_json()
            if ev["type"] == "progress":
                ws_stages.append(ev["data"]["stage"])
            elif ev["type"] == "session_update" and ev["data"]["state"] == "COMPLETED":
                seen_completed_snapshot = True
                break

        assert seen_completed_snapshot is True
        for expected_stage in ("PREPROCESS", "PASS_TRIPASS", "DEPTH_HULL", "VOLUMETRIC_FUSION", "EXPORTING", "COMPLETED"):
            assert expected_stage in ws_stages, f"Missing WS stage {expected_stage} in {ws_stages}"

    # 8. Download and validate real binary glTF 2.0 (.glb) & .obj
    glb_resp = client.get(rec_data["output_glb_url"])
    assert glb_resp.status_code == 200
    glb_bytes = glb_resp.content
    assert len(glb_bytes) > 1024
    magic, version, total_len = struct.unpack("<4sII", glb_bytes[:12])
    assert magic == b"glTF"
    assert version == 2
    assert total_len == len(glb_bytes)

    obj_resp = client.get(rec_data["output_obj_url"])
    assert obj_resp.status_code == 200
    assert b"v " in obj_resp.content and b"f " in obj_resp.content

    # 9. Verify engine_locked read-only guard returns 409 Conflict
    locked_resp = client.post(
        f"/api/sessions/{sid}/views/bottom",
        files={"file": ("bottom.png", b"\x89PNG", "image/png")},
    )
    assert locked_resp.status_code == 409

    # 10. Verify path traversal protection on file serving endpoint
    trav = client.get(f"/api/sessions/{sid}/files/inputs/../../app.db")
    assert trav.status_code in (400, 404)
    trav2 = client.get(f"/api/sessions/{sid}/files/unknown_bucket/x.png")
    assert trav2.status_code == 400


def test_spa_root_serves_react_index_html(tmp_path: Path) -> None:
    dist_dir = tmp_path / "frontend_dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    (dist_dir / "index.html").write_text(
        '<!doctype html><html><body><div id="root"></div></body></html>',
        encoding="utf-8",
    )
    settings = Settings(
        workspace_dir=tmp_path,
        models_dir=tmp_path / "models",
        core3d_worker_bin=Path("/usr/local/bin/core3d_worker"),
        frontend_dist_dir=dist_dir,
        ai_provider="mock",
    )
    client = TestClient(create_app(settings))
    resp = client.get("/")
    assert resp.status_code == 200
    assert '<div id="root"></div>' in resp.text


@pytest.mark.asyncio
async def test_coverage_check_auto_triggers_reconstruct_with_8_webp_views(tmp_path: Path) -> None:
    """Reproduces bug: uploading all 8 .webp views + calling coverage-check MUST auto-start core3d_worker."""
    from io import BytesIO
    from PIL import Image
    from backend.schemas import ALL_CANONICAL_VIEWS

    with _make_test_client(tmp_path) as client:
        gw = MockAIGateway()

        res = client.post(
            "/api/sessions",
            json={"prompt": "8-view webp figurine", "intake_mode": "MULTI_GUIDED"},
        )
        assert res.status_code == 201
        sid = res.json()["session_id"]

        with client.websocket_connect(f"/ws/sessions/{sid}") as ws:
            init_ev = ws.receive_json()
            assert init_ev["type"] == "session_update"

            # Upload all 8 canonical views as genuine .webp files
            for vname in ALL_CANONICAL_VIEWS:
                png_bytes = await gw.generate_view("8-view webp figurine", vname, seed=88)
                img = Image.open(BytesIO(png_bytes)).convert("RGB")
                webp_buf = BytesIO()
                img.save(webp_buf, format="WEBP", quality=92)
                up = client.post(
                    f"/api/sessions/{sid}/views/{vname}",
                    files={"file": (f"{vname}.webp", webp_buf.getvalue(), "image/webp")},
                )
                assert up.status_code == 200
                assert up.json()["views"][vname]["status"] == "APPROVED"

            # Call ONLY coverage-check (do NOT manually call /reconstruct)
            cov = client.post(f"/api/sessions/{sid}/coverage-check")
            assert cov.status_code == 200
            cov_data = cov.json()
            assert cov_data["state"] in ("CORE_3D_ENGINE", "COMPLETED")
            assert cov_data["engine_locked"] is True

            # Wait on WebSocket for automatic background core3d_worker progress & COMPLETED snapshot
            ws_stages: list[str] = []
            completed_snap = None
            for _ in range(150):
                ev = ws.receive_json()
                if ev["type"] == "progress":
                    ws_stages.append(ev["data"]["stage"])
                elif ev["type"] == "session_update" and ev["data"]["state"] == "COMPLETED":
                    completed_snap = ev["data"]
                    break

            assert completed_snap is not None, f"Never reached COMPLETED; stages={ws_stages}"
            assert "COMPLETED" in ws_stages
            assert completed_snap["output_glb_url"] is not None

            glb_resp = client.get(completed_snap["output_glb_url"])
            assert glb_resp.status_code == 200
            magic, version, total_len = struct.unpack("<4sII", glb_resp.content[:12])
            assert magic == b"glTF" and version == 2 and total_len == len(glb_resp.content)


@pytest.mark.asyncio
async def test_background_worker_error_never_swallowed_and_broadcasts_failed(tmp_path: Path) -> None:
    """If core3d_worker crashes with stderr, background job MUST mark FAILED and broadcast via WS."""
    import stat
    import sys

    failing_worker = tmp_path / "failing_worker.py"
    failing_worker.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import json, sys",
                "mode = sys.argv[sys.argv.index('--mode') + 1]",
                "if mode == 'validate':",
                "    print(json.dumps({'type':'result','status':'ok','mode':'validate','data':{'passed':True,'has_duplicates':False,'cancelled':False,'accepted_views':['front','right','back','left','top'],'missing_core_views':[],'duplicate_pairs':[],'errors':[]}}), flush=True)",
                "    sys.exit(0)",
                "sys.stderr.write('SIMULATED_CPP_CRASH: bad mesh input\\n')",
                "sys.stderr.flush()",
                "sys.exit(2)",
            ]
        ),
        encoding="utf-8",
    )
    failing_worker.chmod(failing_worker.stat().st_mode | stat.S_IEXEC)

    settings = Settings(
        workspace_dir=tmp_path,
        models_dir=tmp_path / "models",
        core3d_worker_bin=failing_worker,
        frontend_dist_dir=tmp_path / "none",
        ai_provider="mock",
    )
    with TestClient(create_app(settings)) as client:
        gw = MockAIGateway()

        sid = client.post("/api/sessions", json={"prompt": "crash test", "intake_mode": "MULTI_GUIDED"}).json()["session_id"]
        with client.websocket_connect(f"/ws/sessions/{sid}") as ws:
            ws.receive_json()
            for v in ("front", "right", "back", "left", "top"):
                png_bytes = await gw.generate_view("crash test", v, seed=99)
                client.post(f"/api/sessions/{sid}/views/{v}", files={"file": (f"{v}.png", png_bytes, "image/png")})

            client.post(f"/api/sessions/{sid}/coverage-check")

            failed_snap = None
            for _ in range(80):
                ev = ws.receive_json()
                if ev["type"] == "session_update" and ev["data"]["state"] == "FAILED":
                    failed_snap = ev["data"]
                    break

            assert failed_snap is not None
            assert "SIMULATED_CPP_CRASH" in (failed_snap.get("error") or "")
            assert failed_snap["progress"]["stage"] == "FAILED"
