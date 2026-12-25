from __future__ import annotations

import io
import json

import pytest
from PIL import Image
from sqlalchemy import select

from app.db.models import AgentStepLog, CaptureModel, RunModel
from tests.conftest import make_exif_with_gps_and_orientation, make_image_bytes, sha256_hex


async def _create_session(client) -> str:
    resp = await client.post(
        "/api/v1/sessions",
        json={
            "schema_version": "1.0",
            "consent_acknowledged": True,
            "client_meta": {"user_agent": "pytest-agent", "device_class": "ios-safari-16"},
        },
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["schema_version"] == "1.0"
    assert body["retention_days"] == 30
    return body["session_id"]


@pytest.mark.asyncio
async def test_session_requires_explicit_consent(app_and_client):
    _app, client = app_and_client
    resp = await client.post(
        "/api/v1/sessions",
        json={"schema_version": "1.0", "consent_acknowledged": False},
    )
    assert resp.status_code == 422
    body = resp.json()
    assert body["code"] == "E_CONSENT_REQUIRED"
    assert body["type"] == "https://veinvision.ai/errors/E_CONSENT_REQUIRED"


@pytest.mark.asyncio
async def test_burst_upload_roundtrip_and_storage_inventory(app_and_client):
    app, client = app_and_client
    session_id = await _create_session(client)

    # Create 3 frames including one EXIF+GPS+rotated JPEG
    exif_bytes = make_exif_with_gps_and_orientation(orientation=6)
    f1 = make_image_bytes(width=800, height=600, fmt="JPEG", exif_bytes=exif_bytes)
    f2 = make_image_bytes(width=640, height=480, fmt="PNG")
    f3 = make_image_bytes(width=720, height=960, fmt="WEBP")

    manifest = {
        "schema_version": "1.0",
        "frames": [
            {
                "frame_ref": "b1",
                "captured_at": "2026-12-24T10:31:07.412Z",
                "sha256": sha256_hex(f1),
                "width": 800,
                "height": 600,
                "source": "image_capture",
                "torch_on": False,
                "orientation_lock": "portrait",
                "prechecks": {"blur": 0.41, "exposure": 0.62, "motion_flag": False},
                "device_class": "ios-safari-16",
                "settings_reported": {"iso": None, "exposure_time": None, "focus_mode": "continuous"},
            },
            {
                "frame_ref": "b2",
                "captured_at": "2026-12-24T10:31:07.750Z",
                "sha256": sha256_hex(f2),
                "width": 640,
                "height": 480,
                "source": "canvas_grab",
                "torch_on": None,
                "orientation_lock": "portrait",
                "prechecks": {"blur": 0.05, "exposure": 0.55, "motion_flag": True},
                "device_class": "ios-safari-16",
                "settings_reported": {"iso": None, "exposure_time": None, "focus_mode": None},
            },
            {
                "frame_ref": "b3",
                "captured_at": "2026-12-24T10:31:08.100Z",
                "sha256": sha256_hex(f3),
                "width": 720,
                "height": 960,
                "source": "file_upload",
                "torch_on": None,
                "orientation_lock": None,
                "prechecks": {"blur": 0.33, "exposure": 0.51, "motion_flag": False},
                "device_class": "android-chrome-14",
                "settings_reported": {"iso": 100.0, "exposure_time": None, "focus_mode": None},
            },
        ],
    }

    resp = await client.post(
        f"/api/v1/sessions/{session_id}/captures",
        files=[
            ("frames", ("b1.jpg", f1, "image/jpeg")),
            ("frames", ("b2.png", f2, "image/png")),
            ("frames", ("b3.webp", f3, "image/webp")),
        ],
        data={"manifest": json.dumps(manifest)},
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["schema_version"] == "1.0"
    assert body["session_id"] == session_id
    assert len(body["captures"]) == 3
    assert body["rejected"] == []

    # Verify manifest round-trip equality and honest null preservation
    c1, c2, c3 = body["captures"]
    assert c1["checksum_ok"] is True
    assert c1["width"] == 600 and c1["height"] == 800  # orientation=6 normalized
    assert c1["metadata"]["settings_reported"]["iso"] is None
    assert c1["metadata"]["settings_reported"]["exposure_time"] is None
    assert c1["metadata"]["settings_reported"]["focus_mode"] == "continuous"
    assert c1["metadata"]["checksums"]["client_sha256"] == sha256_hex(f1)
    assert c1["checksum_sha256"] == c1["metadata"]["checksums"]["stored_sha256"]

    assert c2["prechecks_passed"] is False  # low blur + motion_flag
    assert c2["metadata"]["source"] == "canvas_grab"
    assert c3["metadata"]["settings_reported"]["iso"] == 100.0

    # Verify sanitized image fetch has NO EXIF/GPS
    img_resp = await client.get(c1["image_url"])
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/jpeg"
    with Image.open(io.BytesIO(img_resp.content)) as saved:
        assert saved.size == (600, 800)
        assert len(saved.getexif()) == 0

    # Verify DB rows match object-storage inventory 1:1 and Run/AgentStepLog written
    async with app.state.sessionmaker() as db:
        rows = (await db.execute(select(CaptureModel))).scalars().all()
        assert len(rows) == 3
        db_keys = sorted(r.storage_key for r in rows)
        storage_keys = app.state.storage.list_keys()
        assert db_keys == storage_keys

        run = await db.get(RunModel, body["run_id"])
        assert run is not None
        assert run.status == "queued"

        step_logs = (await db.execute(select(AgentStepLog))).scalars().all()
        assert len(step_logs) == 1
        assert step_logs[0].agent == "agent1"
        assert step_logs[0].node == "ingest_captures"
        assert step_logs[0].status == "ok"


@pytest.mark.asyncio
async def test_mixed_burst_isolates_bad_frames(app_and_client):
    app, client = app_and_client
    session_id = await _create_session(client)

    good = make_image_bytes(width=800, height=600, fmt="JPEG")
    bad_checksum = make_image_bytes(width=640, height=480, fmt="PNG")
    bad_type = b"%PDF-1.7 fake file"

    manifest = {
        "schema_version": "1.0",
        "frames": [
            {"frame_ref": "ok1", "captured_at": "2026-12-24T10:32:00Z", "sha256": sha256_hex(good)},
            {"frame_ref": "badsum", "captured_at": "2026-12-24T10:32:01Z", "sha256": "a" * 64},
            {"frame_ref": "badmime", "captured_at": "2026-12-24T10:32:02Z", "sha256": sha256_hex(bad_type)},
        ],
    }

    resp = await client.post(
        f"/api/v1/sessions/{session_id}/captures",
        files=[
            ("frames", ("ok1.jpg", good, "image/jpeg")),
            ("frames", ("badsum.png", bad_checksum, "image/png")),
            ("frames", ("badmime.jpg", bad_type, "image/jpeg")),  # spoofed MIME
        ],
        data={"manifest": json.dumps(manifest)},
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert len(body["captures"]) == 1
    assert body["captures"][0]["frame_ref"] == "ok1"

    rejected_by_ref = {r["frame_ref"]: r["code"] for r in body["rejected"]}
    assert rejected_by_ref == {
        "badsum": "E_CHECKSUM_MISMATCH",
        "badmime": "E_UNSUPPORTED_MEDIA",
    }

    # Ensure zero orphan files in storage for rejected frames
    assert len(app.state.storage.list_keys()) == 1


@pytest.mark.asyncio
async def test_single_frame_checksum_mismatch_returns_422(app_and_client):
    _app, client = app_and_client
    session_id = await _create_session(client)
    good = make_image_bytes(width=800, height=600, fmt="JPEG")
    manifest = {
        "schema_version": "1.0",
        "frames": [
            {"frame_ref": "m1", "captured_at": "2026-12-24T10:33:00Z", "sha256": "f" * 64},
        ],
    }
    resp = await client.post(
        f"/api/v1/sessions/{session_id}/captures",
        files=[("frames", ("m1.jpg", good, "image/jpeg"))],
        data={"manifest": json.dumps(manifest)},
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "E_CHECKSUM_MISMATCH"


@pytest.mark.asyncio
async def test_retry_resume_is_idempotent_without_duplicates(app_and_client):
    app, client = app_and_client
    session_id = await _create_session(client)
    img = make_image_bytes(width=640, height=480, fmt="PNG")
    manifest = {
        "schema_version": "1.0",
        "frames": [
            {"frame_ref": "retry1", "captured_at": "2026-12-24T10:34:00Z", "sha256": sha256_hex(img)},
        ],
    }

    first = await client.post(
        f"/api/v1/sessions/{session_id}/captures",
        files=[("frames", ("retry1.png", img, "image/png"))],
        data={"manifest": json.dumps(manifest)},
    )
    second = await client.post(
        f"/api/v1/sessions/{session_id}/captures",
        files=[("frames", ("retry1.png", img, "image/png"))],
        data={"manifest": json.dumps(manifest)},
    )

    assert first.status_code == 201
    assert second.status_code == 201
    assert first.json()["captures"][0]["frame_id"] == second.json()["captures"][0]["frame_id"]
    assert second.json()["captures"][0]["deduplicated"] is True
    assert len(app.state.storage.list_keys()) == 1


@pytest.mark.asyncio
async def test_consent_revocation_halts_uploads_immediately(app_and_client):
    _app, client = app_and_client
    session_id = await _create_session(client)

    rev = await client.post(f"/api/v1/sessions/{session_id}/revoke")
    assert rev.status_code == 200
    assert rev.json()["active"] is False

    img = make_image_bytes(width=640, height=480, fmt="JPEG")
    manifest = {
        "schema_version": "1.0",
        "frames": [
            {"frame_ref": "after1", "captured_at": "2026-12-24T10:35:00Z", "sha256": sha256_hex(img)},
        ],
    }
    upload = await client.post(
        f"/api/v1/sessions/{session_id}/captures",
        files=[("frames", ("after1.jpg", img, "image/jpeg"))],
        data={"manifest": json.dumps(manifest)},
    )
    assert upload.status_code == 403
    assert upload.json()["code"] == "E_CONSENT_EXPIRED"


@pytest.mark.asyncio
async def test_list_captures_and_health_and_frontend_served(app_and_client):
    _app, client = app_and_client
    session_id = await _create_session(client)

    health = await client.get("/healthz")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    listing = await client.get(f"/api/v1/sessions/{session_id}/captures")
    assert listing.status_code == 200
    assert listing.json()["captures"] == []

    metrics = await client.get("/api/v1/metrics/agent1")
    assert metrics.status_code == 200
    assert "acq_upload_success_rate" in metrics.json()

    page = await client.get("/")
    assert page.status_code == 200
    assert "VeinVision AI" in page.text
