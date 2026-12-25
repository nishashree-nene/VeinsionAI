from __future__ import annotations

import pytest
from sqlalchemy import select

from app.agents.agent1_acquisition.service import to_capture_record
from app.db.models import CaptureModel
from tests.conftest import make_image_bytes, sha256_hex


@pytest.mark.asyncio
async def test_capture_record_contract_matches_doc04(app_and_client):
    app, client = app_and_client
    session_resp = await client.post(
        "/api/v1/sessions",
        json={"schema_version": "1.0", "consent_acknowledged": True},
    )
    session_id = session_resp.json()["session_id"]
    data = make_image_bytes(width=800, height=600, fmt="PNG")

    import json

    upload = await client.post(
        f"/api/v1/sessions/{session_id}/captures",
        files=[("frames", ("c1.png", data, "image/png"))],
        data={
            "manifest": json.dumps(
                {
                    "schema_version": "1.0",
                    "frames": [
                        {
                            "frame_ref": "c1",
                            "captured_at": "2026-12-24T10:40:00Z",
                            "sha256": sha256_hex(data),
                            "width": 800,
                            "height": 600,
                            "source": "canvas_grab",
                            "prechecks": {"blur": 0.5, "exposure": 0.5, "motion_flag": False},
                            "device_class": "android-chrome-14",
                        }
                    ],
                }
            )
        },
    )
    assert upload.status_code == 201

    async with app.state.sessionmaker() as db:
        model = (await db.execute(select(CaptureModel))).scalar_one()
        record = to_capture_record(model)

    expected_keys = {
        "frame_id",
        "storage_key",
        "checksum_sha256",
        "width",
        "height",
        "captured_at",
        "device_class",
        "prechecks",
        "metadata",
    }
    assert set(record.keys()) == expected_keys
    assert record["width"] == 800
    assert record["height"] == 600
    assert record["device_class"] == "android-chrome-14"
    assert record["storage_key"].startswith("captures/")
    assert len(record["checksum_sha256"]) == 64
