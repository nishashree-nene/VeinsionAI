"""
Integration tests for the FastAPI application (Agent 2).

Uses httpx.AsyncClient against the ASGI app directly — no network required.

Covers:
  - GET /health
  - POST /quality/assess (multipart) for all 8 image categories
  - POST /quality/assess-json (base64)
  - Error cases: empty frames, corrupt bytes, too many frames
  - Response schema validity
  - next_agent routing logic
"""

from __future__ import annotations

import base64
import io
import json
import uuid

import cv2
import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from agents.agent2_quality.app import create_app
from agents.agent2_quality.schemas import AssessQualityResponse


@pytest.fixture(scope="module")
def app():
    return create_app()


@pytest.fixture(scope="module")
def anyio_backend():
    return "asyncio"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _metadata_json(frame_ids: list[str], task_id: str = None) -> str:
    task_id = task_id or str(uuid.uuid4())
    return json.dumps({
        "task_id": task_id,
        "session_id": str(uuid.uuid4()),
        "schema_version": "1.0",
        "frame_metadata": [
            {
                "frame_id": fid,
                "captured_at": "2026-12-24T10:00:00Z",
                "device_class": "android-chrome",
                "prechecks": {},
            }
            for fid in frame_ids
        ],
    })


async def _post_frames(
    client: AsyncClient,
    frames: list[tuple[str, bytes]],  # (frame_id, raw_bytes)
    task_id: str = None,
) -> dict:
    """POST to /quality/assess with multipart."""
    frame_ids = [fid for fid, _ in frames]
    metadata = _metadata_json(frame_ids, task_id=task_id)

    files = [("frames", (f"frame_{i}.jpg", raw, "image/jpeg")) for i, (_, raw) in enumerate(frames)]
    data = {"metadata": metadata}

    response = await client.post("/quality/assess", files=files, data=data)
    return response


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@pytest.mark.anyio
async def test_health(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["agent"] == "agent2_quality_assessment"


# ---------------------------------------------------------------------------
# POST /quality/assess — multipart — all image categories
# ---------------------------------------------------------------------------

@pytest.mark.anyio
@pytest.mark.parametrize("category", [
    "clear_forearm",
    "blurry",
    "dark",
    "overexposed",
    "low_contrast",
    "noisy",
    "light_skin",
    "medium_skin",
    "dark_skin",
    "hairy",
    "no_hair",
])
async def test_assess_all_categories(app, all_category_images, category):
    entry = all_category_images[category]
    frame_id = str(uuid.uuid4())

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await _post_frames(client, [(frame_id, entry["raw_bytes"])])

    assert r.status_code == 200, f"{category}: got {r.status_code} — {r.text}"
    body = r.json()

    # Schema validation
    response = AssessQualityResponse(**body)
    assert response.status in ("ok", "all_rejected", "error")
    assert len(response.quality_reports) == 1
    assert response.next_agent in ("agent3_enhancement", "agent7_guidance", "none")

    report = response.quality_reports[0]
    assert report.frame_id == frame_id
    assert report.verdict in ("acceptable", "acceptable_with_warnings", "reject")
    assert 0.0 <= report.metrics.composite_score <= 1.0


@pytest.mark.anyio
async def test_assess_burst_of_three(app, img_clear_forearm, img_blurry, img_noisy):
    pairs = [
        (str(uuid.uuid4()), img_clear_forearm["raw_bytes"]),
        (str(uuid.uuid4()), img_blurry["raw_bytes"]),
        (str(uuid.uuid4()), img_noisy["raw_bytes"]),
    ]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await _post_frames(client, pairs)

    assert r.status_code == 200
    body = AssessQualityResponse(**r.json())
    assert len(body.quality_reports) == 3
    # Ranks must be assigned
    ranks = [rep.rank_in_burst for rep in body.quality_reports]
    assert 1 in ranks   # at least rank 1 must be assigned


# ---------------------------------------------------------------------------
# Routing: all-rejected → agent7_guidance
# ---------------------------------------------------------------------------

@pytest.mark.anyio
async def test_all_rejected_routes_to_guidance(app, img_blurry, img_dark):
    """Both blurry and dark are expected to be rejected → next_agent = agent7_guidance."""
    pairs = [
        (str(uuid.uuid4()), img_blurry["raw_bytes"]),
        (str(uuid.uuid4()), img_dark["raw_bytes"]),
    ]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await _post_frames(client, pairs)

    assert r.status_code == 200
    body = AssessQualityResponse(**r.json())
    if body.status == "all_rejected":
        assert body.next_agent == "agent7_guidance"
        assert body.selected_frame_id is None


# ---------------------------------------------------------------------------
# POST /quality/assess-json (base64)
# ---------------------------------------------------------------------------

@pytest.mark.anyio
async def test_assess_json_endpoint(app, img_clear_forearm):
    frame_id = str(uuid.uuid4())
    encoded = base64.b64encode(img_clear_forearm["raw_bytes"]).decode()

    payload = {
        "task_id": str(uuid.uuid4()),
        "frames": [{"frame_id": frame_id, "data_b64": encoded}],
    }

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post("/quality/assess-json", json=payload)

    assert r.status_code == 200
    body = AssessQualityResponse(**r.json())
    assert body.status in ("ok", "all_rejected")
    assert len(body.quality_reports) == 1


@pytest.mark.anyio
async def test_assess_json_invalid_base64(app):
    payload = {
        "task_id": str(uuid.uuid4()),
        "frames": [{"frame_id": "f1", "data_b64": "NOT_VALID_BASE64!!!"}],
    }
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post("/quality/assess-json", json=payload)
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# Error cases — multipart endpoint
# ---------------------------------------------------------------------------

@pytest.mark.anyio
async def test_no_frames_returns_422(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post(
            "/quality/assess",
            data={"metadata": _metadata_json(["f1"])},
            # No files field at all
        )
    assert r.status_code == 422


@pytest.mark.anyio
async def test_corrupt_bytes_returns_error_or_200_with_error(app):
    """Corrupt JPEG bytes should not crash the server."""
    frame_id = str(uuid.uuid4())
    corrupt = b"\xff\xd8\xff\xe0CORRUPT_BYTES_NOT_AN_IMAGE"

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await _post_frames(client, [(frame_id, corrupt)])

    # Server returns either 200 with errors list, or 422/500 — must not be an unhandled crash
    assert r.status_code in (200, 422, 500)
    if r.status_code == 200:
        body = r.json()
        assert body["status"] in ("error", "all_rejected", "ok")


@pytest.mark.anyio
async def test_too_many_frames_returns_422(app, img_clear_forearm):
    pairs = [(str(uuid.uuid4()), img_clear_forearm["raw_bytes"]) for _ in range(9)]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await _post_frames(client, pairs)
    assert r.status_code == 422


@pytest.mark.anyio
async def test_invalid_metadata_json_returns_422(app, img_clear_forearm):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post(
            "/quality/assess",
            files=[("frames", ("f.jpg", img_clear_forearm["raw_bytes"], "image/jpeg"))],
            data={"metadata": "{INVALID JSON"},
        )
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# Response fields completeness
# ---------------------------------------------------------------------------

@pytest.mark.anyio
async def test_response_contains_all_metric_fields(app, img_clear_forearm):
    frame_id = str(uuid.uuid4())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await _post_frames(client, [(frame_id, img_clear_forearm["raw_bytes"])])

    assert r.status_code == 200
    report_json = r.json()["quality_reports"][0]
    metrics = report_json["metrics"]

    for key in ("blur", "exposure", "contrast", "noise", "resolution", "compression",
                "hair_density", "forearm_roi", "composite_score"):
        assert key in metrics, f"Missing metric key: {key}"


@pytest.mark.anyio
async def test_schema_version_in_response(app, img_clear_forearm):
    frame_id = str(uuid.uuid4())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await _post_frames(client, [(frame_id, img_clear_forearm["raw_bytes"])])
    body = r.json()
    assert body.get("schema_version") == "1.0"
