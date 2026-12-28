"""
Targeted tests for Agent 2 input validation, lighting & skin-tone robustness,
hair-mask overflow regression, Agent 1 CaptureRecord handoff, and RFC 7807
API error responses.
"""

from __future__ import annotations

import base64
import json
import uuid

import cv2
import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from agents.agent2_quality.agent import (
    assess_frame,
    assess_frames_from_bytes,
    assess_quality_node,
    validate_image_array,
)
from agents.agent2_quality.app import create_app
from agents.agent2_quality.config import Agent2Config, ScoringWeights, settings
from agents.agent2_quality.metrics.exposure import compute_exposure
from agents.agent2_quality.metrics.hair_density import compute_hair_density
from agents.agent2_quality.schemas import AssessQualityJsonRequest, FrameMetadata


@pytest.fixture(scope="module")
def app():
    return create_app()


# ---------------------------------------------------------------------------
# Image array & byte validation
# ---------------------------------------------------------------------------

class TestInputValidation:
    @pytest.mark.parametrize(
        "bad_input,match",
        [
            ("not-an-array", "numpy.ndarray"),
            (np.array([], dtype=np.uint8), "empty"),
            (np.zeros((10, 10, 1), dtype=np.uint8), "3 \\(BGR\\) or 4 \\(BGRA\\)"),
            (np.zeros((10, 10, 2), dtype=np.uint8), "3 \\(BGR\\) or 4 \\(BGRA\\)"),
            (np.zeros((10, 10, 3), dtype=np.float32), "uint8"),
            (np.zeros((10,), dtype=np.uint8), "2D or 3D"),
        ],
    )
    def test_validate_image_array_rejects_invalid(self, bad_input, match):
        with pytest.raises(ValueError, match=match):
            validate_image_array(bad_input)

    def test_validate_image_array_rejects_oversized_dimension(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="exceed maximum allowed dimension"):
            validate_image_array(img, max_dimension=64)

    def test_assess_frames_from_bytes_empty_and_corrupt(self):
        result = assess_frames_from_bytes(
            [("empty-1", b""), ("text-1", b"plain text not image"), ("corrupt-1", b"\xff\xd8\xff\xe0bad")],
            task_id="run-invalid-1",
        )
        assert result.task_id == "run-invalid-1"
        assert result.status == "error"
        assert result.next_agent == "none"
        assert result.selected_frame_id is None
        assert len(result.errors) == 3

    def test_assess_frames_from_bytes_oversized(self):
        cfg = Agent2Config(max_frame_bytes=32)
        result = assess_frames_from_bytes(
            [("big-1", b"\x00" * 64)],
            cfg=cfg,
            task_id="run-big-1",
        )
        assert result.status == "error"
        assert "max_frame_bytes" in result.errors[0]

    def test_scoring_weights_must_sum_to_one(self):
        with pytest.raises(ValidationError, match="sum to 1.0"):
            Agent2Config(
                weights=ScoringWeights(
                    sharpness=0.5,
                    exposure=0.5,
                    contrast=0.5,
                    noise=0.0,
                    compression=0.0,
                    hair=0.0,
                )
            )


# ---------------------------------------------------------------------------
# Regression: hair_density uint8 mask overflow
# ---------------------------------------------------------------------------

class TestHairMaskRegression:
    def test_uint8_255_mask_matches_binary_mask(self, img_hairy):
        img = img_hairy["image"]
        h, w = img.shape[:2]
        mask_01 = np.zeros((h, w), dtype=np.uint8)
        mask_01[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1
        mask_255 = mask_01 * 255

        m_01 = compute_hair_density(img, roi_mask=mask_01)
        m_255 = compute_hair_density(img, roi_mask=mask_255)
        assert m_01.density_score == pytest.approx(m_255.density_score, abs=1e-6)
        assert m_01.normalised_score == pytest.approx(m_255.normalised_score, abs=1e-6)


# ---------------------------------------------------------------------------
# Lighting conditions & skin-tone matrix
# ---------------------------------------------------------------------------

class TestLightingAndSkinToneCoverage:
    def test_lighting_sweep_monotonic_luminance(self):
        levels = [20, 50, 90, 130, 180, 210, 240]
        means = []
        for val in levels:
            frame = np.full((480, 640, 3), val, dtype=np.uint8)
            exp = compute_exposure(frame)
            means.append(exp.mean_luminance)
            assert 0.0 <= exp.normalised_score <= 1.0
        assert means == sorted(means)
        # Ideal middle lighting scores higher than both extremes
        mid_score = compute_exposure(np.full((480, 640, 3), 130, dtype=np.uint8)).normalised_score
        low_score = compute_exposure(np.full((480, 640, 3), 20, dtype=np.uint8)).normalised_score
        high_score = compute_exposure(np.full((480, 640, 3), 240, dtype=np.uint8)).normalised_score
        assert mid_score > low_score
        assert mid_score > high_score

    def test_uneven_lighting_gradient_handled(self):
        grad = np.tile(np.linspace(15, 245, 640, dtype=np.uint8), (480, 1))
        img = cv2.merge([grad, grad, grad])
        report = assess_frame(img, "grad-1")
        assert 0.0 <= report.metrics.exposure.normalised_score <= 1.0
        assert report.metrics.exposure.std_luminance > 50.0

    @pytest.mark.parametrize(
        "label,bgr",
        [
            ("fitz_I_II", (180, 200, 232)),
            ("fitz_III", (130, 160, 205)),
            ("fitz_IV", (95, 130, 175)),
            ("fitz_V", (65, 92, 130)),
            ("fitz_VI", (40, 56, 82)),
        ],
    )
    def test_skin_tone_variants_produce_valid_reports(self, label, bgr):
        img = np.full((720, 1280, 3), 40, dtype=np.uint8)
        img[144:576, 213:1067] = bgr
        report = assess_frame(img, label)
        assert report.verdict in {"acceptable", "acceptable_with_warnings", "reject"}
        assert report.skin_tone_cluster is None or 0 <= report.skin_tone_cluster <= 5
        assert 0.0 <= report.metrics.composite_score <= 1.0


# ---------------------------------------------------------------------------
# Agent 1 CaptureRecord → Agent 2 handoff
# ---------------------------------------------------------------------------

class TestAgent1Handoff:
    def _sample_capture_record(self, frame_id: str, storage_key: str) -> dict:
        """Exact shape emitted by backend/app/agents/agent1_acquisition/service.py."""
        return {
            "frame_id": frame_id,
            "storage_key": storage_key,
            "checksum_sha256": "a" * 64,
            "width": 1280,
            "height": 720,
            "captured_at": "2026-12-28T10:00:00Z",
            "device_class": "android-chrome",
            "prechecks": {"blur": 0.45, "exposure": 0.55, "motion_flag": False, "prechecks_passed": True},
            "metadata": {"source": "canvas_grab", "torch_on": False, "exif_stripped": True},
        }

    def test_frame_metadata_accepts_agent1_capture_record(self):
        fid = str(uuid.uuid4())
        rec = self._sample_capture_record(fid, f"captures/run-1/{fid}.jpg")
        parsed = FrameMetadata.model_validate(rec)
        assert parsed.frame_id == fid
        assert parsed.storage_key == f"captures/run-1/{fid}.jpg"
        assert parsed.checksum_sha256 == "a" * 64
        assert parsed.width == 1280
        assert parsed.height == 720
        assert parsed.metadata["exif_stripped"] is True

    def test_assess_quality_node_with_frame_bytes_and_run_id(self, img_clear_forearm, img_blurry):
        f1, f2 = str(uuid.uuid4()), str(uuid.uuid4())
        state = {
            "schema_version": "1.0",
            "run_id": "run-handoff-1",
            "captures": [
                self._sample_capture_record(f1, f"captures/run-handoff-1/{f1}.jpg"),
                self._sample_capture_record(f2, f"captures/run-handoff-1/{f2}.jpg"),
            ],
            "_frame_bytes": {
                f1: img_clear_forearm["raw_bytes"],
                f2: img_blurry["raw_bytes"],
            },
            "errors": [],
        }
        delta = assess_quality_node(state)
        assert len(delta["quality_reports"]) == 2
        assert delta["selected_frame_id"] == f1
        assert delta["errors"] == []

    def test_assess_quality_node_with_storage_adapter(self, img_clear_forearm):
        fid = str(uuid.uuid4())
        key = f"captures/run-storage/{fid}.jpg"

        class _FakeStorage:
            def get(self, k: str) -> bytes:
                assert k == key
                return img_clear_forearm["raw_bytes"]

        state = {
            "schema_version": "1.0",
            "run_id": "run-storage",
            "captures": [self._sample_capture_record(fid, key)],
            "_storage": _FakeStorage(),
        }
        delta = assess_quality_node(state)
        assert len(delta["quality_reports"]) == 1
        assert delta["selected_frame_id"] == fid
        assert delta["errors"] == []

    def test_assess_quality_node_rejects_schema_version_mismatch(self, img_clear_forearm):
        fid = str(uuid.uuid4())
        state = {
            "schema_version": "9.9",
            "run_id": "run-bad-ver",
            "captures": [self._sample_capture_record(fid, f"captures/r/{fid}.jpg")],
            "_frame_bytes": {fid: img_clear_forearm["raw_bytes"]},
        }
        delta = assess_quality_node(state)
        assert delta["quality_reports"] == []
        assert delta["selected_frame_id"] is None
        assert delta["errors"][0]["code"] == "E_SCHEMA_VERSION_MISMATCH"


# ---------------------------------------------------------------------------
# API error handling (RFC 7807) & schema enforcement
# ---------------------------------------------------------------------------

def _assert_rfc7807(body: dict, expected_status: int, expected_code: str) -> None:
    assert body["type"] == f"https://veinvision.ai/errors/{expected_code}"
    assert body["code"] == expected_code
    assert body["status"] == expected_status
    assert "title" in body and "detail" in body and "retryable" in body


@pytest.mark.anyio
async def test_api_metadata_frame_count_mismatch_returns_rfc7807_422(app, img_clear_forearm):
    metadata = json.dumps({
        "task_id": "run-mismatch",
        "session_id": "sess-1",
        "schema_version": "1.0",
        "frame_metadata": [
            {"frame_id": "f1", "captured_at": "2026-12-28T10:00:00Z"},
            {"frame_id": "f2", "captured_at": "2026-12-28T10:00:00Z"},
        ],
    })
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post(
            "/quality/assess",
            files=[("frames", ("f1.jpg", img_clear_forearm["raw_bytes"], "image/jpeg"))],
            data={"metadata": metadata},
        )
    assert r.status_code == 422
    _assert_rfc7807(r.json(), 422, "E_QUALITY_VALIDATION")


@pytest.mark.anyio
async def test_api_schema_version_mismatch_returns_rfc7807_422(app, img_clear_forearm):
    metadata = json.dumps({
        "task_id": "run-bad-schema",
        "session_id": "sess-1",
        "schema_version": "2.0",
        "frame_metadata": [{"frame_id": "f1", "captured_at": "2026-12-28T10:00:00Z"}],
    })
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post(
            "/quality/assess",
            files=[("frames", ("f1.jpg", img_clear_forearm["raw_bytes"], "image/jpeg"))],
            data={"metadata": metadata},
        )
    assert r.status_code == 422
    _assert_rfc7807(r.json(), 422, "E_SCHEMA_VERSION_MISMATCH")


@pytest.mark.anyio
async def test_api_oversized_frame_returns_rfc7807_413(app, monkeypatch):
    monkeypatch.setattr(settings, "max_frame_bytes", 16)
    metadata = json.dumps({
        "task_id": "run-too-big",
        "session_id": "sess-1",
        "schema_version": "1.0",
        "frame_metadata": [{"frame_id": "f1", "captured_at": "2026-12-28T10:00:00Z"}],
    })
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post(
            "/quality/assess",
            files=[("frames", ("f1.jpg", b"\xff\xd8" + b"\x00" * 32, "image/jpeg"))],
            data={"metadata": metadata},
        )
    assert r.status_code == 413
    _assert_rfc7807(r.json(), 413, "E_FRAME_TOO_LARGE")


@pytest.mark.anyio
async def test_api_assess_json_rejects_non_base64_chars(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post(
            "/quality/assess-json",
            json={"task_id": "run-b64", "frames": [{"frame_id": "f1", "data_b64": "ABCD!!!!"}]},
        )
    assert r.status_code == 422
    _assert_rfc7807(r.json(), 422, "E_QUALITY_VALIDATION")


@pytest.mark.anyio
async def test_api_assess_json_rejects_more_than_eight_frames(app, img_clear_forearm):
    encoded = base64.b64encode(img_clear_forearm["raw_bytes"]).decode()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post(
            "/quality/assess-json",
            json={
                "task_id": "run-9",
                "frames": [{"frame_id": f"f{i}", "data_b64": encoded} for i in range(9)],
            },
        )
    assert r.status_code == 422
    _assert_rfc7807(r.json(), 422, "E_QUALITY_VALIDATION")


def test_assess_json_request_schema_present():
    req = AssessQualityJsonRequest(
        task_id="t1",
        frames=[{"frame_id": "f1", "data_b64": "YWJj"}],
    )
    assert req.schema_version == "1.0"
    assert len(req.frames) == 1
