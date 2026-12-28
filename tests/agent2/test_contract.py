"""
Contract tests for Agent 2 Pydantic schemas.

These tests pin the shape and validation rules of all schemas so that
changes to the schema are caught immediately.

Covers:
  - Required fields / defaults
  - Field validators (reject needs E_* code, etc.)
  - QualityBurstResult consistency check
  - ReasonCode literals completeness
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agents.agent2_quality.schemas import (
    AssessQualityRequest,
    AssessQualityResponse,
    BlurMetrics,
    CompressionMetrics,
    ContrastMetrics,
    ExposureMetrics,
    ForearmROIMetrics,
    FrameMetadata,
    HairDensityMetrics,
    HealthResponse,
    NoiseMetrics,
    QualityBurstResult,
    QualityMetrics,
    QualityReport,
    ResolutionMetrics,
)


def _base_quality_metrics(composite: float = 0.75) -> QualityMetrics:
    return QualityMetrics(
        blur=BlurMetrics(laplacian_variance=150.0, normalised_score=0.8),
        exposure=ExposureMetrics(
            mean_luminance=120.0, std_luminance=25.0,
            dark_pixel_fraction=0.01, bright_pixel_fraction=0.01,
            normalised_score=0.9,
        ),
        contrast=ContrastMetrics(rms_contrast=30.0, roi_rms_contrast=None, normalised_score=0.8),
        noise=NoiseMetrics(estimated_sigma=3.0, normalised_score=0.9),
        resolution=ResolutionMetrics(width=1280, height=720, megapixels=0.922, normalised_score=1.0),
        compression=CompressionMetrics(block_artifact_score=0.05, normalised_score=0.95),
        hair_density=HairDensityMetrics(density_score=0.1, normalised_score=0.9),
        forearm_roi=ForearmROIMetrics(
            forearm_detected=True, forearm_fraction=0.4,
            elongation_ratio=2.5, roi_bbox=(100, 50, 800, 400),
        ),
        composite_score=composite,
    )


class TestQualityReportSchema:
    def test_valid_acceptable_report(self):
        r = QualityReport(
            frame_id="f1",
            verdict="acceptable",
            metrics=_base_quality_metrics(),
            reason_codes=[],
            skin_tone_cluster=1,
            rank_in_burst=1,
        )
        assert r.verdict == "acceptable"
        assert r.schema_version == "1.0"

    def test_reject_without_e_code_raises(self):
        with pytest.raises(ValidationError, match="E_\\*"):
            QualityReport(
                frame_id="f1",
                verdict="reject",
                metrics=_base_quality_metrics(),
                reason_codes=["W_BLUR_MARGINAL"],   # only W_ code — invalid
                skin_tone_cluster=None,
                rank_in_burst=1,
            )

    def test_reject_with_e_code_valid(self):
        r = QualityReport(
            frame_id="f1",
            verdict="reject",
            metrics=_base_quality_metrics(),
            reason_codes=["E_BLUR"],
            skin_tone_cluster=None,
            rank_in_burst=1,
        )
        assert "E_BLUR" in r.reason_codes

    def test_skin_tone_cluster_range(self):
        for c in range(0, 5):
            r = QualityReport(
                frame_id="f", verdict="acceptable",
                metrics=_base_quality_metrics(), reason_codes=[],
                skin_tone_cluster=c, rank_in_burst=1,
            )
            assert r.skin_tone_cluster == c

    def test_skin_tone_out_of_range_raises(self):
        with pytest.raises(ValidationError):
            QualityReport(
                frame_id="f", verdict="acceptable",
                metrics=_base_quality_metrics(), reason_codes=[],
                skin_tone_cluster=6,   # invalid
                rank_in_burst=1,
            )

    def test_composite_score_out_of_range_raises(self):
        with pytest.raises(ValidationError):
            _base_quality_metrics(composite=1.5)  # > 1.0

    def test_schema_version_default(self):
        r = QualityReport(
            frame_id="f", verdict="acceptable",
            metrics=_base_quality_metrics(), reason_codes=[],
            skin_tone_cluster=None, rank_in_burst=1,
        )
        assert r.schema_version == "1.0"


class TestQualityBurstResult:
    def _base_report(self, fid: str = "f1") -> QualityReport:
        return QualityReport(
            frame_id=fid, verdict="acceptable",
            metrics=_base_quality_metrics(), reason_codes=[],
            skin_tone_cluster=None, rank_in_burst=1,
        )

    def test_ok_status_requires_selected_frame(self):
        with pytest.raises(ValidationError, match="selected_frame_id"):
            QualityBurstResult(
                task_id="t1", status="ok",
                quality_reports=[self._base_report()],
                selected_frame_id=None,   # missing for status=ok
                next_agent="agent3_enhancement",
            )

    def test_ok_status_with_selected_frame(self):
        r = QualityBurstResult(
            task_id="t1", status="ok",
            quality_reports=[self._base_report()],
            selected_frame_id="f1",
            next_agent="agent3_enhancement",
        )
        assert r.status == "ok"
        assert r.selected_frame_id == "f1"

    def test_all_rejected_next_agent_guidance(self):
        r = QualityBurstResult(
            task_id="t1", status="all_rejected",
            quality_reports=[],
            selected_frame_id=None,
            next_agent="agent7_guidance",
        )
        assert r.next_agent == "agent7_guidance"

    def test_error_status_no_selected_frame(self):
        r = QualityBurstResult(
            task_id="t1", status="error",
            quality_reports=[],
            selected_frame_id=None,
            next_agent="none",
            errors=["decode failed"],
        )
        assert r.status == "error"


class TestAssessQualityRequest:
    def test_valid_request(self):
        req = AssessQualityRequest(
            task_id="run-1",
            session_id="sess-1",
            frame_metadata=[
                FrameMetadata(frame_id="f1", captured_at="2026-12-24T10:00:00Z")
            ],
        )
        assert req.task_id == "run-1"

    def test_empty_frame_metadata_raises(self):
        with pytest.raises(ValidationError):
            AssessQualityRequest(
                task_id="run-1",
                session_id="sess-1",
                frame_metadata=[],   # min_length=1
            )

    def test_too_many_frames_raises(self):
        with pytest.raises(ValidationError):
            AssessQualityRequest(
                task_id="run-1",
                session_id="sess-1",
                frame_metadata=[
                    FrameMetadata(frame_id=f"f{i}", captured_at="2026-12-24T10:00:00Z")
                    for i in range(9)   # max_length=8
                ],
            )


class TestHealthResponse:
    def test_defaults(self):
        h = HealthResponse()
        assert h.status == "ok"
        assert h.agent == "agent2_quality_assessment"
        assert h.schema_version == "1.0"


class TestAllReasonCodes:
    def test_all_e_codes_accepted(self):
        e_codes = [
            "E_BLUR", "E_EXPOSURE_LOW", "E_EXPOSURE_HIGH",
            "E_LOW_CONTRAST", "E_HIGH_NOISE", "E_LOW_RESOLUTION",
            "E_COMPRESSION", "E_HAIR_DENSITY_EXTREME", "E_NO_FOREARM",
        ]
        for code in e_codes:
            r = QualityReport(
                frame_id="f", verdict="reject",
                metrics=_base_quality_metrics(), reason_codes=[code],
                skin_tone_cluster=None, rank_in_burst=1,
            )
            assert code in r.reason_codes

    def test_all_w_codes_accepted(self):
        w_codes = [
            "W_BLUR_MARGINAL", "W_EXPOSURE_LOW_MARGINAL", "W_EXPOSURE_HIGH_MARGINAL",
            "W_LOW_CONTRAST_MARGINAL", "W_HIGH_NOISE_MARGINAL", "W_LOW_RESOLUTION",
            "W_COMPRESSION", "W_HAIR_DENSITY_HIGH", "W_ROI_UNCERTAIN",
        ]
        for code in w_codes:
            r = QualityReport(
                frame_id="f", verdict="acceptable_with_warnings",
                metrics=_base_quality_metrics(), reason_codes=[code],
                skin_tone_cluster=None, rank_in_burst=1,
            )
            assert code in r.reason_codes

    def test_invalid_reason_code_raises(self):
        with pytest.raises(ValidationError):
            QualityReport(
                frame_id="f", verdict="reject",
                metrics=_base_quality_metrics(),
                reason_codes=["INVENTED_CODE"],   # not a valid Literal
                skin_tone_cluster=None, rank_in_burst=1,
            )
