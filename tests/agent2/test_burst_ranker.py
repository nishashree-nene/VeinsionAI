"""
Tests for the burst ranker.
"""

from __future__ import annotations

import numpy as np
import pytest

from agents.agent2_quality.burst_ranker import rank_burst
from agents.agent2_quality.schemas import (
    BlurMetrics,
    CompressionMetrics,
    ContrastMetrics,
    ExposureMetrics,
    ForearmROIMetrics,
    HairDensityMetrics,
    NoiseMetrics,
    QualityMetrics,
    QualityReport,
    ResolutionMetrics,
)


def _make_report(
    frame_id: str,
    verdict: str = "acceptable",
    composite_score: float = 0.8,
) -> QualityReport:
    """Build a minimal valid QualityReport for testing."""
    metrics = QualityMetrics(
        blur=BlurMetrics(laplacian_variance=200.0, normalised_score=composite_score),
        exposure=ExposureMetrics(
            mean_luminance=128.0,
            std_luminance=30.0,
            dark_pixel_fraction=0.0,
            bright_pixel_fraction=0.0,
            normalised_score=composite_score,
        ),
        contrast=ContrastMetrics(rms_contrast=35.0, roi_rms_contrast=None, normalised_score=composite_score),
        noise=NoiseMetrics(estimated_sigma=2.0, normalised_score=composite_score),
        resolution=ResolutionMetrics(width=1280, height=720, megapixels=0.922, normalised_score=1.0),
        compression=CompressionMetrics(block_artifact_score=0.1, normalised_score=0.9),
        hair_density=HairDensityMetrics(density_score=0.1, normalised_score=0.9),
        forearm_roi=ForearmROIMetrics(
            forearm_detected=True,
            forearm_fraction=0.4,
            elongation_ratio=2.5,
            roi_bbox=(100, 50, 800, 400),
        ),
        composite_score=composite_score,
    )
    reason_codes = []
    if verdict == "reject":
        reason_codes = ["E_BLUR"]
    elif verdict == "acceptable_with_warnings":
        reason_codes = ["W_BLUR_MARGINAL"]

    return QualityReport(
        frame_id=frame_id,
        verdict=verdict,
        metrics=metrics,
        reason_codes=reason_codes,
        skin_tone_cluster=1,
        rank_in_burst=1,
    )


class TestBurstRanker:
    def test_empty_burst_returns_empty(self):
        ranked, selected = rank_burst([])
        assert ranked == []
        assert selected is None

    def test_single_acceptable_frame_selected(self):
        r = _make_report("frame-a", verdict="acceptable", composite_score=0.9)
        ranked, selected = rank_burst([r])
        assert selected == "frame-a"
        assert ranked[0].rank_in_burst == 1

    def test_single_rejected_frame_not_selected(self):
        r = _make_report("frame-a", verdict="reject", composite_score=0.3)
        ranked, selected = rank_burst([r])
        assert selected is None
        assert ranked[0].rank_in_burst == 1

    def test_best_frame_ranked_first(self):
        r1 = _make_report("low",  verdict="acceptable", composite_score=0.5)
        r2 = _make_report("high", verdict="acceptable", composite_score=0.9)
        ranked, selected = rank_burst([r1, r2])
        assert selected == "high"
        frame_ranks = {r.frame_id: r.rank_in_burst for r in ranked}
        assert frame_ranks["high"] == 1
        assert frame_ranks["low"]  == 2

    def test_acceptable_beats_warnings(self):
        r_ok   = _make_report("ok",   verdict="acceptable",             composite_score=0.6)
        r_warn = _make_report("warn", verdict="acceptable_with_warnings", composite_score=0.95)
        ranked, selected = rank_burst([r_warn, r_ok])
        # "acceptable" should win over "acceptable_with_warnings" regardless of score
        assert selected == "ok"

    def test_warnings_beats_reject(self):
        r_warn = _make_report("warn",   verdict="acceptable_with_warnings", composite_score=0.5)
        r_rej  = _make_report("reject", verdict="reject",                   composite_score=0.9)
        ranked, selected = rank_burst([r_rej, r_warn])
        assert selected == "warn"

    def test_all_rejected_returns_none(self):
        reports = [
            _make_report("r1", verdict="reject", composite_score=0.2),
            _make_report("r2", verdict="reject", composite_score=0.1),
        ]
        ranked, selected = rank_burst(reports)
        assert selected is None
        assert len(ranked) == 2

    def test_rank_in_burst_covers_all_frames(self):
        reports = [_make_report(f"f{i}", composite_score=float(i) / 5) for i in range(1, 6)]
        ranked, _ = rank_burst(reports)
        assigned_ranks = sorted(r.rank_in_burst for r in ranked)
        assert assigned_ranks == list(range(1, 6))

    def test_output_length_equals_input_length(self):
        reports = [_make_report(f"f{i}") for i in range(4)]
        ranked, _ = rank_burst(reports)
        assert len(ranked) == 4

    def test_capture_order_preserved_as_tiebreaker(self):
        """When two frames are identical, earlier capture index wins."""
        r1 = _make_report("first",  verdict="acceptable", composite_score=0.7)
        r2 = _make_report("second", verdict="acceptable", composite_score=0.7)
        _, selected = rank_burst([r1, r2])
        assert selected == "first"

    def test_original_frame_ids_preserved(self):
        ids = ["alpha", "beta", "gamma"]
        reports = [_make_report(fid, composite_score=0.6) for fid in ids]
        ranked, _ = rank_burst(reports)
        returned_ids = {r.frame_id for r in ranked}
        assert returned_ids == set(ids)

    def test_reports_are_not_mutated_in_place(self):
        """rank_burst must return new objects; originals unchanged."""
        r = _make_report("frame", composite_score=0.8)
        original_rank = r.rank_in_burst
        ranked, _ = rank_burst([r])
        assert r.rank_in_burst == original_rank   # original unchanged
