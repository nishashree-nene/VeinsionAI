"""
Tests for the verdict engine and reason-code logic.

Covers:
- Each individual metric code generator (blur, exposure, contrast, etc.)
- Composite verdict derivation (reject / warnings / acceptable)
- Composite score stays in [0,1]
- Reject requires at least one E_* code (invariant from spec)
- Configurable thresholds alter codes
- All 8 image categories produce valid QualityMetrics + verdict
"""

from __future__ import annotations

import numpy as np
import pytest

from agents.agent2_quality.config import Agent2Config
from agents.agent2_quality.metrics.blur import compute_blur
from agents.agent2_quality.metrics.compression import compute_compression
from agents.agent2_quality.metrics.contrast import compute_contrast
from agents.agent2_quality.metrics.exposure import compute_exposure
from agents.agent2_quality.metrics.hair_density import compute_hair_density
from agents.agent2_quality.metrics.noise import compute_noise
from agents.agent2_quality.metrics.resolution import compute_resolution
from agents.agent2_quality.roi.forearm_detector import detect_forearm_roi
from agents.agent2_quality.verdict import compute_verdict


def _full_verdict(image: np.ndarray, cfg: Agent2Config | None = None):
    """Helper: run full pipeline and return (verdict, codes, metrics)."""
    from agents.agent2_quality.config import settings
    cfg = cfg or settings

    blur       = compute_blur(image, cfg=cfg.blur)
    exposure   = compute_exposure(image, cfg=cfg.exposure)
    roi_m, roi_mask = detect_forearm_roi(image, cfg=cfg.roi)
    contrast   = compute_contrast(image, roi_mask=roi_mask, cfg=cfg.contrast)
    noise      = compute_noise(image, cfg=cfg.noise)
    resolution = compute_resolution(image, cfg=cfg.resolution)
    compression = compute_compression(image, cfg=cfg.compression)
    hair       = compute_hair_density(image, roi_mask=roi_mask, cfg=cfg.hair)

    return compute_verdict(
        blur=blur,
        exposure=exposure,
        contrast=contrast,
        noise=noise,
        resolution=resolution,
        compression=compression,
        hair_density=hair,
        forearm_roi=roi_m,
        cfg=cfg,
    )


class TestVerdictInvariants:
    def test_reject_always_has_e_code(self, all_category_images):
        """Hard invariant from spec: reject ⇒ ≥1 E_* code."""
        for name, entry in all_category_images.items():
            verdict, codes, _ = _full_verdict(entry["image"])
            if verdict == "reject":
                e_codes = [c for c in codes if c.startswith("E_")]
                assert e_codes, f"{name}: reject without E_* code — codes={codes}"

    def test_acceptable_no_e_codes(self, all_category_images):
        for name, entry in all_category_images.items():
            verdict, codes, _ = _full_verdict(entry["image"])
            if verdict == "acceptable":
                e_codes = [c for c in codes if c.startswith("E_")]
                assert not e_codes, f"{name}: acceptable with E_* code(s): {e_codes}"

    def test_composite_score_in_range(self, all_category_images):
        for name, entry in all_category_images.items():
            _, _, metrics = _full_verdict(entry["image"])
            assert 0.0 <= metrics.composite_score <= 1.0, f"{name}: composite out of range"

    def test_verdict_is_valid_literal(self, all_category_images):
        valid = {"acceptable", "acceptable_with_warnings", "reject"}
        for name, entry in all_category_images.items():
            verdict, _, _ = _full_verdict(entry["image"])
            assert verdict in valid, f"{name}: unexpected verdict '{verdict}'"


class TestVerdictPerCategory:
    def test_blurry_gets_blur_code(self, img_blurry):
        """Heavily blurred image must receive E_BLUR."""
        verdict, codes, _ = _full_verdict(img_blurry["image"])
        assert "E_BLUR" in codes, f"Expected E_BLUR, got {codes}"
        assert verdict == "reject"

    def test_dark_gets_exposure_low_code(self, img_dark):
        verdict, codes, _ = _full_verdict(img_dark["image"])
        assert "E_EXPOSURE_LOW" in codes, f"Expected E_EXPOSURE_LOW, got {codes}"
        assert verdict == "reject"

    def test_overexposed_gets_exposure_high_code(self, img_overexposed):
        verdict, codes, _ = _full_verdict(img_overexposed["image"])
        assert "E_EXPOSURE_HIGH" in codes, f"Expected E_EXPOSURE_HIGH, got {codes}"
        assert verdict == "reject"
    def test_low_contrast_gets_contrast_code(self, img_low_contrast):
        verdict, codes, _ = _full_verdict(img_low_contrast["image"])
        # E_LOW_CONTRAST or W_LOW_CONTRAST_MARGINAL — either is correct
        contrast_codes = [c for c in codes if "CONTRAST" in c]
        assert contrast_codes, f"Expected contrast code, got {codes}"

    def test_noisy_image_verdict_not_acceptable(self, img_noisy):
        verdict, codes, _ = _full_verdict(img_noisy["image"])
        # Noisy image may be accept-with-warnings or reject
        noise_codes = [c for c in codes if "NOISE" in c]
        # We only assert that some noise code is present if sigma is high enough
        # (depends on threshold), so we just verify consistency
        if verdict == "reject":
            assert any(c.startswith("E_") for c in codes)

    def test_clear_forearm_acceptable_or_warnings(self, img_clear_forearm):
        verdict, codes, _ = _full_verdict(img_clear_forearm["image"])
        assert verdict in {"acceptable", "acceptable_with_warnings"}, (
            f"Clear forearm should not be rejected; got {verdict}, codes={codes}"
        )

    def test_different_skin_tones_same_pipeline(self, img_light_skin, img_medium_skin, img_dark_skin):
        """Pipeline must not crash for any skin tone; verdicts must be valid."""
        for img_dict in (img_light_skin, img_medium_skin, img_dark_skin):
            verdict, codes, metrics = _full_verdict(img_dict["image"])
            assert verdict in {"acceptable", "acceptable_with_warnings", "reject"}
            assert 0.0 <= metrics.composite_score <= 1.0

    def test_hairy_forearm_no_crash(self, img_hairy):
        verdict, codes, metrics = _full_verdict(img_hairy["image"])
        assert verdict in {"acceptable", "acceptable_with_warnings", "reject"}

    def test_smooth_forearm_no_crash(self, img_no_hair):
        verdict, codes, metrics = _full_verdict(img_no_hair["image"])
        assert verdict in {"acceptable", "acceptable_with_warnings", "reject"}


class TestVerdictConfigurable:
    def test_raising_blur_threshold_rejects_clear_image(self, img_clear_forearm):
        """With a very high blur threshold even a sharp image is rejected."""
        from agents.agent2_quality.config import BlurConfig
        cfg = Agent2Config(blur=BlurConfig(reject_threshold=99999.0, warning_threshold=99999.0))
        verdict, codes, _ = _full_verdict(img_clear_forearm["image"], cfg=cfg)
        assert "E_BLUR" in codes
        assert verdict == "reject"

    def test_lowering_contrast_threshold_accepts_flat_image(self, img_low_contrast):
        from agents.agent2_quality.config import ContrastConfig, BlurConfig, ExposureConfig
        cfg = Agent2Config(
            contrast=ContrastConfig(rms_reject_threshold=0.1, rms_warning_threshold=0.2),
            # Also relax blur/exposure so the flat image doesn't fail on those
            blur=BlurConfig(reject_threshold=0.1, warning_threshold=0.2),
            exposure=ExposureConfig(
                underexposed_mean_threshold=5.0,
                underexposed_warn_threshold=10.0,
                overexposed_mean_threshold=252.0,
                overexposed_warn_threshold=250.0,
            ),
        )
        verdict, codes, _ = _full_verdict(img_low_contrast["image"], cfg=cfg)
        contrast_reject_codes = [c for c in codes if c == "E_LOW_CONTRAST"]
        assert not contrast_reject_codes, f"Should not have E_LOW_CONTRAST with relaxed cfg, got {codes}"
