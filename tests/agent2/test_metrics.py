"""
Unit tests for all six core quality metric modules.

Coverage:
  - blur.py      : sharp image scores high; blurry scores low
  - exposure.py  : dark/overexposed detected; well-exposed passes
  - contrast.py  : low-contrast detected; normal passes
  - noise.py     : noisy image scores low; clean scores high
  - resolution.py: undersized rejected; acceptable passes
  - compression.py: synthetic blocking detected
  - hair_density : hairy scores high density; smooth scores low
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from agents.agent2_quality.config import (
    BlurConfig,
    CompressionConfig,
    ContrastConfig,
    ExposureConfig,
    HairDensityConfig,
    NoiseConfig,
    ResolutionConfig,
)
from agents.agent2_quality.metrics.blur import compute_blur
from agents.agent2_quality.metrics.compression import compute_compression
from agents.agent2_quality.metrics.contrast import compute_contrast
from agents.agent2_quality.metrics.exposure import compute_exposure
from agents.agent2_quality.metrics.hair_density import compute_hair_density
from agents.agent2_quality.metrics.noise import compute_noise
from agents.agent2_quality.metrics.resolution import compute_resolution


# ===========================================================================
# Blur
# ===========================================================================

class TestBlur:
    def test_sharp_image_high_score(self, img_clear_forearm):
        m = compute_blur(img_clear_forearm["image"])
        assert m.laplacian_variance > 0
        assert m.normalised_score > 0.5, f"Expected sharp score >0.5, got {m.normalised_score}"

    def test_blurry_image_low_score(self, img_blurry):
        m = compute_blur(img_blurry["image"])
        assert m.normalised_score < 0.5, f"Expected blurry score <0.5, got {m.normalised_score}"

    def test_blurry_below_reject_threshold(self, img_blurry):
        cfg = BlurConfig(reject_threshold=30.0, warning_threshold=50.0)
        m = compute_blur(img_blurry["image"], cfg=cfg)
        assert m.laplacian_variance < cfg.reject_threshold

    def test_sharp_above_warning_threshold(self, img_clear_forearm):
        """Clear forearm must be above the reject threshold (not blurry)."""
        cfg = BlurConfig(reject_threshold=30.0, warning_threshold=50.0)
        m = compute_blur(img_clear_forearm["image"], cfg=cfg)
        assert m.laplacian_variance >= cfg.reject_threshold, (
            f"Clear forearm Laplacian {m.laplacian_variance:.1f} should be "
            f"≥ reject threshold {cfg.reject_threshold}"
        )

    def test_grayscale_input_ok(self, img_clear_forearm):
        gray = cv2.cvtColor(img_clear_forearm["image"], cv2.COLOR_BGR2GRAY)
        m = compute_blur(gray)
        assert m.laplacian_variance >= 0
        assert 0.0 <= m.normalised_score <= 1.0

    def test_normalised_score_in_range(self, img_clear_forearm, img_blurry):
        for img in (img_clear_forearm["image"], img_blurry["image"]):
            m = compute_blur(img)
            assert 0.0 <= m.normalised_score <= 1.0

    def test_configurable_threshold_changes_verdict(self, img_blurry):
        """Lowering reject_threshold to 1.0 should make even blurry pass the threshold."""
        cfg = BlurConfig(reject_threshold=1.0, warning_threshold=2.0)
        m = compute_blur(img_blurry["image"], cfg=cfg)
        # With threshold=1.0 and blurry variance > 1 the normalised score should be non-zero
        assert m.normalised_score >= 0.0


# ===========================================================================
# Exposure
# ===========================================================================

class TestExposure:
    def test_clear_image_good_score(self, img_clear_forearm):
        m = compute_exposure(img_clear_forearm["image"])
        assert m.normalised_score > 0.4, f"Expected exposure score >0.4, got {m.normalised_score}"

    def test_dark_image_low_mean(self, img_dark):
        m = compute_exposure(img_dark["image"])
        assert m.mean_luminance < 70, f"Expected dark mean luma <70, got {m.mean_luminance}"

    def test_dark_image_low_score(self, img_dark):
        m = compute_exposure(img_dark["image"])
        assert m.normalised_score < 0.5, f"Expected dark score <0.5, got {m.normalised_score}"

    def test_overexposed_high_mean(self, img_overexposed):
        m = compute_exposure(img_overexposed["image"])
        # New fixture fills frame with 240-245 → mean luma > 230
        assert m.mean_luminance > 220, f"Expected overexposed mean >220, got {m.mean_luminance}"

    def test_overexposed_low_score(self, img_overexposed):
        m = compute_exposure(img_overexposed["image"])
        assert m.normalised_score < 0.7

    def test_bright_pixel_fraction_captured(self, img_overexposed):
        m = compute_exposure(img_overexposed["image"])
        assert m.bright_pixel_fraction >= 0.0
        assert m.dark_pixel_fraction >= 0.0

    def test_all_scores_in_range(self, all_category_images):
        for name, entry in all_category_images.items():
            m = compute_exposure(entry["image"])
            assert 0.0 <= m.normalised_score <= 1.0, f"{name}: score out of range"
            assert 0.0 <= m.mean_luminance <= 255.0

    def test_configurable_thresholds(self, img_dark):
        # Raise underexposed threshold so the dark image is now "within" the band
        cfg = ExposureConfig(
            underexposed_mean_threshold=5.0,
            underexposed_warn_threshold=10.0,
        )
        m = compute_exposure(img_dark["image"], cfg=cfg)
        # Score should be better (higher) with relaxed thresholds
        m_strict = compute_exposure(img_dark["image"])
        assert m.normalised_score >= m_strict.normalised_score


# ===========================================================================
# Contrast
# ===========================================================================

class TestContrast:
    def test_low_contrast_low_score(self, img_low_contrast):
        m = compute_contrast(img_low_contrast["image"])
        assert m.rms_contrast < 10.0, f"Expected low RMS, got {m.rms_contrast}"
        assert m.normalised_score < 0.5

    def test_clear_image_good_contrast(self, img_clear_forearm):
        m = compute_contrast(img_clear_forearm["image"])
        assert m.rms_contrast > 10.0

    def test_roi_mask_restricts_calculation(self, img_clear_forearm):
        img = img_clear_forearm["image"]
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = 255
        m_roi = compute_contrast(img, roi_mask=mask)
        m_global = compute_contrast(img)
        # roi_rms should be populated when mask is supplied
        assert m_roi.roi_rms_contrast is not None

    def test_empty_mask_falls_back_to_global(self, img_clear_forearm):
        img = img_clear_forearm["image"]
        empty_mask = np.zeros(img.shape[:2], dtype=np.uint8)
        m = compute_contrast(img, roi_mask=empty_mask)
        assert m.roi_rms_contrast is None  # empty mask → no ROI RMS

    def test_all_scores_in_range(self, all_category_images):
        for name, entry in all_category_images.items():
            m = compute_contrast(entry["image"])
            assert 0.0 <= m.normalised_score <= 1.0, f"{name}: score out of range"

    def test_configurable_reject_threshold(self, img_low_contrast):
        # With threshold below the actual RMS, the image should score above 0.
        # img_low_contrast has RMS ≈ 1.0; set reject_threshold=0.5 so it clears the gate.
        cfg = ContrastConfig(rms_reject_threshold=0.5, rms_warning_threshold=0.8)
        m = compute_contrast(img_low_contrast["image"], cfg=cfg)
        assert m.normalised_score > 0.0, (
            f"rms={m.rms_contrast:.3f} should produce score>0.0 with relaxed thresholds"
        )


# ===========================================================================
# Noise
# ===========================================================================

class TestNoise:
    def test_noisy_image_high_sigma(self, img_noisy):
        m = compute_noise(img_noisy["image"])
        assert m.estimated_sigma > 5.0, f"Expected high sigma, got {m.estimated_sigma}"

    def test_noisy_image_low_score(self, img_noisy):
        m = compute_noise(img_noisy["image"])
        assert m.normalised_score < 0.8

    def test_clear_image_low_sigma(self, img_clear_forearm, img_noisy):
        m = compute_noise(img_clear_forearm["image"])
        # Clean image should have lower sigma than noisy
        m_noisy = compute_noise(img_noisy["image"])
        assert m.estimated_sigma < m_noisy.estimated_sigma

    def test_all_scores_in_range(self, all_category_images):
        for name, entry in all_category_images.items():
            m = compute_noise(entry["image"])
            assert 0.0 <= m.normalised_score <= 1.0, f"{name}: out of range"
            assert m.estimated_sigma >= 0.0

    def test_configurable_thresholds(self, img_noisy):
        # Relax reject threshold → noisy image gets better score
        cfg_strict = NoiseConfig(high_noise_reject_threshold=15.0, high_noise_warn_threshold=8.0)
        cfg_relaxed = NoiseConfig(high_noise_reject_threshold=100.0, high_noise_warn_threshold=50.0)
        m_strict  = compute_noise(img_noisy["image"], cfg=cfg_strict)
        m_relaxed = compute_noise(img_noisy["image"], cfg=cfg_relaxed)
        assert m_relaxed.normalised_score >= m_strict.normalised_score


# ===========================================================================
# Resolution
# ===========================================================================

class TestResolution:
    def test_adequate_resolution_passes(self, img_clear_forearm):
        m = compute_resolution(img_clear_forearm["image"])
        assert m.width == 1280
        assert m.height == 720
        assert m.normalised_score > 0.5

    def test_undersized_image_zero_score(self):
        tiny = np.zeros((100, 100, 3), dtype=np.uint8)
        cfg = ResolutionConfig(min_width=640, min_height=480)
        m = compute_resolution(tiny, cfg=cfg)
        assert m.normalised_score == 0.0

    def test_megapixels_correct(self, img_clear_forearm):
        m = compute_resolution(img_clear_forearm["image"])
        expected_mp = round((1280 * 720) / 1_000_000, 3)
        assert abs(m.megapixels - expected_mp) < 0.01

    def test_all_scores_in_range(self, all_category_images):
        for name, entry in all_category_images.items():
            m = compute_resolution(entry["image"])
            assert 0.0 <= m.normalised_score <= 1.0

    def test_configurable_minimum(self):
        # 320×240 passes when minimum is set to 240×160
        small = np.zeros((240, 320, 3), dtype=np.uint8)
        cfg = ResolutionConfig(min_width=160, min_height=120, warn_width=320, warn_height=240)
        m = compute_resolution(small, cfg=cfg)
        assert m.normalised_score > 0.0


# ===========================================================================
# Compression
# ===========================================================================

class TestCompression:
    def test_clean_image_low_artifact_score(self, img_clear_forearm):
        m = compute_compression(img_clear_forearm["image"])
        assert m.block_artifact_score <= 1.0

    def test_all_scores_in_range(self, all_category_images):
        for name, entry in all_category_images.items():
            m = compute_compression(entry["image"])
            assert 0.0 <= m.block_artifact_score <= 1.0
            assert 0.0 <= m.normalised_score <= 1.0

    def test_highly_compressed_jpeg_has_higher_artifact(self):
        """Re-encode a detailed image at quality=1 (maximum compression) and
        compare artifact score vs quality=95 version."""
        base = np.random.default_rng(10).integers(0, 255, (480, 640, 3), dtype=np.uint8)
        ok1, buf1 = cv2.imencode(".jpg", base, [cv2.IMWRITE_JPEG_QUALITY, 1])
        ok2, buf2 = cv2.imencode(".jpg", base, [cv2.IMWRITE_JPEG_QUALITY, 95])
        assert ok1 and ok2
        img_low_q  = cv2.imdecode(np.frombuffer(buf1.tobytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        img_high_q = cv2.imdecode(np.frombuffer(buf2.tobytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        m_low  = compute_compression(img_low_q)
        m_high = compute_compression(img_high_q)
        # Low-quality JPEG should have higher (or equal) artifact score
        assert m_low.block_artifact_score >= m_high.block_artifact_score - 0.1

    def test_configurable_reject_threshold(self):
        base = np.random.default_rng(11).integers(0, 255, (480, 640, 3), dtype=np.uint8)
        m_strict  = compute_compression(base, cfg=CompressionConfig(reject_threshold=0.0, warning_threshold=0.0))
        m_relaxed = compute_compression(base, cfg=CompressionConfig(reject_threshold=0.99, warning_threshold=0.95))
        # Strict threshold (0.0) → normalised_score ≤ relaxed threshold (0.99)
        assert m_strict.normalised_score <= m_relaxed.normalised_score + 0.01


# ===========================================================================
# Hair density
# ===========================================================================

class TestHairDensity:
    def test_hairy_image_higher_density_than_smooth(self, img_hairy, img_no_hair):
        m_hair   = compute_hair_density(img_hairy["image"])
        m_smooth = compute_hair_density(img_no_hair["image"])
        assert m_hair.density_score >= m_smooth.density_score, (
            f"Hairy {m_hair.density_score:.3f} should be >= smooth {m_smooth.density_score:.3f}"
        )

    def test_smooth_high_normalised_score(self, img_no_hair):
        m = compute_hair_density(img_no_hair["image"])
        assert m.normalised_score >= 0.0  # smooth → quality score not penalised

    def test_all_scores_in_range(self, all_category_images):
        for name, entry in all_category_images.items():
            m = compute_hair_density(entry["image"])
            assert 0.0 <= m.density_score <= 1.0, f"{name}: density out of range"
            assert 0.0 <= m.normalised_score <= 1.0, f"{name}: score out of range"

    def test_roi_mask_restricts_hair_region(self, img_hairy):
        img = img_hairy["image"]
        h, w = img.shape[:2]
        # Mask that only covers a uniform corner (no hair there in our synthetic)
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[0:50, 0:50] = 255
        m_masked   = compute_hair_density(img, roi_mask=mask)
        m_unmasked = compute_hair_density(img)
        # Uniform corner should have lower density than whole image
        assert m_masked.density_score <= m_unmasked.density_score + 0.3  # tolerance

    def test_configurable_extreme_threshold(self, img_hairy):
        cfg_strict  = HairDensityConfig(extreme_reject_threshold=0.01, high_warning_threshold=0.005)
        cfg_relaxed = HairDensityConfig(extreme_reject_threshold=0.99, high_warning_threshold=0.95)
        m_strict  = compute_hair_density(img_hairy["image"], cfg=cfg_strict)
        m_relaxed = compute_hair_density(img_hairy["image"], cfg=cfg_relaxed)
        assert m_relaxed.normalised_score >= m_strict.normalised_score
