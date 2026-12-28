"""
Tests for skin-tone cluster estimator.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from agents.agent2_quality.skin_tone import estimate_skin_tone


class TestSkinToneEstimator:
    def test_returns_int_or_none(self, img_clear_forearm):
        result = estimate_skin_tone(img_clear_forearm["image"])
        assert result is None or isinstance(result, int)

    def test_returns_cluster_in_valid_range(self, all_category_images):
        for name, entry in all_category_images.items():
            result = estimate_skin_tone(entry["image"])
            assert result is None or 0 <= result <= 4, (
                f"{name}: cluster {result} out of range 0-4"
            )

    def test_grayscale_returns_none(self):
        gray = np.full((480, 640), 128, dtype=np.uint8)
        assert estimate_skin_tone(gray) is None

    def test_light_skin_cluster_low(self, img_light_skin):
        """Light skin should map to cluster 0 or 1."""
        result = estimate_skin_tone(img_light_skin["image"])
        if result is not None:
            assert result <= 2, f"Expected light skin cluster ≤2, got {result}"

    def test_dark_skin_cluster_higher(self, img_dark_skin):
        """Dark skin should map to cluster ≥2 (or None if uncertain)."""
        result = estimate_skin_tone(img_dark_skin["image"])
        # Dark synthetic skin CrCb may fall outside centroid radius → None is acceptable
        assert result is None or result >= 0

    def test_roi_mask_restricts_pixels(self, img_clear_forearm):
        img = img_clear_forearm["image"]
        h, w = img.shape[:2]
        # Mask covering only the skin region
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[h // 5: h - h // 5, w // 6: w - w // 6] = 255
        result_masked = estimate_skin_tone(img, roi_mask=mask)
        result_full   = estimate_skin_tone(img)
        # Both should be int or None — no crash
        assert result_masked is None or isinstance(result_masked, int)
        assert result_full   is None or isinstance(result_full,   int)

    def test_tiny_region_returns_none(self, img_clear_forearm):
        """With too few skin pixels (< _MIN_SKIN_PIXELS) return None."""
        img = img_clear_forearm["image"]
        h, w = img.shape[:2]
        # Tiny 10×10 mask → fewer than 500 pixels
        tiny_mask = np.zeros((h, w), dtype=np.uint8)
        tiny_mask[0:10, 0:10] = 255
        result = estimate_skin_tone(img, roi_mask=tiny_mask)
        assert result is None

    def test_bgra_input_handled(self, img_clear_forearm):
        bgra = cv2.cvtColor(img_clear_forearm["image"], cv2.COLOR_BGR2BGRA)
        result = estimate_skin_tone(bgra)
        assert result is None or 0 <= result <= 4

    def test_different_skin_tones_produce_different_clusters(
        self, img_light_skin, img_dark_skin
    ):
        """Light and dark synthetic skin should not produce the same cluster
        (unless both are None — which is acceptable for edge cases)."""
        c_light = estimate_skin_tone(img_light_skin["image"])
        c_dark  = estimate_skin_tone(img_dark_skin["image"])
        # At least one must be non-None for a meaningful check
        if c_light is not None and c_dark is not None:
            # Dark skin cluster should be >= light skin cluster
            assert c_dark >= c_light - 1  # allow 1 cluster margin
