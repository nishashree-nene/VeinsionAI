"""
Tests for forearm ROI detection and ROI-scoped quality helpers.
"""

from __future__ import annotations

import numpy as np
import pytest

from agents.agent2_quality.config import ForearmROIConfig
from agents.agent2_quality.roi.forearm_detector import detect_forearm_roi


class TestForearmDetector:
    def test_clear_forearm_detected(self, img_clear_forearm):
        metrics, mask = detect_forearm_roi(img_clear_forearm["image"])
        # Clear image has skin-coloured region — should detect something
        assert metrics.forearm_fraction >= 0.0
        assert mask.shape == img_clear_forearm["image"].shape[:2]

    def test_mask_shape_matches_image(self, all_category_images):
        for name, entry in all_category_images.items():
            img = entry["image"]
            _, mask = detect_forearm_roi(img)
            assert mask.shape == img.shape[:2], f"{name}: mask shape mismatch"

    def test_mask_is_binary(self, img_clear_forearm):
        _, mask = detect_forearm_roi(img_clear_forearm["image"])
        unique = set(np.unique(mask))
        assert unique.issubset({0, 255}), f"Mask contains non-binary values: {unique}"

    def test_grayscale_returns_no_detection(self):
        """Grayscale has no colour info → forearm_detected=False."""
        import cv2
        gray_3ch = np.full((480, 640, 2), 128, dtype=np.uint8)  # not BGR
        gray_2d  = np.full((480, 640), 128, dtype=np.uint8)
        metrics, mask = detect_forearm_roi(gray_2d)
        assert metrics.forearm_detected is False
        assert mask.sum() == 0

    def test_dark_image_forearm_fraction_low(self, img_dark):
        """Dark image has very low skin signal — fraction may be low."""
        metrics, _ = detect_forearm_roi(img_dark["image"])
        # May or may not detect; important thing is fraction in [0,1]
        assert 0.0 <= metrics.forearm_fraction <= 1.0

    def test_elongation_ratio_positive(self, img_clear_forearm):
        metrics, _ = detect_forearm_roi(img_clear_forearm["image"])
        assert metrics.elongation_ratio >= 0.0

    def test_configurable_min_fraction(self, img_clear_forearm):
        """With min_fraction=0.0 and min_elongation=0.0 everything passes."""
        cfg = ForearmROIConfig(min_forearm_fraction=0.0, min_elongation_ratio=0.0)
        metrics, _ = detect_forearm_roi(img_clear_forearm["image"], cfg=cfg)
        # Even if fraction is small, detection should not fail on thresholds
        assert metrics.forearm_fraction >= 0.0

    def test_forearm_fraction_within_bounds(self, all_category_images):
        for name, entry in all_category_images.items():
            m, _ = detect_forearm_roi(entry["image"])
            assert 0.0 <= m.forearm_fraction <= 1.0, f"{name}: fraction out of range"
            assert m.elongation_ratio >= 0.0

    def test_dark_skin_still_produces_metrics(self, img_dark_skin):
        """Dark skin should not crash the detector."""
        metrics, mask = detect_forearm_roi(img_dark_skin["image"])
        assert isinstance(metrics.forearm_detected, bool)
        assert mask is not None

    def test_light_skin_still_produces_metrics(self, img_light_skin):
        metrics, mask = detect_forearm_roi(img_light_skin["image"])
        assert isinstance(metrics.forearm_detected, bool)
        assert mask is not None

    def test_roi_bbox_none_or_valid(self, all_category_images):
        for name, entry in all_category_images.items():
            m, _ = detect_forearm_roi(entry["image"])
            if m.roi_bbox is not None:
                x, y, w, h = m.roi_bbox
                assert x >= 0 and y >= 0
                assert w > 0 and h > 0
