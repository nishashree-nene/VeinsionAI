"""
Forearm ROI detection for Agent 2.

Strategy: skin-colour segmentation in YCrCb + HSV colour spaces,
morphological cleaning, largest-blob selection, elongation check.

We deliberately avoid deep models here to keep Agent 2 fast and dependency-
light.  The colour ranges cover Fitzpatrick I-VI by using a broad but
empirically validated YCrCb window (Chai & Ngan 1999, extended) and an HSV
window, combined with OR logic so dark-toned and light-toned skin both pass.

The forearm is assumed to be the dominant elongated skin-coloured object.
If the largest blob passes the elongation and minimum-area checks we return
its bounding box; otherwise we emit W_ROI_UNCERTAIN.

Returns
-------
ForearmROIMetrics with forearm_detected, forearm_fraction, elongation_ratio,
and roi_bbox (x, y, w, h).  Also returns the mask as a numpy array for
downstream callers (contrast, hair density).
"""

from __future__ import annotations

import cv2
import numpy as np

from agents.agent2_quality.config import ForearmROIConfig
from agents.agent2_quality.schemas import ForearmROIMetrics

# ---------------------------------------------------------------------------
# Skin colour ranges
# ---------------------------------------------------------------------------

# YCrCb (Y, Cr, Cb)
_YCRCB_LOWER = np.array([0,   133,  77], dtype=np.uint8)
_YCRCB_UPPER = np.array([255, 173, 127], dtype=np.uint8)

# HSV — broad skin hue window
_HSV_LOWER = np.array([0,  20,  40], dtype=np.uint8)
_HSV_UPPER = np.array([25, 255, 255], dtype=np.uint8)

# Morphological structuring element size for cleaning noise
_MORPH_CLOSE_K = 15
_MORPH_OPEN_K  = 7


def _skin_mask(image: np.ndarray) -> np.ndarray:
    """Return a uint8 binary mask where 255 = likely skin pixel."""
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    ycrcb  = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    hsv    = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    mask_y = cv2.inRange(ycrcb, _YCRCB_LOWER, _YCRCB_UPPER)
    mask_h = cv2.inRange(hsv,   _HSV_LOWER,   _HSV_UPPER)

    combined = cv2.bitwise_or(mask_y, mask_h)

    # Morphological clean-up
    close_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (_MORPH_CLOSE_K, _MORPH_CLOSE_K)
    )
    open_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (_MORPH_OPEN_K, _MORPH_OPEN_K)
    )
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, close_k)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  open_k)

    return combined


def _largest_blob(
    mask: np.ndarray,
) -> tuple[int, np.ndarray] | tuple[None, None]:
    """
    Find the largest connected component (excluding background label 0).

    Returns (area_px, component_mask) or (None, None) if no blob found.
    """
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    if n_labels <= 1:
        return None, None

    # stats columns: CC_STAT_LEFT, TOP, WIDTH, HEIGHT, AREA
    areas = stats[1:, cv2.CC_STAT_AREA]   # skip background label 0
    best_idx = int(np.argmax(areas)) + 1  # +1 because we skipped label 0
    blob_mask = (labels == best_idx).astype(np.uint8) * 255
    return int(areas[best_idx - 1]), blob_mask


def _bounding_box(
    blob_mask: np.ndarray,
) -> tuple[int, int, int, int]:
    """Return (x, y, w, h) tight bounding box of non-zero pixels."""
    coords = cv2.findNonZero(blob_mask)
    if coords is None:
        return 0, 0, blob_mask.shape[1], blob_mask.shape[0]
    x, y, w, h = cv2.boundingRect(coords)
    return x, y, w, h


def detect_forearm_roi(
    image: np.ndarray,
    cfg: ForearmROIConfig | None = None,
) -> tuple[ForearmROIMetrics, np.ndarray]:
    """
    Detect forearm ROI via skin-colour segmentation.

    Parameters
    ----------
    image:
        BGR uint8 image (H×W×3).  Not modified.
    cfg:
        ForearmROIConfig.

    Returns
    -------
    (ForearmROIMetrics, roi_mask)
        roi_mask is a uint8 H×W array; 255 inside the forearm blob, 0 outside.
        When detection fails roi_mask is all-zeros.
    """
    if cfg is None:
        cfg = ForearmROIConfig()

    h, w = image.shape[:2]
    total_pixels = h * w

    # Grayscale images have no colour info — treat as uncertain.
    if image.ndim == 2:
        empty_mask = np.zeros((h, w), dtype=np.uint8)
        return (
            ForearmROIMetrics(
                forearm_detected=False,
                forearm_fraction=0.0,
                elongation_ratio=0.0,
                roi_bbox=None,
            ),
            empty_mask,
        )

    mask = _skin_mask(image)
    area, blob_mask = _largest_blob(mask)

    if area is None or blob_mask is None:
        empty_mask = np.zeros((h, w), dtype=np.uint8)
        return (
            ForearmROIMetrics(
                forearm_detected=False,
                forearm_fraction=0.0,
                elongation_ratio=0.0,
                roi_bbox=None,
            ),
            empty_mask,
        )

    forearm_fraction = float(area / total_pixels)
    bx, by, bw, bh = _bounding_box(blob_mask)

    # Elongation: ratio of long side to short side of bounding box.
    long_side  = max(bw, bh)
    short_side = max(min(bw, bh), 1)
    elongation = long_side / short_side

    detected = (
        forearm_fraction >= cfg.min_forearm_fraction
        and elongation >= cfg.min_elongation_ratio
    )

    return (
        ForearmROIMetrics(
            forearm_detected=detected,
            forearm_fraction=forearm_fraction,
            elongation_ratio=elongation,
            roi_bbox=(bx, by, bw, bh),
        ),
        blob_mask,
    )
