"""
Contrast analysis for Agent 2.

Two measures:
  1. Global RMS contrast — standard deviation of luminance over the whole frame.
     Captures overall dynamic range.
  2. ROI RMS contrast — same metric restricted to the forearm bounding box
     (passed in as an optional mask); more relevant for vein visibility.

Normalised score uses a soft-min so that either a globally flat image OR a
flat forearm ROI downgrades the score.
"""

import cv2
import numpy as np

from agents.agent2_quality.config import ContrastConfig
from agents.agent2_quality.schemas import ContrastMetrics


def _luma(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.float32)
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32)


def _rms(arr: np.ndarray) -> float:
    return float(arr.std())


def _normalise_rms(rms: float, reject_thr: float, warn_thr: float) -> float:
    """
    0 → rms near zero; 1 → rms well above warn_thr.
    Linear ramp from 0 at reject_thr to 1 at 2×warn_thr, then clamp.
    """
    if rms <= reject_thr:
        return 0.0
    upper = warn_thr * 2.0
    if rms >= upper:
        return 1.0
    return (rms - reject_thr) / max(upper - reject_thr, 1e-6)


def compute_contrast(
    image: np.ndarray,
    roi_mask: np.ndarray | None = None,
    cfg: ContrastConfig | None = None,
) -> ContrastMetrics:
    """
    Compute contrast metrics.

    Parameters
    ----------
    image:
        BGR/Gray uint8 image.  Not modified.
    roi_mask:
        Optional boolean/uint8 mask (same H×W) where 255 = forearm region.
        When supplied, an additional ROI-restricted RMS is computed.
    cfg:
        ContrastConfig; defaults to singleton settings.
    """
    if cfg is None:
        cfg = ContrastConfig()

    luma = _luma(image)
    rms_global = _rms(luma)
    score_global = _normalise_rms(rms_global, cfg.rms_reject_threshold, cfg.rms_warning_threshold)

    roi_rms: float | None = None
    score_roi = score_global  # fall back to global when no mask given

    if roi_mask is not None and roi_mask.any():
        roi_pixels = luma[roi_mask > 0]
        if roi_pixels.size >= 100:  # too few pixels → skip roi contrast
            roi_rms = float(roi_pixels.std())
            score_roi = _normalise_rms(
                roi_rms, cfg.rms_reject_threshold, cfg.rms_warning_threshold
            )

    # Combined score: soft-min (penalise if either is bad).
    normalised = float(np.clip(min(score_global, score_roi) * 0.7 + 0.3 * score_global, 0.0, 1.0))

    return ContrastMetrics(
        rms_contrast=rms_global,
        roi_rms_contrast=roi_rms,
        normalised_score=normalised,
    )
