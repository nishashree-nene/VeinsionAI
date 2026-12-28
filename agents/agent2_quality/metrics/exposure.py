"""
Exposure / brightness analysis for Agent 2.

We work in the luminance channel (Y from YCrCb) to be color-neutral.

Metrics produced:
  mean_luminance          overall brightness 0-255
  std_luminance           spread / dynamic range
  dark_pixel_fraction     fraction of pixels with luma < 10  (crushed blacks)
  bright_pixel_fraction   fraction of pixels with luma > 245 (blown highlights)
  normalised_score        0=bad, 1=ideal; penalises both extremes

The normalised score uses a trapezoidal membership function:
  score = 1.0 in the ideal band (warn_under .. warn_over)
  score = 0.0 outside the reject band
  linear ramp in between.
"""

import cv2
import numpy as np

from agents.agent2_quality.config import ExposureConfig
from agents.agent2_quality.schemas import ExposureMetrics

_DARK_LUMA_CUTOFF = 10
_BRIGHT_LUMA_CUTOFF = 245


def _luma_channel(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        bgr = image
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    return ycrcb[:, :, 0]


def _trapezoid_score(
    mean: float,
    under_reject: float,
    under_warn: float,
    over_warn: float,
    over_reject: float,
) -> float:
    """
    Trapezoid membership:
        mean ∈ [under_warn, over_warn]  → 1.0
        mean < under_reject             → 0.0
        mean > over_reject              → 0.0
        ramp between reject and warn boundaries.
    """
    if mean < under_reject or mean > over_reject:
        return 0.0
    if under_warn <= mean <= over_warn:
        return 1.0
    if mean < under_warn:
        span = under_warn - under_reject
        return (mean - under_reject) / max(span, 1e-6)
    # mean > over_warn
    span = over_reject - over_warn
    return (over_reject - mean) / max(span, 1e-6)


def compute_exposure(
    image: np.ndarray,
    cfg: ExposureConfig | None = None,
) -> ExposureMetrics:
    """
    Compute exposure metrics from a BGR/Gray image (uint8).

    Parameters
    ----------
    image:
        Source image.  Not modified.
    cfg:
        ExposureConfig; defaults to singleton settings.
    """
    if cfg is None:
        cfg = ExposureConfig()

    luma = _luma_channel(image).astype(np.float32)
    total = luma.size

    mean_luma = float(luma.mean())
    std_luma = float(luma.std())
    dark_frac = float((luma < _DARK_LUMA_CUTOFF).sum() / total)
    bright_frac = float((luma > _BRIGHT_LUMA_CUTOFF).sum() / total)

    # Composite normalised score: trapezoid on mean, penalise extremes.
    score_mean = _trapezoid_score(
        mean_luma,
        under_reject=cfg.underexposed_mean_threshold,
        under_warn=cfg.underexposed_warn_threshold,
        over_warn=cfg.overexposed_warn_threshold,
        over_reject=cfg.overexposed_mean_threshold,
    )

    # Additional penalty for saturated pixel fraction.
    sat_penalty = max(
        dark_frac / max(cfg.dark_pixel_fraction_reject, 1e-6),
        bright_frac / max(cfg.bright_pixel_fraction_reject, 1e-6),
    )
    sat_penalty = float(np.clip(sat_penalty, 0.0, 1.0))

    normalised = float(np.clip(score_mean * (1.0 - sat_penalty * 0.5), 0.0, 1.0))

    return ExposureMetrics(
        mean_luminance=mean_luma,
        std_luminance=std_luma,
        dark_pixel_fraction=dark_frac,
        bright_pixel_fraction=bright_frac,
        normalised_score=normalised,
    )
