"""
Resolution validation for Agent 2.

Checks that frame dimensions meet minimum requirements.
No complex computation needed — just dimension comparison plus a
normalised score so the composite scorer can weight it.
"""

import numpy as np

from agents.agent2_quality.config import ResolutionConfig
from agents.agent2_quality.schemas import ResolutionMetrics


def _normalise_resolution(w: int, h: int, cfg: ResolutionConfig) -> float:
    """
    Score based on min dimension vs thresholds.
      < min_width / min_height     → 0.0
      >= warn_width / warn_height  → 1.0
      linear ramp in between.
    """
    min_dim = min(w, h)
    min_thr = min(cfg.min_width, cfg.min_height)
    warn_thr = min(cfg.warn_width, cfg.warn_height)

    if min_dim <= min_thr:
        return 0.0
    if min_dim >= warn_thr:
        return 1.0
    return (min_dim - min_thr) / max(warn_thr - min_thr, 1)


def compute_resolution(
    image: np.ndarray,
    cfg: ResolutionConfig | None = None,
) -> ResolutionMetrics:
    """
    Compute resolution metrics from the image shape.

    Parameters
    ----------
    image:
        Any uint8 image (H×W or H×W×C).  Not modified.
    cfg:
        ResolutionConfig; defaults to singleton settings.
    """
    if cfg is None:
        cfg = ResolutionConfig()

    h, w = image.shape[:2]
    mp = (w * h) / 1_000_000.0
    normalised = _normalise_resolution(w, h, cfg)

    return ResolutionMetrics(
        width=w,
        height=h,
        megapixels=round(mp, 3),
        normalised_score=normalised,
    )
