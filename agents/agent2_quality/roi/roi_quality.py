"""
ROI-scoped quality re-assessment helpers.

Once the forearm ROI mask is known, callers can pass it to contrast and hair
density metrics for region-restricted scores.  This module just provides a
clean helper that assembles those restricted metrics given the mask.

It is kept separate from forearm_detector.py so the two concerns stay
independently testable.
"""

from __future__ import annotations

import numpy as np

from agents.agent2_quality.config import Agent2Config
from agents.agent2_quality.metrics.contrast import compute_contrast
from agents.agent2_quality.metrics.hair_density import compute_hair_density
from agents.agent2_quality.schemas import ContrastMetrics, HairDensityMetrics


def roi_contrast(
    image: np.ndarray,
    roi_mask: np.ndarray,
    cfg: Agent2Config | None = None,
) -> ContrastMetrics:
    """
    Compute contrast metrics restricted to the forearm ROI mask.

    Falls back to global contrast if the mask is empty or None.
    """
    from agents.agent2_quality.config import settings as _settings

    effective_cfg = cfg or _settings
    return compute_contrast(image, roi_mask=roi_mask, cfg=effective_cfg.contrast)


def roi_hair_density(
    image: np.ndarray,
    roi_mask: np.ndarray,
    cfg: Agent2Config | None = None,
) -> HairDensityMetrics:
    """
    Estimate hair density restricted to the forearm ROI mask.
    """
    from agents.agent2_quality.config import settings as _settings

    effective_cfg = cfg or _settings
    return compute_hair_density(image, roi_mask=roi_mask, cfg=effective_cfg.hair)
