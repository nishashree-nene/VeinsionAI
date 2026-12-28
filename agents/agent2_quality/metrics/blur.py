"""
Blur / sharpness detection for Agent 2.

Method: variance of the Laplacian on a luminance image.
A higher variance means more edges → sharper.  Low variance = blurry.

The raw score is not directly interpretable across different resolutions,
so we also expose a normalised 0-1 score using a soft sigmoid centred at
the warning threshold so that:
  - score ≈ 0   when laplacian_variance  ≈ 0  (very blurry)
  - score ≈ 0.5 when at the warning threshold
  - score ≈ 1   when well above the reject threshold (sharp)

We pre-downscale to `compute_max_dim` to make the metric resolution-invariant.
"""

import cv2
import numpy as np

from agents.agent2_quality.config import BlurConfig
from agents.agent2_quality.schemas import BlurMetrics


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Convert BGR / BGRA / Gray to 8-bit grayscale."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _downscale(gray: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = gray.shape[:2]
    long_side = max(h, w)
    if long_side <= max_dim:
        return gray
    scale = max_dim / long_side
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    return cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _normalise(variance: float, reject_thr: float, warning_thr: float) -> float:
    """
    Sigmoid-like normalisation centred at reject_thr:
      variance=reject_thr  → 0.50  (boundary)
      variance=warning_thr → ~0.70 (with defaults 30 / 50)
      variance≥3×warn      → ~0.99 (sharp)
      low variance (<reject_thr) → approaches 0
    """
    # Use a logistic curve: f(x) = 1 / (1 + exp(-k*(x - mid)))
    # We want f(reject_thr) ≈ 0.50 → mid = reject_thr
    # and f(warning_thr*3)  ≈ 0.90 → tune k accordingly.
    mid = reject_thr
    # k chosen so that the curve passes through ~0.9 at 3×warning_thr
    k = 5.0 / max(warning_thr * 3 - mid, 1e-6)
    score = 1.0 / (1.0 + np.exp(-k * (variance - mid)))
    return float(np.clip(score, 0.0, 1.0))


def compute_blur(
    image: np.ndarray,
    cfg: BlurConfig | None = None,
) -> BlurMetrics:
    """
    Compute sharpness metrics from a BGR/Gray image (H×W×C uint8).

    Parameters
    ----------
    image:
        Input image array.  Must not be modified.
    cfg:
        BlurConfig instance; defaults to singleton settings.

    Returns
    -------
    BlurMetrics with laplacian_variance and normalised_score.
    """
    if cfg is None:
        cfg = BlurConfig()

    gray = _to_gray(image)
    small = _downscale(gray, cfg.compute_max_dim)

    # Variance of Laplacian
    lap = cv2.Laplacian(small, cv2.CV_64F)
    variance = float(lap.var())

    normalised = _normalise(variance, cfg.reject_threshold, cfg.warning_threshold)
    return BlurMetrics(laplacian_variance=variance, normalised_score=normalised)
