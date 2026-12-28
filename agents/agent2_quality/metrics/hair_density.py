"""
Hair density estimation for Agent 2.

Method: multi-orientation Gabor filter bank energy.

Hair fibres appear as thin, oriented, high-frequency structures.  A bank of
Gabor filters tuned to frequencies and orientations typical of hair detects
this energy.  The mean response across all orientations, normalised to the
local gradient energy, gives a hair-density proxy.

We work in the green channel (most neutral to skin tone, sensitive to dark
hair structures) restricted to the forearm ROI when available.

Design decisions
----------------
- 6 orientations, 0°–150° in 30° steps.
- Gabor lambda (wavelength) tuned to 2–4 pixel period hair fibres on
  typical captured forearm crops.
- We average Gabor energies and normalise by local gradient std to decouple
  the response from overall image brightness, making the score more robust
  across skin tones.
- Score is 0-1: 0 = no hair-like structure, 1 = fully covered.
"""

import cv2
import numpy as np

from agents.agent2_quality.config import HairDensityConfig
from agents.agent2_quality.schemas import HairDensityMetrics

# Gabor bank parameters.
_ORIENTATIONS = 6                       # number of orientations
_LAMBDA = 4.0                           # wavelength (px) — tuned to thin hair fibres
_SIGMA = 2.0                            # Gaussian envelope std
_GAMMA = 0.5                            # spatial aspect ratio
_PSI = 0.0                              # phase offset
_KSIZE = 15                             # kernel size (must be odd)

# Downscale to this long-side before filter bank to keep runtime bounded.
_MAX_DIM = 512


def _build_gabor_bank() -> list[np.ndarray]:
    kernels = []
    for i in range(_ORIENTATIONS):
        theta = np.pi * i / _ORIENTATIONS
        k = cv2.getGaborKernel(
            (_KSIZE, _KSIZE), _SIGMA, theta, _LAMBDA, _GAMMA, _PSI, ktype=cv2.CV_32F
        )
        kernels.append(k)
    return kernels


_GABOR_BANK: list[np.ndarray] = _build_gabor_bank()


def _green_channel(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.float32)
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image[:, :, 1].astype(np.float32)   # green channel (index 1 in BGR)


def _downscale(arr: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = arr.shape[:2]
    long_side = max(h, w)
    if long_side <= max_dim:
        return arr
    scale = max_dim / long_side
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    return cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _normalise_density(
    density: float, extreme_thr: float, high_thr: float
) -> float:
    """
    Invert density to a quality score:
    0 = fully covered (bad), 1 = no hair (best quality-wise).
    Linear ramp:  0 at density ≥ extreme_thr, 1 at density ≈ 0.
    """
    return float(np.clip(1.0 - density / max(extreme_thr, 1e-6), 0.0, 1.0))


def compute_hair_density(
    image: np.ndarray,
    roi_mask: np.ndarray | None = None,
    cfg: HairDensityConfig | None = None,
) -> HairDensityMetrics:
    """
    Estimate hair density in the forearm region.

    Parameters
    ----------
    image:
        BGR/Gray uint8 image.  Not modified.
    roi_mask:
        Optional boolean/uint8 forearm ROI mask.  When supplied, only the
        masked region contributes to the density estimate.
    cfg:
        HairDensityConfig; defaults to singleton settings.
    """
    if cfg is None:
        cfg = HairDensityConfig()

    green = _green_channel(image)
    small = _downscale(green, _MAX_DIM)

    # Downscale mask too if provided.
    mask_small: np.ndarray | None = None
    if roi_mask is not None and roi_mask.any():
        h_s, w_s = small.shape[:2]
        m = (roi_mask > 0).astype(np.uint8) * 255
        mask_small = cv2.resize(m, (w_s, h_s), interpolation=cv2.INTER_NEAREST)

    # Apply Gabor bank — take element-wise max across orientations.
    responses = np.zeros_like(small, dtype=np.float32)
    for kernel in _GABOR_BANK:
        resp = cv2.filter2D(small, cv2.CV_32F, kernel)
        responses = np.maximum(responses, np.abs(resp))

    # Normalise by local mean intensity (avoid dividing by gradient which
    # amplifies noise in flat uniform regions).
    local_mean = cv2.GaussianBlur(small, (15, 15), 5).astype(np.float32) + 1.0
    normalised_response = responses / local_mean

    if mask_small is not None:
        pixels = normalised_response[mask_small > 0]
    else:
        pixels = normalised_response.ravel()

    if pixels.size == 0:
        density = 0.0
    else:
        # 75th percentile separates sparse vein lines (only raise extreme tail)
        # from dense hair (raises the whole distribution uniformly).
        # Scale factor 0.65: clean forearm p75 ≈ 0.37 → density ≈ 0.57;
        # hairy forearm p75 ≈ 0.62 → density ≈ 0.95 (triggers extreme threshold).
        p75 = float(np.percentile(pixels, 75))
        density = float(np.clip(p75 / 0.65, 0.0, 1.0))

    normalised = _normalise_density(
        density, cfg.extreme_reject_threshold, cfg.high_warning_threshold
    )

    return HairDensityMetrics(density_score=density, normalised_score=normalised)
