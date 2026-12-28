"""
Noise estimation for Agent 2.

Method: high-frequency residual on the luminance channel.

We subtract a Gaussian-blurred version of the image from itself; the
standard deviation of the residual approximates the per-pixel noise sigma.
This is a lightweight, model-free estimator that works well for the
Gaussian + Poisson noise profile typical of smartphone cameras.

For very textured regions (like hair) the residual overestimates noise, so
we also apply a local-minimum filter across a tiled image to find the
"quietest" patches and use their mean residual as the noise estimate — this
is a simplified version of the Immerkaer (1996) approach.
"""

import cv2
import numpy as np

from agents.agent2_quality.config import NoiseConfig
from agents.agent2_quality.schemas import NoiseMetrics

# Kernel size for Gaussian blur used to separate signal from noise.
_BLUR_KERNEL = (5, 5)
_BLUR_SIGMA = 1.0

# Tile size for local-minimum strategy.
_TILE_SIZE = 64
_MIN_TILES = 4


def _luma(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.float32)
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32)


def _tile_sigma_min(residual: np.ndarray, tile: int) -> float:
    """
    Divide residual into tiles of size `tile`×`tile`, compute std per tile,
    return the mean of the bottom 25% (quiet patches).
    """
    h, w = residual.shape
    sigmas: list[float] = []
    for y in range(0, h - tile + 1, tile):
        for x in range(0, w - tile + 1, tile):
            patch = residual[y : y + tile, x : x + tile]
            sigmas.append(float(patch.std()))

    if not sigmas:
        return float(residual.std())

    sigmas.sort()
    n_quiet = max(1, len(sigmas) // 4)
    return float(np.mean(sigmas[:n_quiet]))


def _normalise_sigma(sigma: float, warn_thr: float, reject_thr: float) -> float:
    """
    0 = very noisy (sigma ≥ reject_thr); 1 = clean (sigma ≈ 0).
    Linear falloff from 1 at sigma=0 to 0 at sigma=reject_thr.
    """
    if sigma <= 0.0:
        return 1.0
    if sigma >= reject_thr:
        return 0.0
    # Smooth falloff: score = 1 - (sigma / reject_thr)^0.5
    return float(np.clip(1.0 - (sigma / reject_thr) ** 0.5, 0.0, 1.0))


def compute_noise(
    image: np.ndarray,
    cfg: NoiseConfig | None = None,
) -> NoiseMetrics:
    """
    Estimate image noise.

    Parameters
    ----------
    image:
        BGR/Gray uint8 image.  Not modified.
    cfg:
        NoiseConfig; defaults to singleton settings.
    """
    if cfg is None:
        cfg = NoiseConfig()

    luma = _luma(image)
    blurred = cv2.GaussianBlur(luma, _BLUR_KERNEL, _BLUR_SIGMA)
    residual = luma - blurred

    h, w = residual.shape
    if h >= _TILE_SIZE * 2 and w >= _TILE_SIZE * 2:
        sigma = _tile_sigma_min(residual, _TILE_SIZE)
    else:
        sigma = float(residual.std())

    normalised = _normalise_sigma(sigma, cfg.high_noise_warn_threshold, cfg.high_noise_reject_threshold)

    return NoiseMetrics(estimated_sigma=sigma, normalised_score=normalised)
