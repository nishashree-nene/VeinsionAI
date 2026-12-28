"""
JPEG / HEIC compression artifact detection for Agent 2.

Method: DCT block-boundary energy.

JPEG compresses 8×8 pixel blocks independently.  At high compression ratios
the boundaries between adjacent blocks become visible as a regular 8-pixel-
period step pattern.  We detect this by comparing the inter-block gradient
magnitude to the intra-block gradient magnitude:

  block_artifact_score = inter_energy / (intra_energy + ε)

Where:
  inter_energy  = mean absolute difference across 8-pixel-period vertical and
                  horizontal boundaries in the image.
  intra_energy  = mean absolute difference at mid-block positions (4-pixel
                  offset from boundaries), used as a normalising baseline.

Score range is 0-1 (clipped); we renormalise so that:
  0 → clean (no blocking)
  1 → severe blocking

This is a pure signal-processing approach — no ML model required, works
regardless of whether the original format was JPEG or HEIC.
"""

import cv2
import numpy as np

from agents.agent2_quality.config import CompressionConfig
from agents.agent2_quality.schemas import CompressionMetrics

_BLOCK = 8   # JPEG macroblock size
_EPS = 1e-6


def _luma(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.float32)
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32)


def _boundary_energy(luma: np.ndarray, offset: int) -> float:
    """
    Compute mean absolute difference at column/row positions
    that are multiples of `_BLOCK` + `offset`.
    """
    h, w = luma.shape

    # Vertical boundaries (column edges)
    vcols = list(range(offset, w - 1, _BLOCK))
    if vcols:
        v_diffs = np.abs(luma[:, vcols] - luma[:, [c + 1 for c in vcols]])
        v_energy = float(v_diffs.mean())
    else:
        v_energy = 0.0

    # Horizontal boundaries (row edges)
    hrows = list(range(offset, h - 1, _BLOCK))
    if hrows:
        h_diffs = np.abs(luma[hrows, :] - luma[[r + 1 for r in hrows], :])
        h_energy = float(h_diffs.mean())
    else:
        h_energy = 0.0

    return (v_energy + h_energy) / 2.0


def _normalise_artifact(raw_score: float, reject_thr: float, warn_thr: float) -> float:
    """
    Invert so 0=clean, 1=severe.
    score = 1 - normalised_score_as_quality
    """
    # raw_score already 0-1 (artifact level), so quality = 1 - clipped
    return float(np.clip(1.0 - raw_score, 0.0, 1.0))


def compute_compression(
    image: np.ndarray,
    cfg: CompressionConfig | None = None,
) -> CompressionMetrics:
    """
    Detect JPEG block artifacts.

    Parameters
    ----------
    image:
        BGR/Gray uint8 image.  Not modified.
    cfg:
        CompressionConfig; defaults to singleton settings.
    """
    if cfg is None:
        cfg = CompressionConfig()

    luma = _luma(image)

    # Energy at block boundaries (multiples of 8)
    inter_energy = _boundary_energy(luma, offset=0)
    # Energy at mid-block positions (4 pixels inside the block)
    intra_energy = _boundary_energy(luma, offset=_BLOCK // 2)

    raw_ratio = inter_energy / (intra_energy + _EPS)

    # Empirically, strong blocking gives ratio ≥ ~1.5; clean images ≈ 0.9-1.1.
    # Clip and normalise to [0, 1]: 0 at ratio ≤ 1.0, 1 at ratio ≥ 2.5.
    MIN_RATIO = 1.0
    MAX_RATIO = 2.5
    artifact_score = float(np.clip((raw_ratio - MIN_RATIO) / (MAX_RATIO - MIN_RATIO), 0.0, 1.0))

    normalised = _normalise_artifact(artifact_score, cfg.reject_threshold, cfg.warning_threshold)

    return CompressionMetrics(
        block_artifact_score=artifact_score,
        normalised_score=normalised,
    )
