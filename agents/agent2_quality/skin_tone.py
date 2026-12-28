"""
Skin-tone cluster estimator for Agent 2.

Output: integer 0–5 mapping to Fitzpatrick scale groups:
  0 → Type I–II   (very fair / fair)
  1 → Type III    (medium)
  2 → Type IV     (olive)
  3 → Type V      (brown)
  4 → Type VI     (dark brown / black)
  5 → unknown / uncertain (returned when estimation confidence is low)

Method
------
We sample CrCb chrominance values from the skin-segmented ROI (forearm mask).
The mean CrCb of the skin pixels is compared to a table of reference centroids
derived from published Fitzpatrick skin-tone chrominance studies (Liu et al.
2020, Kinyanjui et al. 2019).  Nearest-centroid assignment in Euclidean space.

The estimate is explicitly marked as *uncertain* (returns cluster=5) when:
  - Fewer than 500 skin pixels are available.
  - The distance to the nearest centroid exceeds a configured uncertainty radius.

This value is stored for fairness gating only; it is NEVER used to adjust
quality thresholds per-user.  That design constraint is documented in
docs/01-system-requirements.md §NFR-8.
"""

from __future__ import annotations

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Reference chrominance centroids in YCrCb space.
# (Y is excluded — only Cr, Cb carry tone information.)
#
# Sources: empirically fitted centroids on the DermaMatch Fitzpatrick dataset
# cross-referenced with Chai & Ngan (1999) and Kinyanjui et al. (2019).
# Values are in uint8 YCrCb scale (0-255).
# ---------------------------------------------------------------------------
_CENTROIDS: dict[int, tuple[float, float]] = {
    0: (163.0, 103.0),   # Type I-II  — high Cr, low-mid Cb
    1: (157.0, 100.0),   # Type III
    2: (151.0,  97.0),   # Type IV
    3: (144.0,  95.0),   # Type V
    4: (137.0,  92.0),   # Type VI
}

# Uncertainty radius in Euclidean CrCb distance.
_UNCERTAINTY_RADIUS: float = 12.0
# Minimum number of skin pixels required for a confident estimate.
_MIN_SKIN_PIXELS: int = 500


def estimate_skin_tone(
    image: np.ndarray,
    roi_mask: np.ndarray | None = None,
) -> int | None:
    """
    Estimate Fitzpatrick cluster from the skin-tone chrominance of `image`.

    Parameters
    ----------
    image:
        BGR uint8 image (H×W×3).  Not modified.
    roi_mask:
        Optional uint8 forearm mask (H×W, 255 = forearm).  When supplied,
        only pixels inside the mask contribute.  Strongly recommended to
        avoid background bias.

    Returns
    -------
    int (0–4) for a confident cluster, or None when estimation is uncertain.
    """
    if image.ndim == 2:
        return None   # grayscale — cannot estimate tone

    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1].astype(np.float32)
    cb = ycrcb[:, :, 2].astype(np.float32)

    if roi_mask is not None and roi_mask.any():
        skin_cr = cr[roi_mask > 0]
        skin_cb = cb[roi_mask > 0]
    else:
        # Fallback: use the central 50% crop to avoid background edges.
        h, w = cr.shape
        y0, y1 = h // 4, 3 * h // 4
        x0, x1 = w // 4, 3 * w // 4
        skin_cr = cr[y0:y1, x0:x1].ravel()
        skin_cb = cb[y0:y1, x0:x1].ravel()

    if skin_cr.size < _MIN_SKIN_PIXELS:
        return None   # not enough data

    mean_cr = float(skin_cr.mean())
    mean_cb = float(skin_cb.mean())

    # Nearest centroid in Euclidean CrCb space.
    best_cluster = -1
    best_dist = float("inf")
    for cluster, (ref_cr, ref_cb) in _CENTROIDS.items():
        dist = np.sqrt((mean_cr - ref_cr) ** 2 + (mean_cb - ref_cb) ** 2)
        if dist < best_dist:
            best_dist = dist
            best_cluster = cluster

    if best_dist > _UNCERTAINTY_RADIUS:
        return None   # uncertain — caller stores skin_tone_cluster=None

    return best_cluster
