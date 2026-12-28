"""
Shared pytest fixtures for Agent 2 tests.

All 8 image categories required by the spec are synthesised here as
numpy BGR uint8 arrays so the test suite runs offline with no corpus files.

Category → fixture name
-----------------------
1. Clear forearm image                 → img_clear_forearm
2. Blurry image                        → img_blurry
3. Dark / underexposed image           → img_dark
4. Overexposed image                   → img_overexposed
5. Low-contrast image                  → img_low_contrast
6. Noisy image                         → img_noisy
7. Different skin tones (3 variants)   → img_light_skin, img_medium_skin, img_dark_skin
8. Different hair patterns             → img_hairy, img_no_hair

Each fixture returns a dict with keys:
  "image"      np.ndarray  BGR uint8
  "raw_bytes"  bytes       JPEG-encoded version for upload endpoint tests
"""

from __future__ import annotations

import io

import cv2
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _encode_jpeg(image: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok, "JPEG encode failed"
    return buf.tobytes()


def _make_forearm_base(
    h: int = 480,
    w: int = 640,
    skin_bgr: tuple[int, int, int] = (100, 130, 180),
) -> np.ndarray:
    """
    Synthesise a minimal forearm image: skin-coloured rectangle on a dark
    background, with two faint vein-like dark lines.
    """
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Background — neutral grey
    img[:] = (40, 40, 40)

    # Forearm region: centred rectangle occupying ~60% of frame height
    fa_top  = h // 5
    fa_bot  = h - h // 5
    fa_left = w // 6
    fa_right = w - w // 6
    img[fa_top:fa_bot, fa_left:fa_right] = skin_bgr

    # Add slight texture to make Laplacian non-zero
    rng = np.random.default_rng(42)
    noise = rng.integers(-6, 7, size=(fa_bot - fa_top, fa_right - fa_left, 3), dtype=np.int16)
    region = img[fa_top:fa_bot, fa_left:fa_right].astype(np.int16) + noise
    img[fa_top:fa_bot, fa_left:fa_right] = np.clip(region, 0, 255).astype(np.uint8)

    # Two thin dark vein-like vertical lines
    for x_offset in [w // 3, w * 2 // 3]:
        cv2.line(img, (x_offset, fa_top), (x_offset, fa_bot), (60, 85, 130), thickness=2)

    return img


# ---------------------------------------------------------------------------
# Category 1: Clear forearm
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def img_clear_forearm() -> dict:
    img = _make_forearm_base(h=720, w=1280, skin_bgr=(110, 140, 185))
    # Bilateral filter: smooths noise while keeping edges (vein lines) sharp.
    # Realistic of a phone photo processed through the camera ISP.
    img = cv2.bilateralFilter(img, 7, 60, 60)
    return {"image": img, "raw_bytes": _encode_jpeg(img, quality=95)}


# ---------------------------------------------------------------------------
# Category 2: Blurry image
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def img_blurry() -> dict:
    base = _make_forearm_base(h=720, w=1280)
    # Heavy Gaussian blur simulates motion / focus blur
    blurred = cv2.GaussianBlur(base, (31, 31), 10)
    return {"image": blurred, "raw_bytes": _encode_jpeg(blurred)}


# ---------------------------------------------------------------------------
# Category 3: Dark / underexposed
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def img_dark() -> dict:
    base = _make_forearm_base(h=720, w=1280, skin_bgr=(35, 45, 60))
    # Further darken with gamma
    dark = (base.astype(np.float32) * 0.25).clip(0, 255).astype(np.uint8)
    return {"image": dark, "raw_bytes": _encode_jpeg(dark)}


# ---------------------------------------------------------------------------
# Category 4: Overexposed
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def img_overexposed() -> dict:
    # Fill the entire frame with blown-out values so mean luminance is > 220.
    img = np.full((720, 1280, 3), 240, dtype=np.uint8)
    # Add the forearm-shaped region in a slightly different (also bright) colour.
    img[144:576, 213:1067] = (235, 240, 245)
    return {"image": img, "raw_bytes": _encode_jpeg(img)}


# ---------------------------------------------------------------------------
# Category 5: Low-contrast (flat image)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def img_low_contrast() -> dict:
    # Nearly uniform mid-grey — very low RMS contrast
    img = np.full((720, 1280, 3), 128, dtype=np.uint8)
    # Tiny ±2 noise so Laplacian is non-zero but contrast stays near zero
    rng = np.random.default_rng(7)
    noise = rng.integers(-2, 3, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return {"image": img, "raw_bytes": _encode_jpeg(img)}


# ---------------------------------------------------------------------------
# Category 6: Noisy image
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def img_noisy() -> dict:
    base = _make_forearm_base(h=720, w=1280)
    rng = np.random.default_rng(99)
    # High-amplitude noise simulates high-ISO sensor noise
    noise = rng.integers(-45, 46, size=base.shape, dtype=np.int16)
    noisy = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return {"image": noisy, "raw_bytes": _encode_jpeg(noisy)}


# ---------------------------------------------------------------------------
# Category 7a: Light skin tone (Fitzpatrick I-II)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def img_light_skin() -> dict:
    img = _make_forearm_base(h=720, w=1280, skin_bgr=(160, 190, 220))
    return {"image": img, "raw_bytes": _encode_jpeg(img)}


# ---------------------------------------------------------------------------
# Category 7b: Medium skin tone (Fitzpatrick III-IV)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def img_medium_skin() -> dict:
    img = _make_forearm_base(h=720, w=1280, skin_bgr=(95, 130, 170))
    return {"image": img, "raw_bytes": _encode_jpeg(img)}


# ---------------------------------------------------------------------------
# Category 7c: Dark skin tone (Fitzpatrick V-VI)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def img_dark_skin() -> dict:
    img = _make_forearm_base(h=720, w=1280, skin_bgr=(50, 70, 100))
    return {"image": img, "raw_bytes": _encode_jpeg(img)}


# ---------------------------------------------------------------------------
# Category 8a: Hairy forearm (high hair-density)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def img_hairy() -> dict:
    base = _make_forearm_base(h=720, w=1280)
    rng = np.random.default_rng(55)
    # Simulate dense thin dark lines (hair) using random short line segments
    for _ in range(500):
        x = int(rng.integers(100, 1180))
        y = int(rng.integers(100, 620))
        angle = float(rng.uniform(-0.3, 0.3))  # mostly vertical
        length = int(rng.integers(20, 60))
        x2 = int(x + length * np.sin(angle))
        y2 = int(y + length * np.cos(angle))
        thickness = 1
        color = (int(rng.integers(10, 50)),) * 3
        cv2.line(base, (x, y), (x2, y2), color, thickness)
    return {"image": base, "raw_bytes": _encode_jpeg(base)}


# ---------------------------------------------------------------------------
# Category 8b: No-hair / smooth forearm
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def img_no_hair() -> dict:
    img = _make_forearm_base(h=720, w=1280, skin_bgr=(105, 135, 175))
    # Apply gentle blur to remove any line-like texture
    smooth = cv2.bilateralFilter(img, 9, 75, 75)
    return {"image": smooth, "raw_bytes": _encode_jpeg(smooth)}


# ---------------------------------------------------------------------------
# Convenience: all-categories bundle used by integration / API tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def all_category_images(
    img_clear_forearm,
    img_blurry,
    img_dark,
    img_overexposed,
    img_low_contrast,
    img_noisy,
    img_light_skin,
    img_medium_skin,
    img_dark_skin,
    img_hairy,
    img_no_hair,
) -> dict[str, dict]:
    return {
        "clear_forearm":  img_clear_forearm,
        "blurry":         img_blurry,
        "dark":           img_dark,
        "overexposed":    img_overexposed,
        "low_contrast":   img_low_contrast,
        "noisy":          img_noisy,
        "light_skin":     img_light_skin,
        "medium_skin":    img_medium_skin,
        "dark_skin":      img_dark_skin,
        "hairy":          img_hairy,
        "no_hair":        img_no_hair,
    }
