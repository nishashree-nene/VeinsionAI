from __future__ import annotations

import io

from PIL import Image

from app.agents.agent1_acquisition.sanitizer import sanitize_image
from tests.conftest import make_exif_with_gps_and_orientation, make_image_bytes


def test_sanitizer_strips_exif_and_gps_and_normalizes_orientation():
    exif_bytes = make_exif_with_gps_and_orientation(orientation=6)  # 90 CW rotation
    raw = make_image_bytes(width=800, height=600, fmt="JPEG", exif_bytes=exif_bytes)

    # Confirm raw image actually has EXIF orientation=6 and GPS IFD
    with Image.open(io.BytesIO(raw)) as before:
        raw_exif = before.getexif()
        assert raw_exif.get(274) == 6
        assert 0x8825 in raw_exif
        assert before.size == (800, 600)

    sanitized = sanitize_image(raw, "JPEG")
    assert sanitized.mime_type == "image/jpeg"
    # Orientation 6 swaps 800x600 -> 600x800
    assert (sanitized.width, sanitized.height) == (600, 800)

    with Image.open(io.BytesIO(sanitized.data)) as after:
        assert after.size == (600, 800)
        after_exif = after.getexif()
        assert len(after_exif) == 0
        assert 0x8825 not in after_exif
        assert 271 not in after_exif  # Make stripped
        assert 272 not in after_exif  # Model stripped


def test_sanitizer_preserves_png_losslessly():
    raw = make_image_bytes(width=640, height=480, fmt="PNG")
    sanitized = sanitize_image(raw, "PNG")
    assert sanitized.mime_type == "image/png"
    assert sanitized.extension == "png"
    assert (sanitized.width, sanitized.height) == (640, 480)
    with Image.open(io.BytesIO(sanitized.data)) as after:
        assert after.format == "PNG"
        assert len(after.getexif()) == 0
