from __future__ import annotations

import pytest

from app.agents.agent1_acquisition.validator import ImageValidator, sniff_magic_format
from app.config import Settings
from app.errors import ProblemError
from tests.conftest import make_image_bytes


def test_sniff_magic_format_detects_supported_types():
    assert sniff_magic_format(make_image_bytes(fmt="JPEG")) == "JPEG"
    assert sniff_magic_format(make_image_bytes(fmt="PNG")) == "PNG"
    assert sniff_magic_format(make_image_bytes(fmt="WEBP")) == "WEBP"
    assert sniff_magic_format(b"%PDF-1.7 fake image") is None
    assert sniff_magic_format(b"GIF89a\x01\x00\x01\x00\x00\x00") is None
    assert sniff_magic_format(b"tiny") is None


def test_validator_accepts_landscape_and_portrait(test_settings: Settings):
    validator = ImageValidator(test_settings)

    res_land = validator.validate(make_image_bytes(width=800, height=600, fmt="JPEG"))
    assert res_land.mime_type == "image/jpeg"
    assert res_land.width == 800
    assert res_land.height == 600

    res_port = validator.validate(make_image_bytes(width=600, height=800, fmt="PNG"))
    assert res_port.mime_type == "image/png"
    assert res_port.width == 600
    assert res_port.height == 800

    res_webp = validator.validate(make_image_bytes(width=640, height=480, fmt="WEBP"))
    assert res_webp.mime_type == "image/webp"


def test_validator_rejects_empty_and_corrupted(test_settings: Settings):
    validator = ImageValidator(test_settings)

    with pytest.raises(ProblemError) as exc_empty:
        validator.validate(b"")
    assert exc_empty.value.code == "E_CORRUPTED_IMAGE"

    # Valid JPEG header followed by garbage bytes
    with pytest.raises(ProblemError) as exc_corrupt:
        validator.validate(b"\xff\xd8\xff\xe0" + b"corrupted-payload-bytes" * 10)
    assert exc_corrupt.value.code == "E_CORRUPTED_IMAGE"


def test_validator_rejects_oversized_frame():
    cfg = Settings(MAX_FRAME_BYTES=1024)
    validator = ImageValidator(cfg)
    data = make_image_bytes(width=800, height=600, fmt="JPEG")
    assert len(data) > 1024
    with pytest.raises(ProblemError) as exc:
        validator.validate(data)
    assert exc.value.code == "E_FRAME_TOO_LARGE"
    assert exc.value.status == 413


def test_validator_rejects_unsupported_and_polyglot(test_settings: Settings):
    validator = ImageValidator(test_settings)

    with pytest.raises(ProblemError) as exc_pdf:
        validator.validate(b"%PDF-1.7\n1 0 obj\n<<>>\nendobj")
    assert exc_pdf.value.code == "E_UNSUPPORTED_MEDIA"
    assert exc_pdf.value.status == 415

    # Valid PNG with appended script payload after IEND
    png = make_image_bytes(width=640, height=480, fmt="PNG")
    polyglot = png + b"<script>alert(1)</script>"
    with pytest.raises(ProblemError) as exc_poly:
        validator.validate(polyglot)
    assert exc_poly.value.code == "E_UNSUPPORTED_MEDIA"

    # Valid JPEG with excessive trailing bytes
    jpg = make_image_bytes(width=640, height=480, fmt="JPEG")
    with pytest.raises(ProblemError) as exc_trail:
        validator.validate(jpg + b"A" * (test_settings.MAX_TRAILING_BYTES + 100))
    assert exc_trail.value.code == "E_UNSUPPORTED_MEDIA"


def test_validator_rejects_out_of_bounds_dimensions(test_settings: Settings):
    validator = ImageValidator(test_settings)

    small = make_image_bytes(width=320, height=240, fmt="PNG")
    with pytest.raises(ProblemError) as exc_small:
        validator.validate(small)
    assert exc_small.value.code == "E_INVALID_DIMENSIONS"

    narrow = make_image_bytes(width=640, height=400, fmt="PNG")
    with pytest.raises(ProblemError) as exc_narrow:
        validator.validate(narrow)
    assert exc_narrow.value.code == "E_INVALID_DIMENSIONS"


def test_validator_rejects_decompression_bomb_ratio():
    # Very strict pixel/byte ratio triggers rejection on a solid-color compressible PNG
    cfg = Settings(MAX_DECOMPRESSION_RATIO=5)
    validator = ImageValidator(cfg)
    solid_png = make_image_bytes(width=1200, height=1200, fmt="PNG", noisy=False)
    with pytest.raises(ProblemError) as exc:
        validator.validate(solid_png)
    assert exc.value.code == "E_DECOMPRESSION_BOMB"
