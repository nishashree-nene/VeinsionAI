from __future__ import annotations

import io
import warnings
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import Settings
from app.errors import make_problem

SUPPORTED_FORMATS: dict[str, tuple[str, str]] = {
    "JPEG": ("image/jpeg", "jpg"),
    "PNG": ("image/png", "png"),
    "WEBP": ("image/webp", "webp"),
}

# Known dangerous non-image signatures that should never appear in headers or trailing data
SUSPICIOUS_MARKERS = (b"<?php", b"<script", b"<html", b"<!doctype html", b"%PDF-", b"PK\x03\x04")


@dataclass(frozen=True)
class ValidatedImage:
    pil_format: str
    mime_type: str
    extension: str
    width: int  # orientation-normalized width
    height: int  # orientation-normalized height
    raw_width: int
    raw_height: int
    size_bytes: int


def sniff_magic_format(data: bytes) -> str | None:
    """Sniff image format from magic bytes rather than client-declared MIME type."""
    if len(data) < 12:
        return None
    if data[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    return None


def _check_polyglot_trailing_bytes(data: bytes, fmt: str, max_trailing: int) -> None:
    """Reject obvious polyglot payloads appended after EOF markers or suspicious markers."""
    lower_head = data[:512].lower()
    for marker in SUSPICIOUS_MARKERS:
        if marker.lower() in lower_head:
            raise make_problem(
                "E_UNSUPPORTED_MEDIA",
                "Image rejected because it contains disallowed embedded content.",
            )

    if fmt == "PNG":
        iend_pos = data.rfind(b"IEND")
        if iend_pos != -1:
            # IEND chunk = 4 bytes type + 4 bytes CRC = 8 bytes after 'IEND'
            trailing_len = len(data) - (iend_pos + 8)
            if trailing_len > max_trailing:
                raise make_problem(
                    "E_UNSUPPORTED_MEDIA",
                    "PNG contains excessive trailing data after IEND marker.",
                )
            trailing = data[iend_pos + 8 :].lower()
            if any(marker.lower() in trailing for marker in SUSPICIOUS_MARKERS):
                raise make_problem(
                    "E_UNSUPPORTED_MEDIA",
                    "PNG contains suspicious trailing payload after IEND marker.",
                )
    elif fmt == "JPEG":
        eoi_pos = data.rfind(b"\xff\xd9")
        if eoi_pos != -1:
            trailing_len = len(data) - (eoi_pos + 2)
            if trailing_len > max_trailing:
                raise make_problem(
                    "E_UNSUPPORTED_MEDIA",
                    "JPEG contains excessive trailing data after EOI marker.",
                )
            trailing = data[eoi_pos + 2 :].lower()
            if any(marker.lower() in trailing for marker in SUSPICIOUS_MARKERS):
                raise make_problem(
                    "E_UNSUPPORTED_MEDIA",
                    "JPEG contains suspicious trailing payload after EOI marker.",
                )


class ImageValidator:
    """Validates uploaded frame bytes per docs/agents/01-image-acquisition-agent.md §4."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def validate(self, raw_bytes: bytes) -> ValidatedImage:
        size_bytes = len(raw_bytes)
        if size_bytes == 0:
            raise make_problem("E_CORRUPTED_IMAGE", "Uploaded frame is empty.")

        if size_bytes > self.settings.MAX_FRAME_BYTES:
            raise make_problem(
                "E_FRAME_TOO_LARGE",
                f"Frame size {size_bytes} bytes exceeds limit of {self.settings.MAX_FRAME_BYTES} bytes.",
            )

        sniffed_format = sniff_magic_format(raw_bytes)
        if sniffed_format is None or sniffed_format not in SUPPORTED_FORMATS:
            raise make_problem(
                "E_UNSUPPORTED_MEDIA",
                "Unsupported image format. Only JPEG, PNG, and WebP images are accepted.",
            )

        _check_polyglot_trailing_bytes(
            raw_bytes, sniffed_format, self.settings.MAX_TRAILING_BYTES
        )

        # Configure hard Pillow pixel limit to defend against decompression bombs
        max_pixels = self.settings.MAX_DIMENSION * self.settings.MAX_DIMENSION
        original_max_pixels = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = max_pixels
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    pil_format = img.format
                    if pil_format != sniffed_format or pil_format not in SUPPORTED_FORMATS:
                        raise make_problem(
                            "E_UNSUPPORTED_MEDIA",
                            "Image header does not match decoded image format.",
                        )

                    raw_width, raw_height = img.size
                    if raw_width <= 0 or raw_height <= 0:
                        raise make_problem("E_CORRUPTED_IMAGE", "Image has invalid zero dimensions.")

                    # Check bounds on raw dimensions BEFORE decoding full pixel buffer
                    self._check_dimensions(raw_width, raw_height)

                    ratio = (raw_width * raw_height) / max(size_bytes, 1)
                    if ratio > self.settings.MAX_DECOMPRESSION_RATIO:
                        raise make_problem(
                            "E_DECOMPRESSION_BOMB",
                            (
                                f"Decoded pixel-to-byte ratio ({ratio:.1f}) exceeds safety limit "
                                f"({self.settings.MAX_DECOMPRESSION_RATIO})."
                            ),
                        )

                    # Fully decode image bytes to catch truncation/corruption
                    img.load()

                    # Compute orientation-normalized dimensions without altering the original yet
                    orientation = img.getexif().get(274, 1) if hasattr(img, "getexif") else 1
                    norm_w, norm_h = (
                        (raw_height, raw_width) if orientation in (5, 6, 7, 8) else (raw_width, raw_height)
                    )
                    # Sanity check via exif_transpose if orientation present
                    if orientation in (5, 6, 7, 8):
                        self._check_dimensions(norm_w, norm_h)

                    # Confirm transpose works cleanly (catches malformed EXIF)
                    _ = ImageOps.exif_transpose(img).size
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise make_problem(
                "E_DECOMPRESSION_BOMB",
                f"Image exceeds safe pixel decompression limit: {exc}",
            ) from exc
        except UnidentifiedImageError as exc:
            raise make_problem(
                "E_CORRUPTED_IMAGE",
                "Uploaded bytes could not be decoded as a valid image.",
            ) from exc
        except OSError as exc:
            raise make_problem(
                "E_CORRUPTED_IMAGE",
                f"Image appears corrupted or truncated: {exc}",
            ) from exc
        finally:
            Image.MAX_IMAGE_PIXELS = original_max_pixels

        mime_type, extension = SUPPORTED_FORMATS[sniffed_format]
        return ValidatedImage(
            pil_format=sniffed_format,
            mime_type=mime_type,
            extension=extension,
            width=norm_w,
            height=norm_h,
            raw_width=raw_width,
            raw_height=raw_height,
            size_bytes=size_bytes,
        )

    def _check_dimensions(self, width: int, height: int) -> None:
        max_dim = self.settings.MAX_DIMENSION
        min_short = self.settings.MIN_SHORT_SIDE
        min_long = self.settings.MIN_LONG_SIDE

        if width > max_dim or height > max_dim:
            raise make_problem(
                "E_INVALID_DIMENSIONS",
                f"Image dimensions {width}x{height} exceed maximum allowed {max_dim}x{max_dim}.",
            )

        # Accepts both landscape (e.g. 640x480) and smartphone portrait (e.g. 480x640)
        short_side = min(width, height)
        long_side = max(width, height)
        if short_side < min_short or long_side < min_long:
            raise make_problem(
                "E_INVALID_DIMENSIONS",
                (
                    f"Image dimensions {width}x{height} are below minimum required "
                    f"{min_long}x{min_short} (portrait or landscape)."
                ),
            )
