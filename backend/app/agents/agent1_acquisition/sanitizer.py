from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, ImageOps


@dataclass(frozen=True)
class SanitizedImage:
    data: bytes
    pil_format: str
    mime_type: str
    extension: str
    width: int
    height: int


def sanitize_image(raw_bytes: bytes, pil_format: str) -> SanitizedImage:
    """Normalize orientation and strip ALL EXIF/GPS/XMP metadata.

    Honors faint-vein preservation constraint:
    - PNG stays lossless PNG.
    - JPEG is saved at quality=95, subsampling=0 (4:4:4 chroma) with no EXIF.
    - WebP is saved at quality=95 with no EXIF.
    """
    with Image.open(io.BytesIO(raw_bytes)) as src:
        transposed = ImageOps.exif_transpose(src)

        # Normalize mode safely before creating a fresh metadata-free image buffer
        if pil_format == "JPEG":
            if transposed.mode != "RGB":
                transposed = transposed.convert("RGB")
            mode = "RGB"
        elif transposed.mode in ("RGBA", "RGB", "L", "LA"):
            mode = transposed.mode
        else:
            transposed = transposed.convert("RGB")
            mode = "RGB"

        # Copy pure pixel bytes into a brand-new Image object so no EXIF/GPS/info/comments survive
        clean = Image.frombytes(mode, transposed.size, transposed.tobytes())
        width, height = clean.size

        out = io.BytesIO()
        if pil_format == "PNG":
            clean.save(out, format="PNG")
            mime_type, extension = "image/png", "png"
        elif pil_format == "WEBP":
            clean.save(out, format="WEBP", quality=95)
            mime_type, extension = "image/webp", "webp"
        else:
            clean.save(out, format="JPEG", quality=95, subsampling=0, optimize=False)
            mime_type, extension = "image/jpeg", "jpg"

        return SanitizedImage(
            data=out.getvalue(),
            pil_format=pil_format,
            mime_type=mime_type,
            extension=extension,
            width=width,
            height=height,
        )
