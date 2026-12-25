from __future__ import annotations

import hashlib
import io
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from PIL import Image

from app.config import Settings
from app.main import create_app


def make_image_bytes(
    *,
    width: int = 800,
    height: int = 600,
    fmt: str = "JPEG",
    color: tuple[int, int, int] = (180, 140, 120),
    exif_bytes: bytes | None = None,
    noisy: bool = True,
) -> bytes:
    """Create a valid image byte buffer for testing (optionally textured & EXIF-tagged)."""
    img = Image.new("RGB", (width, height), color)
    if noisy:
        # Simple deterministic pattern so JPEG/PNG compressed size is realistic (passes ratio check)
        pixels = img.load()
        for y in range(0, height, 4):
            for x in range(0, width, 4):
                pixels[x, y] = (
                    (x * 13 + y * 7) % 256,
                    (x * 5 + y * 11) % 256,
                    (x * 17 + y * 3) % 256,
                )
    out = io.BytesIO()
    save_kwargs = {}
    if fmt == "JPEG":
        save_kwargs["quality"] = 92
        if exif_bytes is not None:
            save_kwargs["exif"] = exif_bytes
    img.save(out, format=fmt, **save_kwargs)
    return out.getvalue()


def make_exif_with_gps_and_orientation(orientation: int = 6) -> bytes:
    """Construct minimal Pillow EXIF payload with Orientation and GPS coordinates."""
    exif = Image.Exif()
    exif[274] = orientation  # Orientation tag (6 = rotate 90 CW)
    exif[271] = "TestPhoneVendor"  # Make
    exif[272] = "TestPhoneModel"  # Model
    # GPS IFD tag (0x8825)
    exif[0x8825] = {
        1: "N",
        2: (12.0, 58.0, 17.76),
        3: "E",
        4: (77.0, 35.0, 40.56),
    }
    return exif.tobytes()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    db_file = tmp_path / "test.db"
    storage_dir = tmp_path / "storage"
    return Settings(
        APP_ENV="test",
        DATABASE_URL=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        STORAGE_DIR=storage_dir,
        MAX_FRAME_BYTES=12 * 1024 * 1024,
        RATE_LIMIT_PER_MIN=200,
    )


@pytest_asyncio.fixture()
async def app_and_client(test_settings: Settings) -> AsyncGenerator[tuple[object, AsyncClient], None]:
    app = create_app(test_settings, auto_create_tables=True)
    # Manually run lifespan startup/shutdown cleanly
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield app, client
