from __future__ import annotations

import hashlib
import hmac

from app.errors import make_problem


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_client_checksum(raw_bytes: bytes, expected_sha256: str) -> str:
    """Compare client-manifest SHA-256 against uploaded raw bytes (constant-time)."""
    actual = sha256_hex(raw_bytes)
    normalized_expected = expected_sha256.strip().lower()
    if not hmac.compare_digest(actual, normalized_expected):
        raise make_problem(
            "E_CHECKSUM_MISMATCH",
            f"Checksum mismatch: expected {normalized_expected}, got {actual}.",
            retryable=True,
        )
    return actual
