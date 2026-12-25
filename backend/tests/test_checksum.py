from __future__ import annotations

import pytest

from app.agents.agent1_acquisition.checksum import sha256_hex, verify_client_checksum
from app.errors import ProblemError


def test_verify_client_checksum_matches():
    data = b"veinvision-test-frame"
    digest = sha256_hex(data)
    assert verify_client_checksum(data, digest) == digest
    assert verify_client_checksum(data, digest.upper()) == digest


def test_verify_client_checksum_rejects_mismatch():
    data = b"veinvision-test-frame"
    wrong = "0" * 64
    with pytest.raises(ProblemError) as exc:
        verify_client_checksum(data, wrong)
    assert exc.value.code == "E_CHECKSUM_MISMATCH"
    assert exc.value.status == 422
    assert exc.value.retryable is True
