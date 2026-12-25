from __future__ import annotations

from typing import Any

from fastapi.responses import JSONResponse


class ProblemError(Exception):
    """RFC 7807-style API error per docs/06-api-design.md §3."""

    def __init__(
        self,
        *,
        code: str,
        title: str,
        status: int,
        detail: str,
        retryable: bool = False,
        run_id: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(detail)
        self.code = code
        self.title = title
        self.status = status
        self.detail = detail
        self.retryable = retryable
        self.run_id = run_id
        self.extra = extra or {}

    def to_body(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "type": f"https://veinvision.ai/errors/{self.code}",
            "title": self.title,
            "status": self.status,
            "code": self.code,
            "detail": self.detail,
            "retryable": self.retryable,
        }
        if self.run_id is not None:
            body["run_id"] = self.run_id
        body.update(self.extra)
        return body

    def to_response(self) -> JSONResponse:
        return JSONResponse(status_code=self.status, content=self.to_body())


# Canonical error titles matching docs/06-api-design.md and docs/agents/01-image-acquisition-agent.md
ERROR_DEFAULTS: dict[str, tuple[int, str, bool]] = {
    "E_CONSENT_REQUIRED": (422, "Explicit consent is required", False),
    "E_CONSENT_EXPIRED": (403, "Session consent expired or revoked", False),
    "E_FRAME_TOO_LARGE": (413, "Frame exceeds size limit", False),
    "E_UNSUPPORTED_MEDIA": (415, "Unsupported image format", False),
    "E_CHECKSUM_MISMATCH": (422, "Frame checksum mismatch", True),
    "E_INVALID_DIMENSIONS": (422, "Image dimensions out of bounds", False),
    "E_CORRUPTED_IMAGE": (422, "Corrupted or unreadable image", False),
    "E_DECOMPRESSION_BOMB": (422, "Image rejected by safety limits", False),
    "E_UPLOAD_VALIDATION": (422, "Upload validation failed", False),
    "E_RATE_LIMITED": (429, "Rate limit exceeded", True),
    "E_NOT_FOUND": (404, "Resource not found", False),
    "E_INTERNAL": (500, "Internal server error", True),
}


def make_problem(
    code: str,
    detail: str,
    *,
    status: int | None = None,
    title: str | None = None,
    retryable: bool | None = None,
    run_id: str | None = None,
    extra: dict[str, Any] | None = None,
) -> ProblemError:
    default_status, default_title, default_retryable = ERROR_DEFAULTS.get(
        code, (500, "Internal server error", True)
    )
    return ProblemError(
        code=code,
        title=title or default_title,
        status=status if status is not None else default_status,
        detail=detail,
        retryable=default_retryable if retryable is None else retryable,
        run_id=run_id,
        extra=extra,
    )
