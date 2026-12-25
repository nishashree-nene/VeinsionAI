from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ClientMeta(BaseModel):
    user_agent: str = ""
    device_class: str = "unknown"
    screen: str | None = None
    locale: str | None = None


class SessionCreateRequest(BaseModel):
    schema_version: str = "1.0"
    consent_acknowledged: bool
    consent_text_hash: str | None = None
    client_meta: ClientMeta = Field(default_factory=ClientMeta)


class SessionCreateResponse(BaseModel):
    schema_version: str = "1.0"
    session_id: str
    consent_at: datetime
    expires_at: datetime
    retention_days: int
    consent_text_hash: str


class SessionStatusResponse(BaseModel):
    schema_version: str = "1.0"
    session_id: str
    active: bool
    consent_at: datetime
    consent_revoked_at: datetime | None
    expires_at: datetime
    retention_days: int


class PrechecksPayload(BaseModel):
    """Advisory client-side pre-checks per docs/agents/01-image-acquisition-agent.md §3.3."""

    blur: float | None = Field(default=None, ge=0.0)
    exposure: float | None = Field(default=None, ge=0.0, le=1.0)
    motion_flag: bool = False
    prechecks_passed: bool | None = None


class ReportedSettingsPayload(BaseModel):
    """Best-effort track settings. Nulls preserved verbatim (never defaulted)."""

    iso: float | None = None
    exposure_time: float | None = None
    focus_mode: str | None = None
    white_balance_mode: str | None = None
    frame_rate: float | None = None
    facing_mode: str | None = None


class FrameManifestItem(BaseModel):
    """Per-frame manifest entry matching docs/agents/01-image-acquisition-agent.md §3.4."""

    frame_ref: str = Field(min_length=1, max_length=128)
    filename: str | None = None
    captured_at: str  # ISO-8601 UTC string
    sha256: str = Field(min_length=64, max_length=64)
    width: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=1)
    source: Literal["image_capture", "canvas_grab", "file_upload"] = "canvas_grab"
    torch_on: bool | None = None
    orientation_lock: str | None = None
    prechecks: PrechecksPayload = Field(default_factory=PrechecksPayload)
    device_class: str = "unknown"
    settings_reported: ReportedSettingsPayload = Field(default_factory=ReportedSettingsPayload)
    retry_count: int = Field(default=0, ge=0, le=10)


class CaptureManifest(BaseModel):
    schema_version: str = "1.0"
    run_id: str | None = None
    frames: list[FrameManifestItem] = Field(min_length=1, max_length=8)


class CaptureUploadItem(BaseModel):
    frame_id: str
    frame_ref: str
    storage_key: str
    checksum_sha256: str
    client_sha256: str
    checksum_ok: bool
    prechecks_passed: bool
    width: int
    height: int
    mime_type: str
    size_bytes: int
    captured_at: str
    device_class: str
    deduplicated: bool = False
    image_url: str
    metadata: dict[str, Any]


class RejectedFrameItem(BaseModel):
    frame_ref: str
    code: str
    status: int
    detail: str
    retryable: bool


class CaptureUploadResponse(BaseModel):
    schema_version: str = "1.0"
    session_id: str
    run_id: str
    captures: list[CaptureUploadItem]
    rejected: list[RejectedFrameItem] = Field(default_factory=list)


class CaptureListResponse(BaseModel):
    schema_version: str = "1.0"
    session_id: str
    captures: list[CaptureUploadItem]
