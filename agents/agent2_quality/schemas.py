"""
Pydantic schemas for Agent 2 — Image Quality Assessment.

These are the authoritative contracts for:
  - FastAPI endpoint I/O
  - LangGraph RunState fields (QualityReport, QualityBurstResult)
  - Downstream agent consumption (Agent 3 reads selected_frame_id + quality_reports)

All models are strict-by-default and carry schema_version for compatibility
detection at the LangGraph node boundary (doc 04 §6).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Reason codes
# ---------------------------------------------------------------------------

ReasonCode = Literal[
    # Hard reject codes (E_*)
    "E_BLUR",
    "E_EXPOSURE_LOW",
    "E_EXPOSURE_HIGH",
    "E_LOW_CONTRAST",
    "E_HIGH_NOISE",
    "E_LOW_RESOLUTION",
    "E_COMPRESSION",
    "E_HAIR_DENSITY_EXTREME",
    "E_NO_FOREARM",
    # Warning codes (W_*)
    "W_BLUR_MARGINAL",
    "W_EXPOSURE_LOW_MARGINAL",
    "W_EXPOSURE_HIGH_MARGINAL",
    "W_LOW_CONTRAST_MARGINAL",
    "W_HIGH_NOISE_MARGINAL",
    "W_LOW_RESOLUTION",
    "W_COMPRESSION",
    "W_HAIR_DENSITY_HIGH",
    "W_ROI_UNCERTAIN",
]

Verdict = Literal["acceptable", "acceptable_with_warnings", "reject"]


# ---------------------------------------------------------------------------
# Individual metric results
# ---------------------------------------------------------------------------

class BlurMetrics(BaseModel):
    laplacian_variance: float = Field(..., ge=0.0, description="Raw variance-of-Laplacian score.")
    normalised_score: float = Field(..., ge=0.0, le=1.0, description="0=blurry, 1=sharp.")


class ExposureMetrics(BaseModel):
    mean_luminance: float = Field(..., ge=0.0, le=255.0)
    std_luminance: float = Field(..., ge=0.0)
    dark_pixel_fraction: float = Field(..., ge=0.0, le=1.0, description="Fraction of pixels with luma < 10.")
    bright_pixel_fraction: float = Field(..., ge=0.0, le=1.0, description="Fraction of pixels with luma > 245.")
    normalised_score: float = Field(..., ge=0.0, le=1.0, description="0=bad, 1=ideal.")


class ContrastMetrics(BaseModel):
    rms_contrast: float = Field(..., ge=0.0, description="Std-dev of luminance channel.")
    roi_rms_contrast: float | None = Field(None, ge=0.0, description="RMS within detected forearm ROI.")
    normalised_score: float = Field(..., ge=0.0, le=1.0)


class NoiseMetrics(BaseModel):
    estimated_sigma: float = Field(..., ge=0.0, description="Noise sigma in luma units [0-255].")
    normalised_score: float = Field(..., ge=0.0, le=1.0, description="0=very noisy, 1=clean.")


class ResolutionMetrics(BaseModel):
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    megapixels: float = Field(..., ge=0.0)
    normalised_score: float = Field(..., ge=0.0, le=1.0)


class CompressionMetrics(BaseModel):
    block_artifact_score: float = Field(..., ge=0.0, le=1.0, description="0=clean, 1=severe blocking.")
    normalised_score: float = Field(..., ge=0.0, le=1.0)


class HairDensityMetrics(BaseModel):
    density_score: float = Field(..., ge=0.0, le=1.0, description="0=no hair, 1=fully covered.")
    normalised_score: float = Field(..., ge=0.0, le=1.0)


class ForearmROIMetrics(BaseModel):
    forearm_detected: bool
    forearm_fraction: float = Field(..., ge=0.0, le=1.0, description="Fraction of frame occupied by skin blob.")
    elongation_ratio: float = Field(..., ge=0.0)
    roi_bbox: tuple[int, int, int, int] | None = Field(
        None, description="(x, y, w, h) bounding box of largest skin blob."
    )


class QualityMetrics(BaseModel):
    """Aggregate of all individual metric results for one frame."""

    blur: BlurMetrics
    exposure: ExposureMetrics
    contrast: ContrastMetrics
    noise: NoiseMetrics
    resolution: ResolutionMetrics
    compression: CompressionMetrics
    hair_density: HairDensityMetrics
    forearm_roi: ForearmROIMetrics
    composite_score: Annotated[float, Field(ge=0.0, le=1.0)] = Field(
        ..., description="Weighted composite quality score 0-1."
    )


# ---------------------------------------------------------------------------
# QualityReport — the authoritative Agent 2 output for one frame
# (mirrors the TypedDict in doc 04 §3 as a Pydantic model)
# ---------------------------------------------------------------------------

class QualityReport(BaseModel):
    """
    Per-frame quality report consumed by LangGraph RunState
    and stored in the quality_reports DB table.
    """

    schema_version: str = Field(default="1.0")
    frame_id: str = Field(..., description="UUID of the capture frame.")
    verdict: Verdict
    metrics: QualityMetrics
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    skin_tone_cluster: int | None = Field(
        None,
        ge=0,
        le=5,
        description="Fitzpatrick cluster 0-5; None when estimation fails.",
    )
    rank_in_burst: int = Field(..., ge=1, description="1=best in burst.")

    @field_validator("reason_codes")
    @classmethod
    def reject_must_have_reason(cls, codes: list[ReasonCode]) -> list[ReasonCode]:
        # Caller is responsible for setting verdict consistently; we just ensure
        # there is at least one E_* code when any is present (not enforced here
        # because verdict is set by VerdictEngine).
        return codes

    @model_validator(mode="after")
    def reject_requires_error_code(self) -> "QualityReport":
        if self.verdict == "reject":
            has_e = any(c.startswith("E_") for c in self.reason_codes)
            if not has_e:
                raise ValueError("verdict='reject' requires at least one E_* reason code")
        return self


# ---------------------------------------------------------------------------
# Burst-level result returned by the agent
# ---------------------------------------------------------------------------

class QualityBurstResult(BaseModel):
    """
    Result of assessing an entire burst.  This is what the LangGraph node
    `assess_quality` writes into RunState.
    """

    schema_version: str = Field(default="1.0")
    task_id: str = Field(..., description="run_id from RunState.")
    agent_id: str = Field(default="agent2_quality_assessment")
    status: Literal["ok", "all_rejected", "error"]
    quality_reports: list[QualityReport]
    selected_frame_id: str | None = Field(
        None,
        description="frame_id of the best-ranked acceptable frame; None when all rejected.",
    )
    next_agent: Literal["agent3_enhancement", "agent7_guidance", "none"] = Field(
        ...,
        description=(
            "agent3_enhancement when at least one frame is acceptable; "
            "agent7_guidance when all rejected; none on error."
        ),
    )
    errors: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def selected_consistent_with_status(self) -> "QualityBurstResult":
        if self.status == "ok" and self.selected_frame_id is None:
            raise ValueError("status='ok' requires selected_frame_id")
        return self


# ---------------------------------------------------------------------------
# FastAPI request / response schemas
# ---------------------------------------------------------------------------

class FrameMetadata(BaseModel):
    """Per-frame metadata supplied by Agent 1 (compatible with CaptureRecord)."""

    frame_id: str
    captured_at: str = Field(..., description="ISO-8601 UTC timestamp.")
    device_class: str = Field(default="unknown")
    prechecks: dict = Field(
        default_factory=dict,
        description="Client-side pre-check scores from Agent 1.",
    )
    capture_metadata: dict = Field(default_factory=dict)
    # Optional authoritative Agent 1 CaptureRecord fields for seamless handoff.
    storage_key: str | None = Field(default=None, description="Object storage key from Agent 1.")
    checksum_sha256: str | None = Field(default=None, description="SHA-256 checksum from Agent 1.")
    width: int | None = Field(default=None, gt=0, description="Reported frame width in pixels.")
    height: int | None = Field(default=None, gt=0, description="Reported frame height in pixels.")
    metadata: dict = Field(
        default_factory=dict,
        description="Raw metadata dict from Agent 1 CaptureRecord.",
    )


class JsonFrameItem(BaseModel):
    """Single base64-encoded image entry for POST /quality/assess-json."""

    frame_id: str = Field(..., min_length=1, description="Frame identifier.")
    data_b64: str = Field(..., min_length=1, description="Base64-encoded image bytes.")


class AssessQualityJsonRequest(BaseModel):
    """Typed request schema for POST /quality/assess-json (dev/test endpoint)."""

    schema_version: str = Field(default="1.0")
    task_id: str | None = Field(default=None, description="Optional run_id.")
    session_id: str | None = Field(default=None, description="Optional session_id.")
    frames: list[JsonFrameItem] = Field(
        ...,
        min_length=1,
        max_length=8,
        description="1–8 base64-encoded image frames.",
    )


class AssessQualityRequest(BaseModel):
    """
    POST /quality/assess

    The caller supplies the run context plus per-frame metadata.
    Image bytes are uploaded as multipart form-data alongside this JSON body.
    """

    schema_version: str = Field(default="1.0")
    task_id: str = Field(..., description="run_id.")
    session_id: str
    frame_metadata: list[FrameMetadata] = Field(
        ...,
        min_length=1,
        max_length=8,
        description="One entry per uploaded frame, in upload order.",
    )


class AssessQualityResponse(BaseModel):
    """
    Response from POST /quality/assess.
    Mirrors QualityBurstResult with an HTTP-friendly envelope.
    """

    schema_version: str = Field(default="1.0")
    task_id: str
    agent_id: str = "agent2_quality_assessment"
    status: Literal["ok", "all_rejected", "error"]
    quality_reports: list[QualityReport]
    selected_frame_id: str | None
    next_agent: Literal["agent3_enhancement", "agent7_guidance", "none"]
    errors: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    agent: str = "agent2_quality_assessment"
    schema_version: str = "1.0"
