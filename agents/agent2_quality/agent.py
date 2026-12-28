"""
Agent 2 — Image Quality Assessment: main orchestrator.

This module exposes two entry points:

1. assess_frame(image, frame_id, cfg) → QualityReport
   Runs the full pipeline for a single frame.  Used directly by the FastAPI
   endpoint and by the LangGraph node.

2. assess_quality_node(state) → dict
   LangGraph node function.  Reads state["captures"], runs assess_frame for
   each capture's image bytes, runs the burst ranker, and returns the state
   delta containing quality_reports and selected_frame_id.

The original input image is NEVER modified; all operations use copies or
read-only array views.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

import cv2
import numpy as np

from agents.agent2_quality.burst_ranker import rank_burst
from agents.agent2_quality.config import Agent2Config
from agents.agent2_quality.logging_config import get_logger, log_step
from agents.agent2_quality.metrics.blur import compute_blur
from agents.agent2_quality.metrics.compression import compute_compression
from agents.agent2_quality.metrics.exposure import compute_exposure
from agents.agent2_quality.metrics.noise import compute_noise
from agents.agent2_quality.metrics.resolution import compute_resolution
from agents.agent2_quality.roi.forearm_detector import detect_forearm_roi
from agents.agent2_quality.roi.roi_quality import roi_contrast, roi_hair_density
from agents.agent2_quality.schemas import (
    QualityBurstResult,
    QualityReport,
)
from agents.agent2_quality.skin_tone import estimate_skin_tone
from agents.agent2_quality.verdict import compute_verdict

logger = get_logger(__name__)


def validate_image_array(image: np.ndarray, *, max_dimension: int | None = None) -> None:
    """Validate a decoded image array before metric extraction.

    Raises ValueError with a descriptive message on invalid inputs.
    """
    if not isinstance(image, np.ndarray):
        raise ValueError(f"Expected numpy.ndarray image, got {type(image).__name__}.")
    if image.size == 0:
        raise ValueError("Image array is empty.")
    if image.ndim not in (2, 3):
        raise ValueError(f"Image must be 2D or 3D array, got shape {image.shape}.")
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError(f"Image dimensions must be positive, got {w}x{h}.")
    if max_dimension is not None and (w > max_dimension or h > max_dimension):
        raise ValueError(
            f"Image dimensions {w}x{h} exceed maximum allowed dimension {max_dimension}."
        )
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError(
            f"3D image must have 3 (BGR) or 4 (BGRA) channels, got {image.shape[2]}."
        )
    if image.dtype != np.uint8:
        raise ValueError(f"Image dtype must be uint8, got {image.dtype}.")


def _decode_image(
    raw: bytes,
    *,
    max_frame_bytes: int | None = None,
    max_dimension: int | None = None,
) -> np.ndarray:
    """Validate raw bytes and decode them into a BGR uint8 numpy array."""
    if not isinstance(raw, (bytes, bytearray, memoryview)) or len(raw) == 0:
        raise ValueError("Image payload is empty.")
    if max_frame_bytes is not None and len(raw) > max_frame_bytes:
        raise ValueError(
            f"Image payload ({len(raw)} bytes) exceeds max_frame_bytes ({max_frame_bytes})."
        )

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Unable to decode image bytes — format unsupported or data corrupt.")

    validate_image_array(img, max_dimension=max_dimension)
    return img


def assess_frame(
    image: np.ndarray,
    frame_id: str,
    cfg: Agent2Config | None = None,
) -> QualityReport:
    """
    Run the full quality assessment pipeline on a single decoded frame.

    Parameters
    ----------
    image:
        BGR uint8 numpy array.  NOT modified.
    frame_id:
        UUID string identifying the frame (from Agent 1 CaptureRecord).
    cfg:
        Agent2Config; defaults to module-level singleton.

    Returns
    -------
    QualityReport — includes verdict, all metrics, reason codes,
    skin_tone_cluster (may be None), and rank_in_burst=1 (caller
    must update rank after burst ranking).
    """
    from agents.agent2_quality.config import settings as _settings
    cfg = cfg or _settings

    validate_image_array(image, max_dimension=cfg.max_dimension)

    extra = {"frame_id": frame_id}

    with log_step(logger, "assess_frame", **extra) as ctx:
        # 1. Resolution — cheapest check first; if resolution is fatal we still
        #    run everything for a complete report (useful for guidance).
        with log_step(logger, "resolution", **extra):
            res_metrics = compute_resolution(image, cfg=cfg.resolution)

        # 2. Blur
        with log_step(logger, "blur", **extra):
            blur_metrics = compute_blur(image, cfg=cfg.blur)

        # 3. Exposure
        with log_step(logger, "exposure", **extra):
            exp_metrics = compute_exposure(image, cfg=cfg.exposure)

        # 4. Noise
        with log_step(logger, "noise", **extra):
            noise_metrics = compute_noise(image, cfg=cfg.noise)

        # 5. Compression
        with log_step(logger, "compression", **extra):
            comp_metrics = compute_compression(image, cfg=cfg.compression)

        # 6. Forearm ROI detection (returns mask for downstream use)
        with log_step(logger, "forearm_roi", **extra):
            roi_metrics, roi_mask = detect_forearm_roi(image, cfg=cfg.roi)

        # 7. Contrast — ROI-restricted when mask available
        with log_step(logger, "contrast", **extra):
            contrast_metrics = roi_contrast(image, roi_mask, cfg=cfg)

        # 8. Hair density — ROI-restricted
        with log_step(logger, "hair_density", **extra):
            hair_metrics = roi_hair_density(image, roi_mask, cfg=cfg)

        # 9. Skin tone cluster (fairness gating — stored, never alters thresholds)
        with log_step(logger, "skin_tone", **extra):
            skin_tone = estimate_skin_tone(image, roi_mask=roi_mask if roi_mask.any() else None)

        # 10. Verdict
        with log_step(logger, "verdict", **extra) as vctx:
            verdict, reason_codes, quality_metrics = compute_verdict(
                blur=blur_metrics,
                exposure=exp_metrics,
                contrast=contrast_metrics,
                noise=noise_metrics,
                resolution=res_metrics,
                compression=comp_metrics,
                hair_density=hair_metrics,
                forearm_roi=roi_metrics,
                cfg=cfg,
            )
            vctx["verdict"] = verdict
            vctx["reason_codes"] = reason_codes

        ctx["verdict"] = verdict
        ctx["composite_score"] = quality_metrics.composite_score

    return QualityReport(
        frame_id=frame_id,
        verdict=verdict,
        metrics=quality_metrics,
        reason_codes=reason_codes,
        skin_tone_cluster=skin_tone,
        rank_in_burst=1,  # placeholder; burst_ranker will overwrite
    )


def assess_frames_from_bytes(
    frames: list[tuple[str, bytes]],
    cfg: Agent2Config | None = None,
    task_id: str | None = None,
) -> QualityBurstResult:
    """
    High-level entry point for the FastAPI endpoint and LangGraph node.

    Parameters
    ----------
    frames:
        List of (frame_id, raw_image_bytes) pairs.
    cfg:
        Agent2Config; defaults to singleton.
    task_id:
        Optional run_id / task_id to propagate into QualityBurstResult.

    Returns
    -------
    QualityBurstResult with ranked reports and selected_frame_id.
    """
    from agents.agent2_quality.config import settings as _settings
    cfg = cfg or _settings

    effective_task_id = task_id or str(uuid.uuid4())
    errors: list[str] = []
    reports: list[QualityReport] = []

    for frame_id, raw in frames:
        try:
            img = _decode_image(
                raw,
                max_frame_bytes=cfg.max_frame_bytes,
                max_dimension=cfg.max_dimension,
            )
            report = assess_frame(img, frame_id, cfg=cfg)
            reports.append(report)
        except Exception as exc:
            logger.exception("frame_assessment_failed", extra={"extra_fields": {"frame_id": frame_id}})
            errors.append(f"{frame_id}: {exc}")

    if not reports:
        return QualityBurstResult(
            schema_version=cfg.schema_version,
            task_id=effective_task_id,
            status="error",
            quality_reports=[],
            selected_frame_id=None,
            next_agent="none",
            errors=errors or ["All frames failed to decode or assess."],
        )

    ranked_reports, selected_frame_id = rank_burst(reports)

    if selected_frame_id is None:
        status = "all_rejected"
        next_agent = "agent7_guidance"
    else:
        status = "ok"
        next_agent = "agent3_enhancement"

    return QualityBurstResult(
        schema_version=cfg.schema_version,
        task_id=effective_task_id,
        status=status,
        quality_reports=ranked_reports,
        selected_frame_id=selected_frame_id,
        next_agent=next_agent,
        errors=errors,
    )


# ---------------------------------------------------------------------------
# LangGraph node function
# ---------------------------------------------------------------------------

def assess_quality_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    LangGraph node: assess_quality.

    Reads:
        state["captures"] — list of Agent 1 CaptureRecord dicts (frame_id,
            storage_key, checksum_sha256, width, height, captured_at,
            device_class, prechecks, metadata).
        state["_frame_bytes"] — optional dict mapping frame_id → raw bytes.
        state["_storage"] — optional storage adapter exposing `.get(storage_key) -> bytes`.
        state["run_id"] — optional run identifier propagated as task_id.
        state["schema_version"] — optional version checked per doc 04 §6.

    Writes:
        state["quality_reports"]   list[dict] (serialised QualityReport)
        state["selected_frame_id"] str | None
        state["errors"]            list[dict] (appended)
    """
    from agents.agent2_quality.config import settings as _settings

    existing_errors: list[dict] = list(state.get("errors", []))
    incoming_version = state.get("schema_version")
    if incoming_version is not None and incoming_version != _settings.schema_version:
        return {
            "quality_reports": [],
            "selected_frame_id": None,
            "errors": existing_errors + [
                {
                    "agent": "agent2_quality_assessment",
                    "code": "E_SCHEMA_VERSION_MISMATCH",
                    "detail": (
                        f"Unsupported schema_version '{incoming_version}'; "
                        f"expected '{_settings.schema_version}'."
                    ),
                }
            ],
        }

    captures: list[dict] = state.get("captures", [])
    frame_bytes: dict[str, bytes] = state.get("_frame_bytes", {})
    storage = state.get("_storage")

    pairs: list[tuple[str, bytes]] = []
    load_errors: list[dict] = []
    for cap in captures:
        frame_id = cap.get("frame_id")
        if not frame_id:
            load_errors.append(
                {
                    "agent": "agent2_quality_assessment",
                    "code": "E_FRAME_ASSESSMENT",
                    "detail": "CaptureRecord missing required 'frame_id'.",
                }
            )
            continue
        if frame_id in frame_bytes:
            pairs.append((frame_id, frame_bytes[frame_id]))
        elif storage is not None and cap.get("storage_key"):
            try:
                pairs.append((frame_id, storage.get(cap["storage_key"])))
            except Exception as exc:
                logger.exception(
                    "storage_load_failed",
                    extra={"extra_fields": {"frame_id": frame_id, "storage_key": cap.get("storage_key")}},
                )
                load_errors.append(
                    {
                        "agent": "agent2_quality_assessment",
                        "code": "E_FRAME_LOAD_FAILED",
                        "detail": f"{frame_id}: {exc}",
                    }
                )

    if not pairs:
        return {
            "quality_reports": [],
            "selected_frame_id": None,
            "errors": existing_errors + load_errors + [
                {
                    "agent": "agent2_quality_assessment",
                    "code": "E_NO_FRAME_BYTES",
                    "detail": "No frame bytes available in state for quality assessment.",
                }
            ],
        }

    result = assess_frames_from_bytes(
        pairs,
        cfg=_settings,
        task_id=state.get("run_id"),
    )

    node_errors = load_errors + [
        {
            "agent": "agent2_quality_assessment",
            "code": "E_FRAME_ASSESSMENT",
            "detail": e,
        }
        for e in result.errors
    ]

    return {
        "quality_reports": [r.model_dump() for r in result.quality_reports],
        "selected_frame_id": result.selected_frame_id,
        "errors": existing_errors + node_errors,
    }
