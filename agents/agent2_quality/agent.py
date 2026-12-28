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


def _decode_image(raw: bytes) -> np.ndarray:
    """Decode raw bytes into a BGR uint8 numpy array."""
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("cv2.imdecode returned None — image bytes may be corrupt.")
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
) -> QualityBurstResult:
    """
    High-level entry point for the FastAPI endpoint and LangGraph node.

    Parameters
    ----------
    frames:
        List of (frame_id, raw_image_bytes) pairs.
    cfg:
        Agent2Config; defaults to singleton.

    Returns
    -------
    QualityBurstResult with ranked reports and selected_frame_id.
    """
    from agents.agent2_quality.config import settings as _settings
    cfg = cfg or _settings

    task_id = str(uuid.uuid4())
    errors: list[str] = []
    reports: list[QualityReport] = []

    for frame_id, raw in frames:
        try:
            img = _decode_image(raw)
            report = assess_frame(img, frame_id, cfg=cfg)
            reports.append(report)
        except Exception as exc:
            logger.exception("frame_assessment_failed", extra={"extra_fields": {"frame_id": frame_id}})
            errors.append(f"{frame_id}: {exc}")

    if not reports:
        return QualityBurstResult(
            task_id=task_id,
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
        task_id=task_id,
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
        state["captures"] — list of CaptureRecord dicts (must include
        frame_id and storage_key; images are loaded from local path or bytes
        stored in state["_frame_bytes"] by the ingestion node).

    Writes:
        state["quality_reports"]   list[QualityReport]
        state["selected_frame_id"] str | None
        state["errors"]            list[AgentError] (appended)

    The node is intentionally thin: image loading is the responsibility of
    the caller (orchestrator injects _frame_bytes into state before calling).
    """
    from agents.agent2_quality.config import settings as _settings

    captures: list[dict] = state.get("captures", [])
    frame_bytes: dict[str, bytes] = state.get("_frame_bytes", {})
    existing_errors: list[dict] = state.get("errors", [])

    pairs: list[tuple[str, bytes]] = [
        (cap["frame_id"], frame_bytes[cap["frame_id"]])
        for cap in captures
        if cap["frame_id"] in frame_bytes
    ]

    if not pairs:
        return {
            "quality_reports": [],
            "selected_frame_id": None,
            "errors": existing_errors + [
                {
                    "agent": "agent2_quality_assessment",
                    "code": "E_NO_FRAME_BYTES",
                    "detail": "No frame bytes available in state for quality assessment.",
                }
            ],
        }

    result = assess_frames_from_bytes(pairs, cfg=_settings)

    node_errors = [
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
