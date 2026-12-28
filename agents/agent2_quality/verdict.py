"""
Verdict engine for Agent 2.

Translates per-metric scores and threshold config into:
  - a list of reason codes (E_* = reject-level, W_* = warning-level)
  - a final verdict: "acceptable" | "acceptable_with_warnings" | "reject"
  - a composite quality score (0-1)

Design rules
------------
1. ANY E_* code → verdict = "reject".
2. No E_*, but ≥1 W_* code → "acceptable_with_warnings".
3. No codes → "acceptable".
4. Composite score = weighted sum of per-metric normalised scores.
   The weights come from ScoringWeights in config.py.
   The score is computed even for rejected frames so it can be used as a
   ranking signal within a rejected burst.
"""

from __future__ import annotations

from agents.agent2_quality.config import Agent2Config
from agents.agent2_quality.schemas import (
    CompressionMetrics,
    ContrastMetrics,
    BlurMetrics,
    ExposureMetrics,
    ForearmROIMetrics,
    HairDensityMetrics,
    NoiseMetrics,
    QualityMetrics,
    ReasonCode,
    ResolutionMetrics,
    Verdict,
)


def _blur_codes(m: BlurMetrics, cfg: Agent2Config) -> list[ReasonCode]:
    v = m.laplacian_variance
    if v < cfg.blur.reject_threshold:
        return ["E_BLUR"]
    if v < cfg.blur.warning_threshold:
        return ["W_BLUR_MARGINAL"]
    return []


def _exposure_codes(m: ExposureMetrics, cfg: Agent2Config) -> list[ReasonCode]:
    codes: list[ReasonCode] = []
    luma = m.mean_luminance

    # Reject band
    if luma < cfg.exposure.underexposed_mean_threshold:
        codes.append("E_EXPOSURE_LOW")
    elif luma > cfg.exposure.overexposed_mean_threshold:
        codes.append("E_EXPOSURE_HIGH")
    # Saturated pixel fraction override
    elif m.dark_pixel_fraction >= cfg.exposure.dark_pixel_fraction_reject:
        codes.append("E_EXPOSURE_LOW")
    elif m.bright_pixel_fraction >= cfg.exposure.bright_pixel_fraction_reject:
        codes.append("E_EXPOSURE_HIGH")
    # Warning band (only if no reject already)
    elif luma < cfg.exposure.underexposed_warn_threshold:
        codes.append("W_EXPOSURE_LOW_MARGINAL")
    elif luma > cfg.exposure.overexposed_warn_threshold:
        codes.append("W_EXPOSURE_HIGH_MARGINAL")

    return codes


def _contrast_codes(m: ContrastMetrics, cfg: Agent2Config) -> list[ReasonCode]:
    rms = m.rms_contrast
    if rms < cfg.contrast.rms_reject_threshold:
        return ["E_LOW_CONTRAST"]
    if rms < cfg.contrast.rms_warning_threshold:
        return ["W_LOW_CONTRAST_MARGINAL"]
    return []


def _noise_codes(m: NoiseMetrics, cfg: Agent2Config) -> list[ReasonCode]:
    sigma = m.estimated_sigma
    if sigma >= cfg.noise.high_noise_reject_threshold:
        return ["E_HIGH_NOISE"]
    if sigma >= cfg.noise.high_noise_warn_threshold:
        return ["W_HIGH_NOISE_MARGINAL"]
    return []


def _resolution_codes(m: ResolutionMetrics, cfg: Agent2Config) -> list[ReasonCode]:
    if m.width < cfg.resolution.min_width or m.height < cfg.resolution.min_height:
        return ["E_LOW_RESOLUTION"]
    if m.width < cfg.resolution.warn_width or m.height < cfg.resolution.warn_height:
        return ["W_LOW_RESOLUTION"]
    return []


def _compression_codes(m: CompressionMetrics, cfg: Agent2Config) -> list[ReasonCode]:
    score = m.block_artifact_score
    if score >= cfg.compression.reject_threshold:
        return ["E_COMPRESSION"]
    if score >= cfg.compression.warning_threshold:
        return ["W_COMPRESSION"]
    return []


def _hair_codes(m: HairDensityMetrics, cfg: Agent2Config) -> list[ReasonCode]:
    score = m.density_score
    if score >= cfg.hair.extreme_reject_threshold:
        return ["E_HAIR_DENSITY_EXTREME"]
    if score >= cfg.hair.high_warning_threshold:
        return ["W_HAIR_DENSITY_HIGH"]
    return []


def _roi_codes(m: ForearmROIMetrics, cfg: Agent2Config) -> list[ReasonCode]:
    if not m.forearm_detected:
        if m.forearm_fraction < cfg.roi.min_forearm_fraction:
            return ["E_NO_FOREARM"]
        # Fraction present but elongation fails → uncertain
        return ["W_ROI_UNCERTAIN"]
    if m.forearm_fraction < cfg.roi.warn_forearm_fraction:
        return ["W_ROI_UNCERTAIN"]
    if m.elongation_ratio < cfg.roi.min_elongation_ratio:
        return ["W_ROI_UNCERTAIN"]
    return []


def _composite_score(metrics: QualityMetrics, cfg: Agent2Config) -> float:
    w = cfg.weights
    score = (
        w.sharpness   * metrics.blur.normalised_score
        + w.exposure  * metrics.exposure.normalised_score
        + w.contrast  * metrics.contrast.normalised_score
        + w.noise     * metrics.noise.normalised_score
        + w.compression * metrics.compression.normalised_score
        + w.hair      * metrics.hair_density.normalised_score
    )
    return float(max(0.0, min(1.0, score)))


def compute_verdict(
    blur: BlurMetrics,
    exposure: ExposureMetrics,
    contrast: ContrastMetrics,
    noise: NoiseMetrics,
    resolution: ResolutionMetrics,
    compression: CompressionMetrics,
    hair_density: HairDensityMetrics,
    forearm_roi: ForearmROIMetrics,
    cfg: Agent2Config | None = None,
) -> tuple[Verdict, list[ReasonCode], QualityMetrics]:
    """
    Derive verdict, reason codes, and composite score from per-metric results.

    Parameters
    ----------
    *metrics: individual metric objects
    cfg: Agent2Config (defaults to singleton settings)

    Returns
    -------
    (verdict, reason_codes, quality_metrics_with_composite)
    """
    from agents.agent2_quality.config import settings as _settings
    cfg = cfg or _settings

    all_codes: list[ReasonCode] = []
    all_codes.extend(_blur_codes(blur, cfg))
    all_codes.extend(_exposure_codes(exposure, cfg))
    all_codes.extend(_contrast_codes(contrast, cfg))
    all_codes.extend(_noise_codes(noise, cfg))
    all_codes.extend(_resolution_codes(resolution, cfg))
    all_codes.extend(_compression_codes(compression, cfg))
    all_codes.extend(_hair_codes(hair_density, cfg))
    all_codes.extend(_roi_codes(forearm_roi, cfg))

    # Build metrics object (composite filled below)
    quality_metrics = QualityMetrics(
        blur=blur,
        exposure=exposure,
        contrast=contrast,
        noise=noise,
        resolution=resolution,
        compression=compression,
        hair_density=hair_density,
        forearm_roi=forearm_roi,
        composite_score=0.0,  # placeholder
    )
    composite = _composite_score(quality_metrics, cfg)
    # Rebuild with actual composite (Pydantic models are immutable by default,
    # so we use model_copy).
    quality_metrics = quality_metrics.model_copy(update={"composite_score": composite})

    has_reject = any(c.startswith("E_") for c in all_codes)
    has_warn   = any(c.startswith("W_") for c in all_codes)

    if has_reject:
        verdict: Verdict = "reject"
    elif has_warn:
        verdict = "acceptable_with_warnings"
    else:
        verdict = "acceptable"

    return verdict, all_codes, quality_metrics
