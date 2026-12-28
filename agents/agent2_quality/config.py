"""
Configurable thresholds and settings for Agent 2 — Image Quality Assessment.

All numeric thresholds live here so they can be overridden via environment
variables or a .env file without touching any logic code.

Environment variable prefix: AGENT2_
Example: AGENT2_BLUR_REJECT_THRESHOLD=80.0
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, model_validator


class BlurConfig(BaseSettings):
    """Laplacian-variance thresholds for sharpness assessment."""

    # Variance-of-Laplacian score below which a frame is flagged blurry.
    reject_threshold: float = Field(
        default=30.0,
        description="Laplacian variance below this → E_BLUR reject.",
    )
    warning_threshold: float = Field(
        default=50.0,
        description="Laplacian variance below this → W_BLUR_MARGINAL warning.",
    )
    # Downscale long-side to this before computing, to normalise resolution.
    compute_max_dim: int = Field(
        default=1024,
        description="Downscale long side to this before Laplacian.",
    )

    model_config = SettingsConfigDict(env_prefix="AGENT2_BLUR_", env_file=".env", extra="ignore")


class ExposureConfig(BaseSettings):
    """Histogram-based exposure thresholds (values in [0, 255] luminance)."""

    # Mean luminance bounds
    underexposed_mean_threshold: float = Field(
        default=40.0,
        description="Mean luma below this → E_EXPOSURE_LOW.",
    )
    overexposed_mean_threshold: float = Field(
        default=220.0,
        description="Mean luma above this → E_EXPOSURE_HIGH.",
    )
    # Warning band (between reject and warning → W_EXPOSURE_*)
    underexposed_warn_threshold: float = Field(
        default=60.0,
        description="Mean luma below this → W_EXPOSURE_LOW_MARGINAL.",
    )
    overexposed_warn_threshold: float = Field(
        default=200.0,
        description="Mean luma above this → W_EXPOSURE_HIGH_MARGINAL.",
    )
    # Percentage of pixels in saturated zones (< 10 or > 245)
    dark_pixel_fraction_reject: float = Field(
        default=0.60,
        description="Fraction of pixels below luma 10 that triggers reject.",
    )
    bright_pixel_fraction_reject: float = Field(
        default=0.60,
        description="Fraction of pixels above luma 245 that triggers reject.",
    )

    model_config = SettingsConfigDict(env_prefix="AGENT2_EXPOSURE_", env_file=".env", extra="ignore")


class ContrastConfig(BaseSettings):
    """RMS and local contrast thresholds."""

    rms_reject_threshold: float = Field(
        default=15.0,
        description="RMS contrast (std of luma) below this → E_LOW_CONTRAST reject.",
    )
    rms_warning_threshold: float = Field(
        default=25.0,
        description="RMS contrast below this → W_LOW_CONTRAST warning.",
    )

    model_config = SettingsConfigDict(env_prefix="AGENT2_CONTRAST_", env_file=".env", extra="ignore")


class NoiseConfig(BaseSettings):
    """Noise estimation thresholds (sigma in luma units [0-255])."""

    high_noise_reject_threshold: float = Field(
        default=25.0,
        description="Estimated noise sigma above this → E_HIGH_NOISE reject.",
    )
    high_noise_warn_threshold: float = Field(
        default=15.0,
        description="Estimated noise sigma above this → W_HIGH_NOISE warning.",
    )

    model_config = SettingsConfigDict(env_prefix="AGENT2_NOISE_", env_file=".env", extra="ignore")


class ResolutionConfig(BaseSettings):
    """Minimum acceptable image dimensions."""

    min_width: int = Field(
        default=640,
        description="Minimum frame width in pixels → E_LOW_RESOLUTION if below.",
    )
    min_height: int = Field(
        default=480,
        description="Minimum frame height in pixels → E_LOW_RESOLUTION if below.",
    )
    warn_width: int = Field(
        default=1280,
        description="Width below this triggers W_LOW_RESOLUTION warning.",
    )
    warn_height: int = Field(
        default=720,
        description="Height below this triggers W_LOW_RESOLUTION warning.",
    )

    model_config = SettingsConfigDict(env_prefix="AGENT2_RES_", env_file=".env", extra="ignore")


class CompressionConfig(BaseSettings):
    """JPEG block-artifact detection thresholds."""

    # Score is 0-1; higher → more blocking visible.
    reject_threshold: float = Field(
        default=0.65,
        description="Compression artifact score above this → E_COMPRESSION reject.",
    )
    warning_threshold: float = Field(
        default=0.45,
        description="Compression artifact score above this → W_COMPRESSION warning.",
    )

    model_config = SettingsConfigDict(env_prefix="AGENT2_COMPRESSION_", env_file=".env", extra="ignore")


class HairDensityConfig(BaseSettings):
    """Gabor-energy-based hair density thresholds."""

    # 0-1 normalised score; higher → denser hair coverage.
    extreme_reject_threshold: float = Field(
        default=0.95,
        description="Hair density above this → E_HAIR_DENSITY_EXTREME reject.",
    )
    high_warning_threshold: float = Field(
        default=0.70,
        description="Hair density above this → W_HAIR_DENSITY_HIGH warning.",
    )

    model_config = SettingsConfigDict(env_prefix="AGENT2_HAIR_", env_file=".env", extra="ignore")


class ForearmROIConfig(BaseSettings):
    """Forearm presence / framing heuristics."""

    # Minimum fraction of frame that must be detected as skin-coloured forearm.
    min_forearm_fraction: float = Field(
        default=0.10,
        description="Skin-region area fraction below this → E_NO_FOREARM.",
    )
    warn_forearm_fraction: float = Field(
        default=0.25,
        description="Fraction below this → W_ROI_UNCERTAIN (small ROI).",
    )
    # Minimum aspect-ratio of bounding box of the largest skin blob
    # (forearm is elongated; a near-square blob may not be forearm).
    min_elongation_ratio: float = Field(
        default=1.3,
        description="BB aspect ratio below this → W_ROI_UNCERTAIN.",
    )

    model_config = SettingsConfigDict(env_prefix="AGENT2_ROI_", env_file=".env", extra="ignore")


class ScoringWeights(BaseSettings):
    """Weights for the composite quality score (must sum to 1.0)."""

    sharpness: float = Field(default=0.30)
    exposure: float = Field(default=0.20)
    contrast: float = Field(default=0.20)
    noise: float = Field(default=0.10)
    compression: float = Field(default=0.10)
    hair: float = Field(default=0.10)

    model_config = SettingsConfigDict(env_prefix="AGENT2_WEIGHT_", env_file=".env", extra="ignore")

    def validate_sum(self) -> None:
        total = (
            self.sharpness
            + self.exposure
            + self.contrast
            + self.noise
            + self.compression
            + self.hair
        )
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"ScoringWeights must sum to 1.0, got {total:.6f}")


class Agent2Config(BaseSettings):
    """Top-level configuration that aggregates all sub-configs."""

    blur: BlurConfig = Field(default_factory=BlurConfig)
    exposure: ExposureConfig = Field(default_factory=ExposureConfig)
    contrast: ContrastConfig = Field(default_factory=ContrastConfig)
    noise: NoiseConfig = Field(default_factory=NoiseConfig)
    resolution: ResolutionConfig = Field(default_factory=ResolutionConfig)
    compression: CompressionConfig = Field(default_factory=CompressionConfig)
    hair: HairDensityConfig = Field(default_factory=HairDensityConfig)
    roi: ForearmROIConfig = Field(default_factory=ForearmROIConfig)
    weights: ScoringWeights = Field(default_factory=ScoringWeights)

    # Service-level settings
    max_frame_bytes: int = Field(
        default=12 * 1024 * 1024,
        gt=0,
        description="Maximum accepted raw image payload size in bytes (12 MB default).",
    )
    max_dimension: int = Field(
        default=8192,
        gt=0,
        description="Maximum accepted frame width or height in pixels.",
    )
    service_host: str = Field(default="0.0.0.0", description="Bind host")
    service_port: int = Field(default=8002, description="Bind port")
    log_level: str = Field(default="INFO")
    schema_version: str = Field(default="1.0")

    model_config = SettingsConfigDict(env_prefix="AGENT2_", env_file=".env", extra="ignore")

    @model_validator(mode="after")
    def _validate_weights(self) -> "Agent2Config":
        self.weights.validate_sum()
        return self


# Singleton — import this everywhere.
settings = Agent2Config()
