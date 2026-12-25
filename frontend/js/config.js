export const CONFIG = {
  API_BASE: "/api/v1",
  SCHEMA_VERSION: "1.0",
  ALLOWED_MIME_TYPES: ["image/jpeg", "image/png", "image/webp"],
  MAX_FRAME_BYTES: 12 * 1024 * 1024, // 12 MB
  MAX_BURST_FRAMES: 8,
  DEFAULT_BURST_SIZE: 3,
  MIN_BURST_SPACING_MS: 300,
  MIN_SHORT_SIDE: 480,
  MIN_LONG_SIDE: 640,
  MAX_DIMENSION: 8192,
  PRECHECK_MAX_SIDE: 480,
  BLUR_MIN_THRESHOLD: 0.08,
  EXPOSURE_MIN: 0.12,
  EXPOSURE_MAX: 0.92,
  MOTION_HIST_THRESHOLD: 0.35,
  UPLOAD_MAX_RETRIES: 3,
  UPLOAD_BACKOFF_MS: [500, 1000, 2000],
  CONSENT_COPY:
    "VeinVision AI non-clinical forearm imaging consent v1.0. " +
    "RGB forearm images only; stored up to 30 days; consent may be revoked anytime.",
};
