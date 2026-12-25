import { CONFIG } from "./config.js";

/**
 * Pure grayscale pre-check calculation (testable in both browser and Node.js).
 * Computes:
 *  - blur: normalized variance-of-Laplacian approximation [0..1+]
 *  - exposure: mean luminance / 255 in [0..1]
 *  - histogram: 16-bin normalized luminance histogram for inter-frame motion check
 *  - motion_flag: true when histogram distance exceeds threshold AND blur is low
 */
export function computePrechecksFromGrayscale(gray, width, height, prevHistogram = null, thresholds = {}) {
  const blurMin = thresholds.blurMin ?? CONFIG.BLUR_MIN_THRESHOLD;
  const exposureMin = thresholds.exposureMin ?? CONFIG.EXPOSURE_MIN;
  const exposureMax = thresholds.exposureMax ?? CONFIG.EXPOSURE_MAX;
  const motionThreshold = thresholds.motionThreshold ?? CONFIG.MOTION_HIST_THRESHOLD;

  const pixelCount = width * height;
  if (pixelCount <= 0 || gray.length < pixelCount) {
    return {
      blur: 0,
      exposure: 0,
      motion_flag: false,
      prechecks_passed: false,
      histogram: new Array(16).fill(0),
    };
  }

  // Mean luminance + 16-bin histogram
  const histogram = new Array(16).fill(0);
  let sumLum = 0;
  for (let i = 0; i < pixelCount; i += 1) {
    const v = gray[i];
    sumLum += v;
    const bin = Math.min(15, v >> 4);
    histogram[bin] += 1;
  }
  const exposure = Math.max(0, Math.min(1, sumLum / (pixelCount * 255)));
  for (let b = 0; b < 16; b += 1) {
    histogram[b] /= pixelCount;
  }

  // Variance of 4-neighbor Laplacian on interior pixels
  let lapSum = 0;
  let lapSqSum = 0;
  let lapCount = 0;
  for (let y = 1; y < height - 1; y += 1) {
    const row = y * width;
    for (let x = 1; x < width - 1; x += 1) {
      const idx = row + x;
      const lap =
        gray[idx - width] +
        gray[idx + width] +
        gray[idx - 1] +
        gray[idx + 1] -
        4 * gray[idx];
      lapSum += lap;
      lapSqSum += lap * lap;
      lapCount += 1;
    }
  }

  let variance = 0;
  if (lapCount > 0) {
    const mean = lapSum / lapCount;
    variance = Math.max(0, lapSqSum / lapCount - mean * mean);
  }
  // Normalize Laplacian variance onto a human-readable scale (~0..1 for typical photos)
  const blur = Math.round(Math.min(1, variance / 900) * 1000) / 1000;
  const exposureRounded = Math.round(exposure * 1000) / 1000;

  // L1 inter-frame histogram distance (0..2)
  let motionFlag = false;
  if (Array.isArray(prevHistogram) && prevHistogram.length === 16) {
    let histDist = 0;
    for (let b = 0; b < 16; b += 1) {
      histDist += Math.abs(histogram[b] - prevHistogram[b]);
    }
    if (histDist > motionThreshold && blur < blurMin * 1.5) {
      motionFlag = true;
    }
  }

  const prechecksPassed =
    blur >= blurMin && exposureRounded >= exposureMin && exposureRounded <= exposureMax && !motionFlag;

  return {
    blur,
    exposure: exposureRounded,
    motion_flag: motionFlag,
    prechecks_passed: prechecksPassed,
    histogram,
  };
}

/**
 * Validate image file type, byte size, and decoded dimensions on client (advisory).
 * Server-side validation remains authoritative.
 */
export function validateFrameClientSide({ mimeType, sizeBytes, width, height }) {
  const issues = [];
  if (!CONFIG.ALLOWED_MIME_TYPES.includes(mimeType)) {
    issues.push(`Unsupported file type (${mimeType || "unknown"}). Use JPEG, PNG, or WebP.`);
  }
  if (sizeBytes <= 0) {
    issues.push("Image file is empty.");
  } else if (sizeBytes > CONFIG.MAX_FRAME_BYTES) {
    const mb = (sizeBytes / (1024 * 1024)).toFixed(1);
    issues.push(`File size (${mb} MB) exceeds 12 MB limit.`);
  }
  const shortSide = Math.min(width, height);
  const longSide = Math.max(width, height);
  if (shortSide < CONFIG.MIN_SHORT_SIDE || longSide < CONFIG.MIN_LONG_SIDE) {
    issues.push(
      `Dimensions (${width}×${height}) are below minimum ${CONFIG.MIN_LONG_SIDE}×${CONFIG.MIN_SHORT_SIDE}.`
    );
  }
  if (width > CONFIG.MAX_DIMENSION || height > CONFIG.MAX_DIMENSION) {
    issues.push(`Dimensions (${width}×${height}) exceed maximum ${CONFIG.MAX_DIMENSION}×${CONFIG.MAX_DIMENSION}.`);
  }
  return { valid: issues.length === 0, issues };
}

/**
 * Decode a Blob in the browser, inspect dimensions, and compute advisory pre-checks
 * on a downscaled grayscale buffer (<= 480 px long side).
 */
export async function analyzeFrameBlob(blob, prevHistogram = null) {
  const objectUrl = URL.createObjectURL(blob);
  try {
    const img = await new Promise((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error("Could not decode image preview."));
      el.src = objectUrl;
    });

    const width = img.naturalWidth;
    const height = img.naturalHeight;
    const scale = Math.min(1, CONFIG.PRECHECK_MAX_SIDE / Math.max(width, height));
    const dw = Math.max(8, Math.round(width * scale));
    const dh = Math.max(8, Math.round(height * scale));

    const canvas = document.createElement("canvas");
    canvas.width = dw;
    canvas.height = dh;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, dw, dh);
    const rgba = ctx.getImageData(0, 0, dw, dh).data;

    const gray = new Uint8ClampedArray(dw * dh);
    for (let i = 0, p = 0; i < rgba.length; i += 4, p += 1) {
      // ITU-R BT.601 luma
      gray[p] = Math.round(0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2]);
    }

    const prechecks = computePrechecksFromGrayscale(gray, dw, dh, prevHistogram);
    const validation = validateFrameClientSide({
      mimeType: blob.type,
      sizeBytes: blob.size,
      width,
      height,
    });

    return { width, height, prechecks, validation };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}
