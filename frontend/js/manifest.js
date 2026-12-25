import { CONFIG } from "./config.js";

/**
 * Compute lowercase hex SHA-256 digest of a Uint8Array/ArrayBuffer.
 * Uses Web Crypto API when available (HTTPS / localhost).
 */
export async function computeSha256Hex(bufferOrBytes) {
  const bytes =
    bufferOrBytes instanceof Uint8Array
      ? bufferOrBytes
      : new Uint8Array(bufferOrBytes);

  if (globalThis.crypto?.subtle?.digest) {
    const hashBuffer = await globalThis.crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(hashBuffer))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("");
  }
  throw new Error(
    "Web Crypto SHA-256 is unavailable (requires HTTPS or localhost secure context)."
  );
}

/**
 * Lightweight device class identifier matching docs/agents/01-image-acquisition-agent.md §3.4.
 */
export function detectDeviceClass(userAgent = "") {
  const ua = String(userAgent);
  if (/iPhone|iPad|iPod/i.test(ua)) {
    const iosMatch = ua.match(/OS (\d+)[_.](\d+)/i);
    const ver = iosMatch ? `-${iosMatch[1]}` : "";
    if (/CriOS/i.test(ua)) return `ios-chrome${ver}`;
    return `ios-safari${ver}`;
  }
  if (/Android/i.test(ua)) {
    const andMatch = ua.match(/Android (\d+)/i);
    const ver = andMatch ? `-${andMatch[1]}` : "";
    if (/Firefox/i.test(ua)) return `android-firefox${ver}`;
    return `android-chrome${ver}`;
  }
  if (/Chrome/i.test(ua)) return "desktop-chrome";
  if (/Safari/i.test(ua)) return "desktop-safari";
  if (/Firefox/i.test(ua)) return "desktop-firefox";
  return "unknown";
}

export function getOrientationLock() {
  const orient = globalThis.screen?.orientation?.type;
  if (typeof orient === "string") {
    return orient.includes("landscape") ? "landscape" : "portrait";
  }
  if (typeof globalThis.innerWidth === "number" && typeof globalThis.innerHeight === "number") {
    return globalThis.innerWidth > globalThis.innerHeight ? "landscape" : "portrait";
  }
  return null;
}

/**
 * Build manifest JSON payload matching docs/agents/01-image-acquisition-agent.md §3.4.
 */
export function buildManifestPayload(frames, { runId = null, deviceClass = null } = {}) {
  const resolvedDeviceClass = deviceClass || detectDeviceClass(globalThis.navigator?.userAgent || "");
  return {
    schema_version: CONFIG.SCHEMA_VERSION,
    run_id: runId,
    frames: frames.map((f) => ({
      frame_ref: f.frameRef,
      filename: f.filename || `${f.frameRef}.png`,
      captured_at: f.capturedAt,
      sha256: f.sha256,
      width: f.width,
      height: f.height,
      source: f.source,
      torch_on: f.torchOn ?? null,
      orientation_lock: f.orientationLock ?? getOrientationLock(),
      prechecks: {
        blur: f.prechecks?.blur ?? null,
        exposure: f.prechecks?.exposure ?? null,
        motion_flag: Boolean(f.prechecks?.motion_flag),
        prechecks_passed: f.prechecks?.prechecks_passed ?? null,
      },
      device_class: resolvedDeviceClass,
      settings_reported: {
        iso: f.settingsReported?.iso ?? null,
        exposure_time: f.settingsReported?.exposure_time ?? null,
        focus_mode: f.settingsReported?.focus_mode ?? null,
        white_balance_mode: f.settingsReported?.white_balance_mode ?? null,
        frame_rate: f.settingsReported?.frame_rate ?? null,
        facing_mode: f.settingsReported?.facing_mode ?? null,
      },
      retry_count: f.retryCount || 0,
    })),
  };
}
