import { CONFIG } from "./config.js";

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * BurstScheduler captures N = 3..5 frames with spacing >= 300 ms.
 * Never performs best-frame selection on the client (that belongs to Agent 2).
 */
export async function captureBurst(cameraSession, count = CONFIG.DEFAULT_BURST_SIZE, onProgress) {
  const clampedCount = Math.max(1, Math.min(CONFIG.MAX_BURST_FRAMES, Number(count) || CONFIG.DEFAULT_BURST_SIZE));
  const captured = [];

  for (let i = 0; i < clampedCount; i += 1) {
    if (typeof onProgress === "function") {
      onProgress({ current: i + 1, total: clampedCount });
    }
    const frame = await cameraSession.captureFrame();
    captured.push(frame);
    if (i < clampedCount - 1) {
      await delay(CONFIG.MIN_BURST_SPACING_MS);
    }
  }

  return captured;
}
