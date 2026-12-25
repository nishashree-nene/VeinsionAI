import { CONFIG } from "./config.js";
import { buildManifestPayload } from "./manifest.js";

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * UploadQueue submits captured frames + manifest via multipart POST
 * with exponential backoff retries (0.5s, 1s, 2s, max 3) and consent-expiry handling.
 */
export async function uploadBurstFrames({
  sessionId,
  frames,
  runId = null,
  onStatus = null,
}) {
  const maxRetries = CONFIG.UPLOAD_MAX_RETRIES;
  let lastError = null;

  for (let attempt = 0; attempt <= maxRetries; attempt += 1) {
    if (typeof onStatus === "function") {
      onStatus({
        state: attempt === 0 ? "uploading" : "retrying",
        attempt,
        maxRetries,
      });
    }

    const formData = new FormData();
    const manifestFrames = frames.map((f) => ({ ...f, retryCount: attempt }));
    const manifest = buildManifestPayload(manifestFrames, { runId });

    for (const frame of frames) {
      formData.append("frames", frame.blob, frame.filename || `${frame.frameRef}.png`);
    }
    formData.append("manifest", JSON.stringify(manifest));

    try {
      const response = await fetch(
        `${CONFIG.API_BASE}/sessions/${encodeURIComponent(sessionId)}/captures`,
        {
          method: "POST",
          body: formData,
        }
      );

      const body = await response.json().catch(() => ({}));

      if (response.ok) {
        return { ok: true, status: response.status, data: body };
      }

      // Never retry consent expiry or non-retryable client validation errors
      if (body.code === "E_CONSENT_EXPIRED" || response.status === 403) {
        return {
          ok: false,
          consentExpired: true,
          status: response.status,
          error: body,
        };
      }

      const retryable = Boolean(body.retryable) || response.status >= 500 || response.status === 429;
      if (!retryable || attempt === maxRetries) {
        return {
          ok: false,
          consentExpired: false,
          status: response.status,
          error: body,
        };
      }

      lastError = body;
    } catch (networkErr) {
      lastError = {
        code: "E_NETWORK",
        detail: networkErr?.message || "Network error during upload.",
        retryable: true,
      };
      if (attempt === maxRetries) {
        return {
          ok: false,
          consentExpired: false,
          status: 0,
          error: lastError,
        };
      }
    }

    const waitMs = CONFIG.UPLOAD_BACKOFF_MS[attempt] ?? 2000;
    await sleep(waitMs);
  }

  return {
    ok: false,
    consentExpired: false,
    status: 0,
    error: lastError || { code: "E_UPLOAD", detail: "Upload failed after retries." },
  };
}
