import { CONFIG } from "./config.js";
import { computeSha256Hex, detectDeviceClass } from "./manifest.js";

/**
 * Create a consented capture session via POST /api/v1/sessions.
 * Camera stream MUST NOT start before this resolves successfully.
 */
export async function createConsentedSession(consentAcknowledged) {
  const copyBytes = new TextEncoder().encode(CONFIG.CONSENT_COPY);
  const consentTextHash = await computeSha256Hex(copyBytes);

  const response = await fetch(`${CONFIG.API_BASE}/sessions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      schema_version: CONFIG.SCHEMA_VERSION,
      consent_acknowledged: Boolean(consentAcknowledged),
      consent_text_hash: consentTextHash,
      client_meta: {
        user_agent: navigator.userAgent || "",
        device_class: detectDeviceClass(navigator.userAgent || ""),
        screen: `${window.screen?.width || 0}x${window.screen?.height || 0}`,
        locale: navigator.language || null,
      },
    }),
  });

  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const err = new Error(body.detail || "Failed to record session consent.");
    err.code = body.code || "E_CONSENT_REQUIRED";
    err.status = response.status;
    throw err;
  }
  return body;
}

/**
 * Revoke session consent immediately so further uploads are blocked server-side.
 */
export async function revokeSessionConsent(sessionId) {
  const response = await fetch(`${CONFIG.API_BASE}/sessions/${encodeURIComponent(sessionId)}/revoke`, {
    method: "POST",
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const err = new Error(body.detail || "Failed to revoke session consent.");
    err.code = body.code || "E_INTERNAL";
    err.status = response.status;
    throw err;
  }
  return body;
}
