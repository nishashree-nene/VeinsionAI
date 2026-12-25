import { captureBurst } from "./burst.js";
import { CameraSession, mapCameraError } from "./camera.js";
import { CONFIG } from "./config.js";
import { createConsentedSession, revokeSessionConsent } from "./consent.js";
import { computeSha256Hex, getOrientationLock } from "./manifest.js";
import { analyzeFrameBlob } from "./prechecks.js";
import { uploadBurstFrames } from "./uploader.js";

const state = {
  session: null,
  runId: null,
  frames: [], // captured FrameItem objects awaiting upload
  uploadedMap: new Map(), // frameRef -> CaptureUploadItem
  rejectedMap: new Map(), // frameRef -> RejectedFrameItem
  frameCounter: 0,
  lastHistogram: null,
  cameraSession: null,
};

// DOM references
const el = {
  sessionBadge: document.getElementById("session-badge"),
  btnRevokeTop: document.getElementById("btn-revoke-top"),
  globalAlert: document.getElementById("global-alert"),

  viewConsent: document.getElementById("view-consent"),
  consentCheckbox: document.getElementById("consent-checkbox"),
  btnGrantConsent: document.getElementById("btn-grant-consent"),

  viewCamera: document.getElementById("view-camera"),
  burstSize: document.getElementById("burst-size"),
  cameraError: document.getElementById("camera-error"),
  cameraErrorTitle: document.getElementById("camera-error-title"),
  cameraErrorDetail: document.getElementById("camera-error-detail"),
  btnRetryCamera: document.getElementById("btn-retry-camera"),
  cameraVideo: document.getElementById("camera-video"),
  captureFlash: document.getElementById("capture-flash"),
  captureProgressPill: document.getElementById("capture-progress-pill"),
  cameraCapabilities: document.getElementById("camera-capabilities"),
  btnTorch: document.getElementById("btn-torch"),
  btnCaptureBurst: document.getElementById("btn-capture-burst"),
  fileFallbackInput: document.getElementById("file-fallback-input"),

  viewPreview: document.getElementById("view-preview"),
  frameCountBadge: document.getElementById("frame-count-badge"),
  previewGrid: document.getElementById("preview-grid"),
  btnRecaptureAll: document.getElementById("btn-recapture-all"),
  btnAddFrame: document.getElementById("btn-add-frame"),
  btnUploadBurst: document.getElementById("btn-upload-burst"),

  viewReceipt: document.getElementById("view-receipt"),
  receiptSummary: document.getElementById("receipt-summary"),
  receiptSessionId: document.getElementById("receipt-session-id"),
  receiptRunId: document.getElementById("receipt-run-id"),
  receiptList: document.getElementById("receipt-list"),
  btnRetryFailed: document.getElementById("btn-retry-failed"),
  btnNewCapture: document.getElementById("btn-new-capture"),
  btnRevokeBottom: document.getElementById("btn-revoke-bottom"),

  modal: document.getElementById("preview-modal"),
  modalBackdrop: document.getElementById("modal-backdrop"),
  btnCloseModal: document.getElementById("btn-close-modal"),
  modalTitle: document.getElementById("modal-title"),
  modalImage: document.getElementById("modal-image"),
  modalMeta: document.getElementById("modal-meta"),
};

state.cameraSession = new CameraSession(el.cameraVideo);

function showAlert(message, kind = "info") {
  el.globalAlert.textContent = message;
  el.globalAlert.className = `alert alert-${kind}`;
  el.globalAlert.classList.remove("hidden");
}

function clearAlert() {
  el.globalAlert.classList.add("hidden");
  el.globalAlert.textContent = "";
}

function showView(viewName) {
  el.viewConsent.classList.toggle("hidden", viewName !== "consent");
  el.viewCamera.classList.toggle("hidden", viewName !== "camera");
  el.viewPreview.classList.toggle("hidden", viewName !== "preview");
  el.viewReceipt.classList.toggle("hidden", viewName !== "receipt");
}

function updateSessionUI() {
  if (state.session) {
    const shortId = state.session.session_id.slice(0, 8);
    el.sessionBadge.textContent = `Consented · ${shortId}`;
    el.sessionBadge.className = "badge badge-ok";
    el.btnRevokeTop.classList.remove("hidden");
  } else {
    el.sessionBadge.textContent = "No session";
    el.sessionBadge.className = "badge badge-muted";
    el.btnRevokeTop.classList.add("hidden");
  }
}

function clearFrames() {
  for (const frame of state.frames) {
    if (frame.previewUrl) {
      URL.revokeObjectURL(frame.previewUrl);
    }
  }
  state.frames = [];
  state.lastHistogram = null;
}

function extensionForMime(mime) {
  if (mime === "image/png") return "png";
  if (mime === "image/webp") return "webp";
  return "jpg";
}

async function startCameraView() {
  showView("camera");
  el.cameraError.classList.add("hidden");
  el.btnCaptureBurst.disabled = true;
  el.btnTorch.disabled = true;
  el.cameraCapabilities.textContent = "Requesting rear camera access…";

  try {
    const report = await state.cameraSession.start();
    el.cameraCapabilities.textContent = report.summary;
    el.btnCaptureBurst.disabled = false;
    el.btnTorch.disabled = !report.torchSupported;
    el.btnTorch.textContent = report.torchOn ? "Torch On" : "Torch Off";
    el.btnTorch.setAttribute("aria-pressed", String(report.torchOn));
  } catch (err) {
    const mapped = mapCameraError(err);
    el.cameraErrorTitle.textContent = mapped.title;
    el.cameraErrorDetail.textContent = mapped.detail;
    el.cameraError.classList.remove("hidden");
    el.cameraCapabilities.textContent = "Camera unavailable — use Retry Camera or Import Photo.";
  }
}

function triggerFlash() {
  el.captureFlash.classList.add("active");
  setTimeout(() => el.captureFlash.classList.remove("active"), 130);
}

async function buildFrameRecord({ blob, source, capturedAt, torchOn, settingsReported, filename }) {
  state.frameCounter += 1;
  const frameRef = `b${state.frameCounter}`;
  const bytes = new Uint8Array(await blob.arrayBuffer());
  const sha256 = await computeSha256Hex(bytes);
  const analysis = await analyzeFrameBlob(blob, state.lastHistogram);
  state.lastHistogram = analysis.prechecks.histogram;

  const mime = blob.type || "image/png";
  const resolvedName = filename || `${frameRef}.${extensionForMime(mime)}`;
  const previewUrl = URL.createObjectURL(blob);

  return {
    frameRef,
    filename: resolvedName,
    blob,
    mimeType: mime,
    sizeBytes: blob.size,
    width: analysis.width,
    height: analysis.height,
    capturedAt: capturedAt || new Date().toISOString(),
    sha256,
    source,
    torchOn: torchOn ?? null,
    orientationLock: getOrientationLock(),
    settingsReported: settingsReported || {
      iso: null,
      exposure_time: null,
      focus_mode: null,
      white_balance_mode: null,
      frame_rate: null,
      facing_mode: null,
    },
    prechecks: {
      blur: analysis.prechecks.blur,
      exposure: analysis.prechecks.exposure,
      motion_flag: analysis.prechecks.motion_flag,
      prechecks_passed: analysis.prechecks.prechecks_passed,
    },
    validation: analysis.validation,
    previewUrl,
  };
}

function renderPreviewGrid() {
  el.previewGrid.innerHTML = "";
  el.frameCountBadge.textContent = `${state.frames.length} ${state.frames.length === 1 ? "frame" : "frames"}`;

  state.frames.forEach((frame, idx) => {
    const card = document.createElement("article");
    card.className = "frame-card";

    const thumbBtn = document.createElement("button");
    thumbBtn.type = "button";
    thumbBtn.className = "frame-thumb-btn";
    thumbBtn.setAttribute("aria-label", `Inspect frame ${frame.frameRef}`);
    const img = document.createElement("img");
    img.src = frame.previewUrl;
    img.alt = `Captured forearm frame ${frame.frameRef}`;
    thumbBtn.appendChild(img);
    thumbBtn.addEventListener("click", () => openModal(frame));

    const body = document.createElement("div");
    body.className = "frame-body";

    const titleRow = document.createElement("div");
    titleRow.className = "frame-title-row";
    const strong = document.createElement("strong");
    strong.textContent = `#${idx + 1} (${frame.frameRef})`;

    const badge = document.createElement("span");
    if (!frame.validation.valid) {
      badge.className = "badge badge-err";
      badge.textContent = "Invalid";
    } else if (frame.prechecks.prechecks_passed) {
      badge.className = "badge badge-ok";
      badge.textContent = "OK";
    } else {
      badge.className = "badge badge-warn";
      badge.textContent = "Advisory";
    }
    titleRow.append(strong, badge);

    const stats = document.createElement("div");
    stats.className = "frame-stats";
    const kb = (frame.sizeBytes / 1024).toFixed(0);
    const dimLine = document.createElement("span");
    dimLine.textContent = `${frame.width}×${frame.height} · ${kb} KB`;
    const checkLine = document.createElement("span");
    checkLine.textContent = `Blur: ${frame.prechecks.blur} · Exp: ${frame.prechecks.exposure}`;
    const sourceLine = document.createElement("span");
    sourceLine.textContent = `Source: ${frame.source}`;
    stats.append(dimLine, checkLine, sourceLine);

    if (!frame.validation.valid) {
      const errLine = document.createElement("span");
      errLine.style.color = "#fecaca";
      errLine.textContent = frame.validation.issues[0];
      stats.appendChild(errLine);
    } else if (frame.prechecks.motion_flag) {
      const warnLine = document.createElement("span");
      warnLine.style.color = "#fde68a";
      warnLine.textContent = "Possible motion detected";
      stats.appendChild(warnLine);
    }

    const retakeBtn = document.createElement("button");
    retakeBtn.type = "button";
    retakeBtn.className = "btn btn-secondary btn-sm";
    retakeBtn.textContent = "Remove Frame";
    retakeBtn.addEventListener("click", () => {
      if (frame.previewUrl) URL.revokeObjectURL(frame.previewUrl);
      state.frames = state.frames.filter((f) => f.frameRef !== frame.frameRef);
      renderPreviewGrid();
      if (state.frames.length === 0) {
        startCameraView();
      }
    });

    body.append(titleRow, stats, retakeBtn);
    card.append(thumbBtn, body);
    el.previewGrid.appendChild(card);
  });

  el.btnUploadBurst.disabled = state.frames.length === 0;
}

function openModal(frame) {
  el.modalTitle.textContent = `Frame ${frame.frameRef} (${frame.width}×${frame.height})`;
  el.modalImage.src = frame.previewUrl;
  el.modalMeta.textContent = JSON.stringify(
    {
      frame_ref: frame.frameRef,
      mime_type: frame.mimeType,
      size_bytes: frame.sizeBytes,
      sha256: frame.sha256,
      source: frame.source,
      captured_at: frame.capturedAt,
      torch_on: frame.torchOn,
      prechecks: frame.prechecks,
      validation: frame.validation,
      settings_reported: frame.settingsReported,
    },
    null,
    2
  );
  el.modal.classList.remove("hidden");
}

function closeModal() {
  el.modal.classList.add("hidden");
  el.modalImage.removeAttribute("src");
}

function renderReceipt() {
  el.receiptSessionId.textContent = state.session?.session_id || "—";
  el.receiptRunId.textContent = state.runId || "—";
  el.receiptList.innerHTML = "";

  const acceptedCount = state.uploadedMap.size;
  const rejectedCount = state.rejectedMap.size;

  if (rejectedCount === 0 && acceptedCount > 0) {
    el.receiptSummary.textContent = `All ${acceptedCount} frame(s) validated, EXIF-stripped, checksum-verified, and stored.`;
  } else if (acceptedCount > 0 && rejectedCount > 0) {
    el.receiptSummary.textContent = `${acceptedCount} frame(s) stored; ${rejectedCount} frame(s) rejected by server validation.`;
  } else {
    el.receiptSummary.textContent = "No frames were accepted by the server. Review errors below.";
  }

  for (const item of state.uploadedMap.values()) {
    const row = document.createElement("div");
    row.className = "receipt-item";

    const head = document.createElement("div");
    head.className = "receipt-item-head";
    const title = document.createElement("strong");
    title.textContent = `${item.frame_ref} → ${item.frame_id.slice(0, 8)}…`;
    const badge = document.createElement("span");
    badge.className = "badge badge-ok";
    badge.textContent = `${item.deduplicated ? "Deduplicated" : "Stored"} · ${item.width}×${item.height}`;
    head.append(title, badge);

    const hashLine = document.createElement("span");
    hashLine.textContent = "SHA-256 (stored): ";
    const codeEl = document.createElement("code");
    codeEl.textContent = item.checksum_sha256;
    hashLine.appendChild(codeEl);

    const infoLine = document.createElement("span");
    infoLine.textContent = `Pre-check advisory: ${item.prechecks_passed ? "passed" : "flagged"} · EXIF stripped: yes`;

    const link = document.createElement("a");
    link.href = item.image_url;
    link.target = "_blank";
    link.rel = "noopener";
    link.textContent = "View sanitized image";

    row.append(head, hashLine, infoLine, link);
    el.receiptList.appendChild(row);
  }

  for (const rej of state.rejectedMap.values()) {
    const row = document.createElement("div");
    row.className = "receipt-item";

    const head = document.createElement("div");
    head.className = "receipt-item-head";
    const title = document.createElement("strong");
    title.textContent = rej.frame_ref;
    const badge = document.createElement("span");
    badge.className = "badge badge-err";
    badge.textContent = `${rej.code} (HTTP ${rej.status})`;
    head.append(title, badge);

    const detail = document.createElement("span");
    detail.textContent = rej.detail;

    row.append(head, detail);
    el.receiptList.appendChild(row);
  }

  const hasRetryable = Array.from(state.rejectedMap.values()).some((r) => r.retryable);
  el.btnRetryFailed.classList.toggle("hidden", !hasRetryable);
  showView("receipt");
}

async function performUpload(framesToUpload) {
  if (!state.session) {
    showAlert("Session consent is required before uploading.", "warning");
    showView("consent");
    return;
  }

  clearAlert();
  el.btnUploadBurst.disabled = true;
  el.btnRetryFailed.disabled = true;

  const result = await uploadBurstFrames({
    sessionId: state.session.session_id,
    frames: framesToUpload,
    runId: state.runId,
    onStatus: ({ state: s, attempt, maxRetries }) => {
      if (s === "uploading") {
        showAlert(`Uploading ${framesToUpload.length} frame(s) to FastAPI…`, "info");
      } else if (s === "retrying") {
        showAlert(`Network issue — retrying upload (${attempt}/${maxRetries})…`, "warning");
      }
    },
  });

  el.btnUploadBurst.disabled = false;
  el.btnRetryFailed.disabled = false;

  if (result.consentExpired) {
    state.cameraSession.stop();
    state.session = null;
    updateSessionUI();
    showAlert("Your session consent expired or was revoked. Please re-consent to upload.", "error");
    showView("consent");
    return;
  }

  if (result.ok) {
    clearAlert();
    state.runId = result.data.run_id;
    for (const c of result.data.captures || []) {
      state.uploadedMap.set(c.frame_ref, c);
      state.rejectedMap.delete(c.frame_ref);
    }
    for (const r of result.data.rejected || []) {
      state.rejectedMap.set(r.frame_ref, r);
    }
    state.cameraSession.stop();
    renderReceipt();
    return;
  }

  // Entire upload batch failed
  const errBody = result.error || {};
  state.runId = errBody.run_id || state.runId;
  if (Array.isArray(errBody.rejected) && errBody.rejected.length > 0) {
    for (const r of errBody.rejected) {
      state.rejectedMap.set(r.frame_ref, r);
    }
  } else {
    for (const f of framesToUpload) {
      state.rejectedMap.set(f.frameRef, {
        frame_ref: f.frameRef,
        code: errBody.code || "E_UPLOAD_VALIDATION",
        status: result.status || 0,
        detail: errBody.detail || "Upload failed.",
        retryable: Boolean(errBody.retryable),
      });
    }
  }
  showAlert(errBody.detail || "Upload failed. Check rejected frames below.", "error");
  renderReceipt();
}

async function handleRevokeConsent() {
  state.cameraSession.stop();
  const currentId = state.session?.session_id;
  if (currentId) {
    try {
      await revokeSessionConsent(currentId);
    } catch {
      // Clear local session regardless so client immediately stops capturing/uploading
    }
  }
  clearFrames();
  state.session = null;
  state.runId = null;
  state.uploadedMap.clear();
  state.rejectedMap.clear();
  el.consentCheckbox.checked = false;
  el.btnGrantConsent.disabled = true;
  updateSessionUI();
  showAlert("Consent revoked. Camera stopped and further uploads are blocked.", "warning");
  showView("consent");
}

// Event bindings
el.consentCheckbox.addEventListener("change", () => {
  el.btnGrantConsent.disabled = !el.consentCheckbox.checked;
});

el.btnGrantConsent.addEventListener("click", async () => {
  clearAlert();
  el.btnGrantConsent.disabled = true;
  el.btnGrantConsent.textContent = "Creating session…";
  try {
    state.session = await createConsentedSession(el.consentCheckbox.checked);
    updateSessionUI();
    await startCameraView();
  } catch (err) {
    showAlert(err.message || "Could not create consented session.", "error");
  } finally {
    el.btnGrantConsent.textContent = "Grant Consent & Open Camera";
    el.btnGrantConsent.disabled = !el.consentCheckbox.checked;
  }
});

el.btnRetryCamera.addEventListener("click", () => startCameraView());

el.btnTorch.addEventListener("click", async () => {
  const on = await state.cameraSession.toggleTorch();
  el.btnTorch.textContent = on ? "Torch On" : "Torch Off";
  el.btnTorch.setAttribute("aria-pressed", String(on));
});

el.btnCaptureBurst.addEventListener("click", async () => {
  if (!state.session) {
    showView("consent");
    return;
  }
  clearAlert();
  const count = Number(el.burstSize.value) || CONFIG.DEFAULT_BURST_SIZE;
  el.btnCaptureBurst.disabled = true;
  el.captureProgressPill.classList.remove("hidden");

  try {
    const rawFrames = await captureBurst(state.cameraSession, count, ({ current, total }) => {
      el.captureProgressPill.textContent = `Capturing ${current} / ${total}…`;
      triggerFlash();
    });

    el.captureProgressPill.textContent = "Computing SHA-256 & pre-checks…";
    for (const raw of rawFrames) {
      const item = await buildFrameRecord(raw);
      state.frames.push(item);
    }

    state.cameraSession.stop();
    renderPreviewGrid();
    showView("preview");
  } catch (err) {
    showAlert(err.message || "Failed to capture frame burst.", "error");
  } finally {
    el.captureProgressPill.classList.add("hidden");
    el.btnCaptureBurst.disabled = false;
  }
});

el.fileFallbackInput.addEventListener("change", async (event) => {
  const files = Array.from(event.target.files || []);
  event.target.value = "";
  if (files.length === 0) return;

  if (!state.session) {
    showAlert("Grant consent before importing photos.", "warning");
    showView("consent");
    return;
  }

  clearAlert();
  const limited = files.slice(0, CONFIG.MAX_BURST_FRAMES - state.frames.length);
  if (limited.length === 0) {
    showAlert(`Maximum burst size is ${CONFIG.MAX_BURST_FRAMES} frames.`, "warning");
    return;
  }

  try {
    for (const file of limited) {
      const item = await buildFrameRecord({
        blob: file,
        source: "file_upload",
        capturedAt: new Date(file.lastModified || Date.now()).toISOString(),
        torchOn: null,
        filename: file.name,
      });
      state.frames.push(item);
    }
    state.cameraSession.stop();
    renderPreviewGrid();
    showView("preview");
  } catch (err) {
    showAlert(err.message || "Failed to process selected image(s).", "error");
  }
});

el.btnRecaptureAll.addEventListener("click", () => {
  clearFrames();
  state.uploadedMap.clear();
  state.rejectedMap.clear();
  state.runId = null;
  startCameraView();
});

el.btnAddFrame.addEventListener("click", () => {
  if (state.frames.length >= CONFIG.MAX_BURST_FRAMES) {
    showAlert(`Maximum ${CONFIG.MAX_BURST_FRAMES} frames per burst.`, "warning");
    return;
  }
  startCameraView();
});

el.btnUploadBurst.addEventListener("click", () => {
  if (state.frames.length === 0) return;
  performUpload(state.frames);
});

el.btnRetryFailed.addEventListener("click", () => {
  const retryRefs = new Set(
    Array.from(state.rejectedMap.values())
      .filter((r) => r.retryable)
      .map((r) => r.frame_ref)
  );
  const subset = state.frames.filter((f) => retryRefs.has(f.frameRef));
  if (subset.length > 0) {
    performUpload(subset);
  }
});

el.btnNewCapture.addEventListener("click", () => {
  clearFrames();
  state.uploadedMap.clear();
  state.rejectedMap.clear();
  state.runId = null;
  clearAlert();
  startCameraView();
});

el.btnRevokeTop.addEventListener("click", handleRevokeConsent);
el.btnRevokeBottom.addEventListener("click", handleRevokeConsent);
el.btnCloseModal.addEventListener("click", closeModal);
el.modalBackdrop.addEventListener("click", closeModal);

window.addEventListener("beforeunload", () => {
  state.cameraSession.stop();
  clearFrames();
});

// Initial screen: consent gate only (camera NOT started)
updateSessionUI();
showView("consent");
