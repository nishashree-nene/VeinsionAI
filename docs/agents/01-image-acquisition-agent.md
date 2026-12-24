# Agent 1 — Image Acquisition Agent: Architecture and Specification

Status: specification (v1.0). Implementation is scheduled for milestone M1 (doc 07).

## 1. Purpose and Boundaries

Agent 1 owns the path from "user aims a smartphone camera at a forearm" to "the server holds
validated, metadata-rich capture records ready for quality assessment". It is the only agent
with a client-side presence; its server-side half is the ingestion boundary of the system.

Out of scope for Agent 1:
- Judging whether an image is good enough to analyze (Agent 2's verdict), beyond cheap
  client-side pre-checks whose purpose is to save upload quota, not to make final decisions.
- Any vein detection, enhancement, or classification.
- Long-term retention policy enforcement (backend retention job).

## 2. Component Architecture

```
┌─ Browser (capture client) ───────────────────────────────────────────────┐
│ CaptureController (JS module)                                            │
│  ├── CameraSession: getUserMedia constraints, track settings polling      │
│  ├── BurstScheduler: 3–5 frame capture, spacing ≥ 300 ms                 │
│  ├── PrecheckUnit: blur/exposure heuristics per frame (canvas-based)     │
│  ├── ManifestBuilder: per-frame metadata + SHA-256 checksums            │
│  └── UploadQueue: chunked upload, retry/backoff, resume tokens           │
└───────────────┬──────────────────────────────────────────────────────────┘
                │ multipart POST /sessions/{id}/captures (+ manifest)
┌───────────────▼──────── Server (ingestion service) ─────────────────────┐
│ IngestionController (FastAPI)                                            │
│  ├── Validator: MIME sniff, size, dimension sanity, decode attempt        │
│  ├── Sanitizer: strip EXIF/GPS, re-encode-neutral storage copy           │
│  ├── ChecksumVerifier: compare manifest sha256 vs computed                │
│  ├── StorageWriter: object-storage put + key assignment                   │
│  └── CaptureRegistrar: DB capture rows + RunState.captures injection     │
└──────────────────────────────────────────────────────────────────────────┘
```

## 3. Capture Client Specification

### 3.1 Camera acquisition
- `navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" },
  width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 } } })`.
- Prefer `ImageCapture.takePhoto()` when the browser exposes photo-mode settings (higher
  resolution, less inter-frame processing); fall back to grabbing a frame from the video
  track to a canvas at native video resolution otherwise.
- Do not assume torch, focus lock, RAW capture, or exposure control exists: each is used
  opportunistically behind capability probes (`ImageCapture.getPhotoCapabilities()`),
  and absence must never fail the flow.
- Framing overlay: translucent guide rectangle sized for forearm fill target (forearm should
  occupy 60–90% of frame height); not enforced client-side, only coached.

### 3.2 Burst capture
- Capture N = 3–5 stills with spacing ≥ 300 ms, showing live capture progress.
- All frames of a burst are uploaded, not just one: Agent 2 ranks them, and cross-frame
  agreement can later strengthen evidence. The client never performs best-frame selection —
  that decision belongs to Agent 2.

### 3.3 Pre-checks (client, advisory only)
Per frame, compute on downscaled grayscale (≤ 480 px long side, for speed):
- `blur_score`: variance of Laplacian approximation (Sobel-based estimate acceptable).
- `exposure_norm`: mean luminance / 255 clipped to [0,1].
- `motion_flag`: inter-frame luminance-histogram distance exceeding threshold while
  `blur_score` low (suggests panning).
Frames failing pre-checks are still uploadable but tagged in the manifest
(`prechecks_passed: false`) so the user can retake immediately without burning a server
run. Server verdicts remain authoritative.

### 3.4 Manifest and checksums
For each frame, the client records:

```json
{
  "frame_ref": "b3",
  "captured_at": "2026-12-24T10:31:07.412Z",
  "sha256": "<hex>",
  "width": 3024, "height": 4032,
  "source": "image_capture | canvas_grab",
  "torch_on": false,
  "orientation_lock": "portrait",
  "prechecks": { "blur": 0.41, "exposure": 0.62, "motion_flag": false },
  "device_class": "ios-safari-16",
  "settings_reported": { "iso": null, "exposure_time": null, "focus_mode": "continuous" }
}
```

`settings_reported` is best-effort: browser APIs rarely expose ISO/exposure; null values are
expected and must survive the pipeline unchanged (no fabricated defaults).

### 3.5 Upload protocol
- Single multipart request when total burst ≤ 25 MB; chunked/resumable upload path
  (server-issued session upload tokens, `PATCH`-style continuation) for larger payloads or
  flaky networks.
- Retries: exponential backoff (0.5 s, 1 s, 2 s), max 3 per frame; checksum verified
  server-side against manifest; mismatch returns per-frame `E_CHECKSUM_MISMATCH` and the
  client re-uploads only that frame.
- Never upload without an active consented session; session expiry mid-upload aborts
  cleanly with a re-consent prompt.

## 4. Ingestion Service Specification (server)

1. **Validate**: content-type sniff (magic bytes, not client-declared MIME), per-frame size
   ≤ 12 MB, decoded dimensions within [640×480, 8192×8192], decode succeeds. Reject
   polyglot/decompression-bomb inputs (ratio of decoded pixels to compressed size bounded).
2. **Sanitize**: strip EXIF (especially GPS), preserve nothing user-identifying in metadata;
   keep an orientation-normalized stored copy so downstream agents need not re-apply EXIF
   rotation.
3. **Verify checksums**: recompute SHA-256 post-decode on stored bytes; record both client
   and server values.
4. **Persist**: object-storage write (key = `captures/{run_id}/{frame_id}.{ext}`), then
   DB insert (captures table, doc 05) — storage-first, DB second, with orphan-sweep job for
   storage keys lacking rows.
5. **Register**: emit `CaptureRecord`s into `RunState.captures` (doc 04 schema) and finish
   the LangGraph node `ingest_captures` with progress event.

Failure semantics: per-frame errors are isolated — one bad frame never fails a whole burst.
If zero frames survive validation, the node errors with `E_UPLOAD_VALIDATION` and the
Orchestrator routes to guidance (retake path) within the recapture-attempt budget.

## 5. Contracts

**Inputs**
- Client: consented session id; camera permission; burst size preference.
- Server: multipart body (frames + manifest) with session bearer token.

**Outputs**
- `captures: list[CaptureRecord]` per doc 04 (frame_id, storage_key, checksum_sha256,
  dimensions, captured_at, device_class, prechecks, metadata).
- HTTP responses per doc 06 (`POST /sessions/{session_id}/captures`) with codes
  `E_FRAME_TOO_LARGE`, `E_UNSUPPORTED_MEDIA`, `E_CHECKSUM_MISMATCH`, `E_RATE_LIMITED`,
  `E_CONSENT_EXPIRED`.

**Metrics**
- `acq_upload_success_rate`, `acq_retry_count`, `acq_precheck_reject_rate`,
  `acq_ingest_duration_ms` (validate+sanitize+persist).

## 6. Design Constraints Honored

- RGB smartphone camera only: no assumption of torch, RAW, NIR, or exposure control;
  capability probing gates all optional features.
- Metadata honesty: unset capture settings are recorded as null, never defaulted.
- Consent-before-capture: camera stream is not started until session consent is recorded.
- Faint-vein support: burst capture plus lossless-preferred encoding
  (`takePhoto` at highest available quality, PNG when canvas-grabbed) minimizes compression
  damage to the faint contrast that later agents depend on; aggressive client-side
  recompression is forbidden.
- Fairness: capture UX is identical across skin tones; no tone-dependent client behavior.

## 7. Acceptance Criteria (M1 gate)

1. Burst of 5 frames uploaded over a throttled "3G" profile completes with ≤ 1 retry;
   interrupted-transfer harness resumes without duplicate frames server-side.
2. Corrupted, oversized, wrong-type, and checksum-mismatched frames are rejected with the
  correct per-frame error code while remaining burst frames succeed.
3. Stored images contain no EXIF/GPS metadata (verified by tooling), and are
   orientation-normalized.
4. Every successful frame yields exactly one `captures` row whose manifest-derived fields
   round-trip equal to the client manifest (unit-tested field by field).
5. Capture cannot start without consent; revocation mid-session halts uploads within one
   request.
6. Capture flow verified on iOS Safari ≥ 15 and Android Chrome ≥ 12 real devices, including
   the canvas-grab fallback path where `ImageCapture` is unavailable.
