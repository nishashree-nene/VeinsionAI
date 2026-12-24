# 01 — System Requirements

## 1. Product Goal

Let a user capture one or more forearm images with a standard smartphone camera and receive,
within seconds, an interactive vein visualization map showing:

- Vein-like structures that are directly visible in the RGB image (`observed` evidence).
- Candidate vein segments predicted by ML models with quantified uncertainty (`inferred`).
- Regions where no conclusion can be drawn (`not_assessable`), with reasons (hair occlusion,
  poor contrast, motion blur, lighting).
- Live coaching to improve capture conditions before and during capture.

## 2. Scope

### In scope
- Forearm (dorsal and ventral), adult subjects, smartphone rear camera, ambient or screen
  lighting only.
- Static stills and short frame bursts (not video-rate tracking).
- Per-segment confidence, evidence tier, and a whole-image assessability verdict.
- Support for: diverse skin tones (Fitzpatrick I–VI), hairy forearms, thick/muscular
  forearms, faint low-contrast veins, indoor/outdoor ambient light.

### Out of scope (explicit non-goals)
- NIR/thermal/hyperspectral hardware, clip-on lenses, or hardware filters.
- Detection of deep veins, arterial structures, or vascular abnormalities.
- Depth measurement of veins beyond a coarse ordinal estimate (near-surface / mid / unknown),
  and even that only as an `inferred` claim with wide uncertainty.
- Pediatric use, clinical decision support, venipuncture guidance.
- Video streams, real-time AR overlay at camera frame rate.

## 3. Functional Requirements

### FR-1 Capture (Agent 1 — Image Acquisition)
- FR-1.1 Acquire still images/bursts via `getUserMedia` with preferred constraints
  (rear camera, ≥1920×1080, fixed focus where supported).
- FR-1.2 Capture device posture metadata per frame: timestamp, exposure where readable,
  orientation, torch state, approximated camera distance guidance state.
- FR-1.3 Perform client-side pre-checks (motion blur, severe under/over-exposure) before
  submitting frames, to avoid wasting server quota.
- FR-1.4 Upload frames with content checksums; support retry and resume for flaky networks.
- FR-1.5 Obtain explicit consent per capture session; capture nothing without it.

### FR-2 Quality (Agent 2 — Image Quality Assessment)
- FR-2.1 Score each frame on: sharpness (variance-of-Laplacian / learned estimator),
  exposure, color balance, veining contrast potential, hair-occlusion density, compression
  artifacts, forearm presence and rough framing.
- FR-2.2 Emit a machine-readable quality report and one verdict:
  `acceptable`, `acceptable_with_warnings`, `reject` (with rejection reason codes).
- FR-2.3 Gate downstream processing: rejected frames never reach detection models.

### FR-3 Enhancement (Agent 3 — Image Enhancement)
- FR-3.1 Produce enhanced derivatives optimized for vein contrast, using methods such as
  CLAHE on selected channels, color-space decomposition (Lab `a*`/`b*`, green channel),
  hair suppression (Gabor/DullRazor-style inpainting), illumination normalization.
- FR-3.2 Keep provenance: every derivative records the exact operation chain and parameters,
  so results are reproducible and auditable.
- FR-3.3 Never invent structure: enhancement must be conservative; inpainting is restricted
  to hair/stroke removal and must be logged as a caveat on nearby detections.

### FR-4 Detection (Agent 4 — Vein Detection)
- FR-4.1 Segment vein-like structures with a hybrid pipeline: classical line/ridge operators
  (Frangi/Sato filters) for reproducible evidence, plus a PyTorch segmentation model
  (U-Net family) for faint structures.
- FR-4.2 Attach to every segment: confidence score, evidence tier (`observed` only when both
  classical and model evidence agree at a tunable threshold), caliber estimate in pixels,
  topology (branch connectivity graph).
- FR-4.3 Refuse to output a map when detection preconditions fail; return the reason.

### FR-5 Classification (Agent 5 — Classification)
- FR-5.1 Classify each detected segment: likely vein vs mimic classes (hair, crease, shadow
  edge, tattoo/pigmentation boundary, tendon edge, wristband/artifact).
- FR-5.2 Estimate coarse depth ordinal (surface-apparent vs subsurface-apparent) as an
  explicitly uncertain prediction.
- FR-5.3 Reclassify (downgrade) segments whose appearance is dominated by artifacts.

### FR-6 Robustness (Agent 6 — Robustness Assessment)
- FR-6.1 Run perturbation-based consistency checks: brightness/contrast shifts, mild blur,
  noise, small rotations/translations of the crop region.
- FR-6.2 Score run-level stability (agreement across perturbations), skin-tone-group and
  hair-group calibration error, and flag group-level anomalies.
- FR-6.3 Issue run-level confidence caps: unstable findings must lower their displayed
  confidence tier regardless of per-segment scores.

### FR-7 Guidance (Agent 7 — User Guidance)
- FR-7.1 Pre-capture guidance: lighting, distance, angle, background, forearm rotation.
- FR-7.2 Post-analysis guidance: explain rejection/warnings in plain language and suggest a
  concrete corrective action ("move closer", "avoid direct sunlight", "smooth hair against
  the arm or capture from a slightly rotated angle").
- FR-7.3 Localize reason codes to user-readable strings; no jargon in user-facing text.

### FR-8 Orchestration (Agent 8 — Master Orchestrator)
- FR-8.1 Execute the agent graph, enforce gates, handle retries and fallbacks (classical
  pipeline when ML models are unavailable or low-confidence).
- FR-8.2 Merge results into one analysis result: overlay map, segment table, run metadata,
  guidance bundle.
- FR-8.3 Enforce per-run budgets: max wall time, max retries, max model invocations.
- FR-8.4 Expose run progress events to the client for live status updates.

### FR-9 Persistence and Access
- FR-9.1 Persist runs, frames, quality reports, detections, classifications, robustness
  results, and guidance in PostgreSQL.
- FR-9.2 Provide retrieval of past runs by session/user with paginated listing.
- FR-9.3 Support user-initiated deletion of a run and its images (privacy right).

## 4. Non-Functional Requirements

| ID | Requirement | Target |
|----|-------------|--------|
| NFR-1 | End-to-end latency (upload → map), p95, single frame | ≤ 8 s on 4G-class network |
| NFR-2 | Server-side analysis time per frame, p95 | ≤ 4 s excluding upload |
| NFR-3 | Concurrent analysis runs per node | ≥ 20 |
| NFR-4 | Availability of analysis endpoint | 99.5% monthly |
| NFR-5 | Image retention default | 30 days, then purge (configurable, min 1 day) |
| NFR-6 | Encryption | TLS 1.2+ in transit; AES-256 at rest for object storage |
| NFR-7 | Privacy | Images are biometric-adjacent personal data: consent per session, GDPR/HIPAA-adjacent handling, deletion endpoint, no third-party sharing |
| NFR-8 | Fairness gate | Per skin-tone group detection-quality degradation ≤ 15% relative vs best group (see Testing Strategy §5) |
| NFR-9 | Explainability | Every rendered segment traceable to its evidence source and parameters |
| NFR-10 | Mobile browser support | Latest Chrome/Safari on Android 12+ and iOS 15+ |
| NFR-11 | Accessibility | Guidance text WCAG AA; overlays distinguishable without relying on color alone |
| NFR-12 | Auditability | Immutable log of every agent decision per run |

## 5. Constraints

- C-1: Smartphone RGB camera only; no external imaging hardware, no NIR assumption.
- C-2: Consumer camera pipelines apply auto white-balance, denoise, and compression that can
  destroy faint vein contrast; the system must treat RAW when available and otherwise
  mitigate JPEG/HEIC artifacts.
- C-3: RGB pixels cannot carry reliable information about deep veins; the product surface
  (UI copy, API docs, model outputs) must reflect this ceiling.
- C-4: Models must run on CPU-capable server nodes in the base deployment; GPU optional.
- C-5: Stack is fixed: HTML/CSS/JS frontend, WebRTC capture, FastAPI backend, OpenCV,
  PyTorch, LangGraph orchestration, PostgreSQL.

## 6. Assumptions

- A-1: Subjects are adults presenting a bare forearm segment.
- A-2: At least one usable frame per analysis attempt (guidance agent improves the odds).
- A-3: Labeled training data can be bootstrapped from NIR-vein public datasets
  (domain-adapted), plus clinician-supervised weak labels on RGB captures, acknowledging
  the domain gap between NIR and RGB.

## 7. Risk Register (top items)

| Risk | Impact | Mitigation |
|------|--------|------------|
| Faint veins undetectable on dark skin tones due to low RGB contrast | Missed detections, fairness failure | Enhancement tuned per tone cluster; fairness gate NFR-8; report `not_assessable` rather than forcing output |
| Hair misclassified as veins | False positives | Hair suppression stage + mimic classifier (FR-5.1) + perturbation stability (FR-6) |
| Model hallucinating vein structure on texture-less skin | False confidence | Dual-path evidence rule (FR-4.2), calibration checks, conservative thresholds |
| AWB/compression destroying faint contrast | Data loss before server | Quality gate catches it; guidance instructs fixed-ish lighting; RAW capture path when supported |
| Users over-trusting the overlay | Safety harm | Mandatory uncertainty encoding in UI; disclaimer; non-clinical positioning |
| Domain gap between NIR-trained models and RGB inference | Poor generalization | Explicit domain-adaptation plan, RGB-specific fine-tuning corpus, classical fallback path |
