# 03 — Agent Responsibilities

All agents operate on the shared `RunState` (doc 04) and write typed payloads that map to
database tables (doc 05). Agents must be individually testable: each accepts its declared
input contract and returns its declared output contract without reaching into other agents'
internals.

---

## Agent 1 — Image Acquisition Agent

**Role.** Own everything between "user points camera at forearm" and "server has validated,
metadata-rich frame records".

**Responsibilities.**
- Configure and control the browser camera (rear camera, resolution/torch preferences,
  framing overlay, focus guidance).
- Capture a burst of frames (3–5) rather than a single frame, to allow best-frame selection
  and cross-frame stability hints.
- Record per-frame capture metadata: timestamp, capture settings readable from the track,
  client device class, orientation, local pre-check scores.
- Run client-side pre-checks (blur/exposure heuristics) and tag frames accordingly.
- Package and upload frames with checksums; retry/resume on failure.
- Server side: validate uploads (MIME, size, EXIF strip of GPS, dimension sanity), persist
  frame + metadata, register the capture records into `RunState`.

**Outputs.** `captures: list[CaptureRecord]` (frame id, storage key, checksum, metadata,
pre-check scores).

**Full specification:** [agents/01-image-acquisition-agent.md](agents/01-image-acquisition-agent.md).

---

## Agent 2 — Image Quality Assessment Agent

**Responsibilities.**
- Compute per-frame quality metrics: sharpness (variance of Laplacian + learned estimator),
  exposure histogram stats, color cast estimate, local contrast in forearm ROI, JPEG/HEIC
  artifact score, hair density estimate.
- Detect forearm presence and rough framing (segmentation/heuristic); distinguish forearm
  from background clutter.
- Estimate skin tone cluster (for later fairness gating; stored, not used to alter
  thresholds per-user beyond documented calibration groups).
- Produce verdict: `acceptable | acceptable_with_warnings | reject` with reason codes
  (`E_BLUR`, `E_EXPOSURE_LOW/HIGH`, `E_NO_FOREARM`, `E_LOW_RESOLUTION`, `E_COMPRESSION`,
  `E_HAIR_DENSITY_EXTREME`).
- Rank frames within a burst; nominate the best frame for analysis.

**Outputs.** `quality_reports: list[QualityReport]`, `selected_frame_id`.

**Failure modes.** Model unavailable → fall back to pure-metric verdicts; ambiguous
forearm ROI → verdict `acceptable_with_warnings` with warning code `W_ROI_UNCERTAIN`.

---

## Agent 3 — Image Enhancement Agent

**Responsibilities.**
- Build an enhancement chain on the selected frame: ROI crop, illumination normalization,
  color-space decomposition (green channel, Lab `a*`), CLAHE with per-tone-cluster
  parameters, hair suppression (oriented Gabor masking + inpainting, logged), optional
  denoise tuned to compression artifacts.
- Emit derived artifacts: enhanced grayscale map, vein-contrast channel, hair mask, ROI mask.
- Record exact provenance (function name, parameters, library versions) for reproducibility.

**Outputs.** `enhancement: EnhancementArtifact` (artifact references + provenance chain +
caveats such as inpainted regions).

**Failure modes.** Degenerate input (nearly uniform frame) → return artifact with
`contrast_sufficiency: insufficient`; Orchestrator routes to guidance instead of detection.

---

## Agent 4 — Vein Detection Agent

**Responsibilities.**
- Run the dual detection path on the enhanced channels:
  - Classical: multi-scale ridge/line filters (Frangi/Sato), morphological linking,
    topology graph construction.
  - Learned: U-Net-family segmentation (PyTorch/ONNX) producing probability map.
- Fuse paths: agreement zones form `observed` candidates; single-path segments form
  `inferred` candidates.
- Estimate segment caliber (px), orientation, centerline polyline, branch connectivity.
- Reject maps outright when preconditions fail (e.g., contrast_sufficiency insufficient).

**Outputs.** `detections: DetectionSet` (segments with geometry, confidence, evidence tier,
caliber, topology edges; plus overall `detectability_score`).

**Failure modes.** Inference service down → classical-only path, all segments capped at
`inferred`, `fallback_used: true` recorded.

---

## Agent 5 — Classification Agent

**Responsibilities.**
- For each segment, classify: `vein | hair | crease | shadow_edge | pigmentation_boundary |
  tendon_edge | artifact` with calibrated probabilities.
- Estimate coarse depth ordinal (`surface_apparent | subsurface_apparent | unknown`) with
  uncertainty; explicitly mark `unknown` when evidence is weak.
- Apply mimic-removal: downgrade or drop segments classified as non-vein above threshold.
- Produce user-facing segment labels and short explanation codes (e.g., "parallel to hair
  grain", "abruptly ends at shadow boundary").

**Outputs.** `classifications: list[SegmentClass]` (segment id, label, probability,
depth ordinal, explanation codes, final tier after downgrade).

**Failure modes.** Classifier unavailable → segments keep Agent 4 tiers but run is flagged
`classification_skipped`; robustness agent must then cap confidences.

---

## Agent 6 — Robustness Assessment Agent

**Responsibilities.**
- Apply deterministic perturbation sets (brightness ±k, contrast ±k, mild blur, noise,
  small crop shifts/rotations) around the enhanced ROI and rerun lightweight detection
  consistency (not full re-inference for every perturbation; sampled subset).
- Compute per-segment stability (IoU/endpoint drift across perturbations).
- Compute run-level calibration sanity: compare per-tone-group and per-hair-group
  confidence vs empirical hit-rate proxies from historical labeled data; flag drift.
- Issue confidence caps and, when instability is systemic, force `not_assessable` zones.

**Outputs.** `robustness: RobustnessReport` (per-segment stability scores, caps, flags).

**Failure modes.** Perturbation loop exceeds budget → reduced perturbation set; report
`robustness_partial: true` and widen confidence intervals.

---

## Agent 7 — User Guidance Agent

**Responsibilities.**
- Pre-capture guidance rules (quality-agent verdict → plain-language instruction), e.g.
  rejection `E_BLUR` → "Hold the phone steady, brace your elbow, then retake".
- Post-analysis explanation of results: map legend semantics, uncertainty meaning, list of
  corrective actions if the run was weak.
- Tone/hair/thickness-aware advice: rotate forearm for hairy skin (grain vs vein direction),
  indirect lighting for glossy skin, slightly closer distance for thick forearms.
- Localize reason codes; maintain the reason-code → message catalog as versioned data.

**Outputs.** `guidance: GuidanceBundle` (pre_capture list, post_analysis list, severity per
item, catalog version).

**Failure modes.** Unknown reason code → generic safe message logged for catalog update.

---

## Agent 8 — Master Orchestrator Agent

**Responsibilities.**
- Compile and execute the LangGraph graph; own `run_id` lifecycle and budgets (wall clock,
  retries, model invocations).
- Enforce gates: rejected frames → guidance loop (bounded recapture attempts); insufficient
  contrast → guidance; model fallbacks → cap confidences.
- Merge Agent 4/5/6 outputs into the final result: overlay descriptor (vector segments with
  tier-styled strokes, not just a raster), segment table, run summary.
- Emit progress events per node completion and terminal event with result pointer.
- Decide run outcomes: `completed | completed_with_caveats | inconclusive | failed` with
  machine-readable reason list.

**Outputs.** `result: AnalysisResult` (+ persisted row, event stream terminal message).

**Failure modes.** Agent exception → bounded retry with backoff, then graceful degradation
(path that yields the least-committal honest result, or `failed` with reason); never
fabricate success.
