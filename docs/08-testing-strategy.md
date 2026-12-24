# 08 — Testing Strategy

## 1. Layers

| Layer | Scope | Tooling | Runs |
|-------|-------|---------|------|
| Unit | CV ops, provenance serialization, caps/threshold logic, reason-code mapping | pytest, hypothesis | every commit |
| Contract | Each agent's input/output Pydantic models; SSE event schema | pytest + OpenAPI schema diff | every commit |
| Integration | LangGraph end-to-end on synthetic frames; DB round-trips; SSE ordering | pytest + docker-compose | every commit |
| Golden-image regression | Fixed corpus; pixel/metric tolerances on enhancement + detection outputs | OpenCV SSIM/PSNR + custom metrics | nightly |
| ML evaluation | Held-out RGB test sets; calibration; ablations | PyTorch eval harness | per model training |
| Fairness benchmark | Per tone/hair/thickness group quality | dedicated harness | release gate |
| E2E browser | Capture flow on device farm (iOS Safari, Android Chrome) | Playwright + real devices | nightly |
| Load/soak | 20 concurrent runs; SSE fan-out; retention sweeps | k6 | weekly |

## 2. Test Corpora

- **C1 Visible-vein corpus:** RGB forearm stills with clearly visible surface veins;
  centerline annotations by 2+ labelers, disagreement adjudicated. Ground truth for
  `observed`-tier precision/recall.
- **C2 Faint-vein corpus:** low-contrast cases; labels marked `uncertain_gold` — evaluation
  uses tolerance-aware scoring (a detection within r px of an uncertain label counts at
  reduced credit) so the metric does not reward hallucination.
- **C3 Mimic corpus:** hairy forearms, creases, tattoos, wristbands, shadows — labeled as
  the classification classes of Agent 5.
- **C4 Quality corpus:** deliberately blurred / over/under-exposed / low-res / cropped
  / non-forearm images with human verdict labels.
- **C5 Perturbation bank:** deterministic transforms (brightness/contrast/blur/noise/shifts)
  generated programmatically from C1–C3 seeds for robustness testing.
- **C6 Tone/hair/thickness matrix:** stratified subsets of C1–C3 tagged with Fitzpatrick
  group (I–II, III–IV, V–VI), hair density (low/medium/high), forearm class
  (slender/average/thick). Minimum cell size: 40 images; block release if a cell is short.

Corpus governance: no identifiable faces in frame; forearms only; consent on file per image;
exclusion process for images withdrawn by contributors.

## 3. Agent-Level Test Rules

Every agent ships with tests that pin its declared contract:

- **Agent 1:** pre-check heuristics validated against C4 blur/exposure labels; upload
  retry/resume simulated with interrupted-transfer harness; checksum mismatch injection;
  metadata round-trip (client manifest → DB row equality).
- **Agent 2:** verdict accuracy ≥ 90% on C4; burst ranking sanity (sharpest
  non-blurred frame wins); reason-code completeness (every rejection carries ≥ 1 code).
- **Agent 3:** bit-exact reproducibility from provenance replay; hair-mask recall on C3
  hairy subset; caveat emission whenever inpainting exceeds area threshold.
- **Agent 4:** classical/learned path F1 on C1; fusion never labels single-source segments
  `observed` (asserted by invariant test across full corpora).
- **Agent 5:** mimic classification macro-F1 on C3; depth-ordinal `unknown` rate rises on
  C2 as expected (monotonicity test).
- **Agent 6:** stability scores decrease monotonically as injected perturbation severity
  rises; caps bind displayed confidence (integration assert).
- **Agent 7:** catalog completeness (every code emitted by Agents 2–6 has a message);
  message readability checklist (no jargon tokens) reviewed per release.
- **Agent 8:** graph routing table from doc 04 exercised as parametrized tests; fallback
  flags present in result whenever a fallback fires; budget breach yields graceful terminal
  state, never a hang.

## 4. Honesty Invariants (system-level tests)

1. No `observed` segment without dual-source agreement record.
2. Displayed confidence = min of source, stability cap, group cap — recomputed and asserted
  from the persisted result row.
3. Every rendered map contains tier legend data; the overlay descriptor distinguishes tier
  styles (client renders both; a test parses rendered DOM for legend presence).
4. Runs ending `inconclusive`/`failed` always include machine-readable reasons.
5. Post-deletion, no storage keys resolvable for the deleted run (reconciliation query).

## 5. Fairness Gate (release-blocking)

Metrics per group g in C6 cells: detection F1, `observed`-tier precision, mean confidence,
`not_assessable` area share. Gate: for each metric m and group g,
`rel_degradation(g, best_group) ≤ 0.15` on detection F1 and precision. Failures block
release and open a fairness incident with required mitigation (enhancement parameter
retuning per tone cluster, targeted data collection, threshold recalibration) before
re-gating.

## 6. Calibration and Uncertainty Tests

- Reliability diagrams + ECE per tone cluster on held-out runs; ECE ≤ 0.10 required for
  `inferred`-tier confidence to be displayed numerically.
- Robustness report-vs-outcome tracking: segments flagged unstable must show empirically
  higher disappearance rates in repeat-capture studies; drift alarms if not.

## 7. Non-Functional Tests

- Performance: scripted single-frame runs against a reference node; p95 assertions per
  milestone budgets (doc 07).
- Soak: 8-hour run at 50% load; no SSE connection leaks; memory flat ±10%.
- Security: upload fuzzing (polyglot images, decompression bombs rejected), authz checks
  (cross-user run access 403s), rate-limit verification.
- Privacy drill: execute user deletion on synthetic account; verify DB cascade + object
  purge + presigned URL invalidation.
