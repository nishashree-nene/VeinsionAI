# 07 — Development Milestones

Phases are strictly gated: each milestone ends with the listed acceptance criteria met and
demonstrated; later phases do not start before the gate review.

## M0 — Foundations (week 1–2)
Repo, CI, docker-compose (FastAPI + PostgreSQL + object-storage volume), Alembic baseline,
OpenAPI skeleton, frontend static shell with consent + camera permission flow.
**Accept:** `POST /sessions` persists a consented session; `getUserMedia` rear camera works
on Android Chrome and iOS Safari test devices; CI runs lint + unit tests.

## M1 — Acquisition (Agent 1 complete) (week 3–4)
Full capture UX: burst capture, pre-checks, upload with checksums/retry/resume; ingestion
validation and capture persistence.
**Accept:** burst of 5 frames uploaded over throttled 3G-profile network completes with ≤ 1
client retry; corrupted/oversized/unsupported uploads rejected with correct codes;
`captures` rows match object-storage inventory exactly (reconciliation job green).

## M2 — Quality Gate (Agent 2) (week 5–6)
Quality metrics, verdicts, burst ranking, ROI/forearm detection, skin-tone cluster estimate.
**Accept:** on the labeled quality corpus (doc 08), verdict accuracy ≥ 90% vs human labels;
zero frames with verdict `reject` reaching downstream nodes (asserted by agent_step_logs);
guidance strings surface for each reason code.

## M3 — Enhancement & Classical Detection (Agents 3–4, classical path) (week 7–9)
Enhancement chain with provenance; Frangi/Sato ridge detection, morphology, topology.
**Accept:** on the visible-vein corpus, classical-path F1 ≥ 0.55 (observed-tier precision
≥ 0.75); enhanced artifacts reproducible bit-exactly given same input + recorded provenance.

## M4 — ML Detection & Classification (Agents 4–5, learned path) (week 10–13)
U-Net segmentation trained/fine-tuned on domain-adapted corpora; mimic classifier;
dual-path fusion with evidence tiers; depth ordinal predictor.
**Accept:** held-out RGB test set: fused-path recall ≥ classical-only recall with precision
not worse than classical at matched threshold; calibration error (ECE) ≤ 0.10; every
`observed` segment traceable to both evidence sources.

## M5 — Robustness & Orchestration (Agents 6, 8) (week 14–15)
Perturbation stability, confidence caps, budgets/fallbacks, SSE progress, merged result.
**Accept:** injected model-outage test yields honest degraded result (fallback flags
recorded, tiers capped); run p95 ≤ 4 s server-side on reference node; stability caps
monotonically reduce displayed confidence under induced instability.

## M6 — Guidance & UX polish (Agent 7 complete) (week 16)
Pre/post guidance catalog, overlay rendering with tier-distinct styles, segment table,
history and deletion flows.
**Accept:** user study task "capture until an assessable map" completes in ≤ 2 attempts for
≥ 80% of participants across tone/hair groups; deletion endpoint leaves zero orphan
objects within 24 h.

## M7 — Fairness & release hardening (week 17–18)
Full fairness benchmark, load tests, security review, retention sweeps.
**Accept:** NFR-8 fairness gate passes (per-group relative degradation ≤ 15%); 20 concurrent
runs sustained with p95 within budget; pen-test findings triaged.

## Cross-cutting tracks (continuous)
- Data: corpus growth, labeling QA, NIR→RGB domain-adaptation experiments.
- Observability: per-agent dashboards (latency, rejection, fallback rates).
- Docs: agent specs kept in lockstep with implementation (each agent has a spec doc like
  Agent 1's before its milestone begins).
