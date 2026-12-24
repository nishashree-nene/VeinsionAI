# 04 — Agent Communication Workflow

## 1. Communication Model

Agents do **not** message each other directly. All communication flows through the shared,
checkpointable LangGraph state (`RunState`). Each agent node:

1. Reads only its declared input fields.
2. Writes only its declared output fields (plus `errors`/`budget` bookkeeping).
3. Is idempotent per run where feasible (state checkpoints enable retry).

This keeps the graph auditable: the terminal state *is* the run record.

## 2. Graph Topology

```
                     ┌────────────────┐
                     │  START         │
            └───────► ingest_captures │  (Agent 1 server-side registration)
                     └───────┬────────┘
                             │ captures
                     ┌───────▼────────┐   reject    ┌──────────────────┐
                     │ assess_quality │─────────────►│ request_recapture │ (Agent 7 pre-capture)
                     │   (Agent 2)    │              └───────┬──────────┘
                     └───────┬────────┘                      │ new captures
                             │ acceptable                  └──────────► ingest_captures
                     ┌───────▼────────┐
                     │ enhance        │ (Agent 3)
                     └───────┬────────┘
                     ┌───────▼────────┐
                     │ detect_veins   │ (Agent 4)
                     └───────┬────────┘
                     ┌───────▼────────┐
                     │ classify       │ (Agent 5)
                     └───────┬────────┘
                     ┌───────▼────────┐
                     │ assess_robust   │ (Agent 6)
                     └───────┬────────┘
                     ┌───────▼────────┐
                     │ build_result    │ (Agent 8 merge)
                     └───────┬────────┘
                     ┌───────▼────────┐
                     │ guide_user      │ (Agent 7 post-analysis)
                     └───────┬────────┘
                             ▼ END (terminal event, result persisted)
```

Conditional edges:

| From | Condition | To |
|------|-----------|-----|
| assess_quality | verdict = `reject` AND recapture_attempts < 2 | request_recapture |
| assess_quality | verdict = `reject` AND attempts exhausted | END (`inconclusive`) |
| assess_quality | verdict = `acceptable(_with_warnings)` | enhance |
| enhance | `contrast_sufficiency = insufficient` | guide_user → END (`inconclusive`) |
| detect_veins | `detectability_score < floor` | build_result (with empty map + caveats) |
| classify | classifier unavailable | assess_robust (flag) |
| assess_robust | systemic instability | build_result (with caps + `not_assessable` zones) |

## 3. Shared State Schema (authoritative)

```python
class CaptureRecord(TypedDict):
    frame_id: str            # uuid
    storage_key: str          # object storage key
    checksum_sha256: str
    width: int; height: int
    captured_at: str          # ISO-8601 UTC
    device_class: str         # e.g. "ios-safari", "android-chrome"
    prechecks: dict            # {"blur": float, "exposure": float, "motion_flag": bool}
    metadata: dict             # capture settings as reported by client (best-effort)

class QualityReport(TypedDict):
    frame_id: str
    verdict: Literal["acceptable", "acceptable_with_warnings", "reject"]
    metrics: dict              # sharpness, exposure, contrast, hair_density, artifact_score
    reason_codes: list[str]    # E_*/W_* codes
    skin_tone_cluster: int | None   # 0..5 mapping to Fitzpatrick groups (fairness gating only)
    rank_in_burst: int

class EnhancementArtifact(TypedDict):
    frame_id: str
    enhanced_key: str; contrast_channel_key: str
    hair_mask_key: str | None; roi_mask_key: str
    provenance: list[dict]     # ordered [{op, params, lib_version}]
    contrast_sufficiency: Literal["sufficient", "marginal", "insufficient"]
    caveats: list[str]         # e.g. "inpainting applied: 4.2% of ROI pixels"

class DetectionSet(TypedDict):
    frame_id: str
    segments: list[Segment]
    topology_edges: list[tuple[str, str]]
    detectability_score: float
    fallback_used: bool

class Segment(TypedDict):
    segment_id: str
    polyline_px: list[tuple[float, float]]
    width_px: float            # mean caliber
    confidence: float           # 0..1 pre-cap
    evidence_tier: Literal["observed", "inferred", "not_assessable"]

class SegmentClass(TypedDict):
    segment_id: str
    label: Literal["vein","hair","crease","shadow_edge","pigmentation_boundary","tendon_edge","artifact"]
    probability: float
    depth_ordinal: Literal["surface_apparent","subsurface_apparent","unknown"]
    explanation_codes: list[str]
    final_tier: Literal["observed","inferred","not_assessable"]

class RobustnessReport(TypedDict):
    per_segment_stability: dict[str, float]
    confidence_caps: dict[str, float]     # segment_id -> cap
    run_flags: list[str]                  # e.g. "robustness_partial"
    group_calibration_flags: list[str]

class GuidanceItem(TypedDict):
    severity: Literal["info","warning","action_required"]
    reason_code: str
    message: str
    catalog_version: str

class GuidanceBundle(TypedDict):
    pre_capture: list[GuidanceItem]
    post_analysis: list[GuidanceItem]

class AnalysisResult(TypedDict):
    run_id: str
    outcome: Literal["completed","completed_with_caveats","inconclusive","failed"]
    reasons: list[str]
    segments_final: list[dict]   # geometry + tier + capped confidence + label + depth
    overlay_descriptor: dict     # vector segments + zone polygons + style tokens
    summary_stats: dict           # counts per tier, mean confidence, assessable area %
```

## 4. Progress Events (SSE)

Emitted by Orchestrator at node boundaries on `GET /analyses/{run_id}/events`:

```json
{"event": "node_complete", "data": {"run_id": "...", "node": "assess_quality", "at": "...", "duration_ms": 312}}
{"event": "guidance", "data": {"bundle": { ... pre/post items ... }}}
{"event": "run_complete", "data": {"outcome": "completed_with_caveats", "result_ref": "/api/v1/analyses/{run_id}"}}
{"event": "run_failed", "data": {"outcome": "failed", "reasons": ["E_MODEL_UNAVAILABLE"]}}
```

## 5. Retry, Timeout and Fallback Rules

| Node | Timeout | Retries | Fallback |
|------|---------|---------|----------|
| ingest_captures | 30 s | upload retries client-side (3) | run fails fast with `E_UPLOAD` |
| assess_quality | 5 s | 1 | pure-metric verdicts |
| enhance | 8 s | 1 | minimal chain (CLAHE only), caveats logged |
| detect_veins | 10 s | 1 | classical-only path, tiers capped to `inferred` |
| classify | 8 s | 1 | skip, flag `classification_skipped` |
| assess_robust | 10 s | 0 | reduced perturbation set, flag partial |
| build_result / guide_user | 5 s | 1 | generic guidance catalog messages |

Budget enforcement is centralized in the Orchestrator; any node exceeding its budget is
aborted and routed through its fallback path. All fallbacks must degrade honestly: the result
records exactly which fallbacks fired.

## 6. Versioning and Compatibility

- Every payload carries `schema_version`. The Orchestrator rejects mismatched versions at
  run start rather than mid-graph.
- The guidance message catalog is versioned; stored runs record the catalog version so old
  results can be re-explained faithfully.
