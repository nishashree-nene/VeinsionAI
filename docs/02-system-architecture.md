# 02 — System Architecture

## 1. High-Level Topology

```
┌────────────────────────────── Client (mobile browser) ───────────────────────────────┐
│  HTML/CSS/JS SPA                                                                    │
│  ├── Capture UI: getUserMedia / WebRTC rear camera, torch control, framing overlay   │
│  ├── Live pre-checks: motion blur & exposure heuristics (JS, on-device)              │
│  ├── Result viewer: vein map canvas overlay, evidence-tier legend, guidance panel    │
│  └── SSE client for run progress events                                              │
└───────────────┬──────────────────────────────────────────────────────────────────────┘
                │ HTTPS (REST + SSE)
┌───────────────▼──────────────────────────── Server ───────────────────────────────────┐
│  FastAPI app                                                                          │
│  ├── API layer: sessions, captures, analyses, guidance, deletion (async)              │
│  ├── Object storage adapter (images stored outside DB; Postgres keeps metadata+hash)  │
│  ├── Agent runtime: LangGraph application graph (Agents 2–8 server-side)              │
│  │     ├── cv pipeline workers: OpenCV enhancement, Frangi/Sato ridge filters        │
│  │     ├── PyTorch inference service: segmentation U-Net, mimic classifier           │
│  │     └── Event bus → SSE publisher (run progress)                                  │
│  └── Persistence layer: SQLAlchemy async → PostgreSQL                                │
└───────────────────────────────────────────────────────────────────────────────────────┘
```

Notes:
- Agent 1 spans client and server: the *capture experience* lives in the browser; the server
  exposes the ingestion endpoint that formalizes a frame into a `capture` record.
- Agents 2–6 are server-side compute nodes in the LangGraph graph. Agent 7 (Guidance) and
  Agent 8 (Orchestrator) are also server-side; Agent 7 additionally feeds strings consumed
  by the capture UI between frames.
- The PyTorch inference service is separable (own process/容器) so the FastAPI node stays
  CPU-light when GPUs are attached.

## 2. Technology Decisions and Rationale

| Layer | Choice | Rationale / caveats |
|-------|--------|--------------------|
| Capture | `getUserMedia` with `facingMode: environment`, image capture via `ImageCapture` API or canvas grab | Universally available on target mobile browsers; no native app needed |
| Frontend | Vanilla HTML/CSS/JS (module-based) | Keeps the capture critical path small; no framework lock-in |
| Backend | FastAPI (async) | Native async I/O, SSE/WebSocket support, Pydantic contracts shared with agents |
| CV | OpenCV (Python) | Mature, fast classical vein-contrast ops (CLAHE, Frangi, morphology) |
| ML | PyTorch | U-Net-family segmentation, mimic classifier; ONNX export for CPU serving |
| Orchestration | LangGraph | Explicit state graph with conditional edges fits the gate-heavy pipeline; state is checkpointable |
| DB | PostgreSQL (+ optional pgvector later for embedding search over labeled frames) | Transactional run history, JSONB for per-agent payloads |

## 3. LangGraph State Shape (summary; full contract in doc 04)

The single shared state passed along the graph:

```python
class RunState(TypedDict, total=False):
    run_id: str
    session_id: str
    captures: list[CaptureRecord]        # frames + metadata from Agent 1
    quality_reports: list[QualityReport] # Agent 2 output, one per frame
    selected_frame_id: str | None        # frame chosen for analysis
    enhancement: EnhancementArtifact | None   # Agent 3 output + provenance chain
    detections: DetectionSet | None      # Agent 4 output (segments + topology)
    classifications: list[SegmentClass]  # Agent 5 output
    robustness: RobustnessReport | None  # Agent 6 output
    guidance: GuidanceBundle              # Agent 7 output (pre + post)
    result: AnalysisResult | None         # Agent 8 merged output
    errors: list[AgentError]
    budget: RunBudget                     # deadline, retry counters
```

Graph edges are conditional: quality verdicts route frames to enhancement or to
guidance-driven recapture; robustness scores route to result assembly or to confidence
capping.

## 4. Uncertainty and Evidence Policy (system-wide)

1. **Evidence tiers.** `observed`, `inferred`, `not_assessable` as defined in the README.
   Tier assignment rules:
   - `observed`: ridge-filter response AND model segmentation agree above threshold AND the
     segment survives Agent 6 perturbations.
   - `inferred`: single-source evidence (model-only or filter-only) with calibrated
     probability ≥ tier threshold; rendered with a distinct visual style (dashed/halo) and
     labeled in the segment table.
   - `not_assessable`: region masks where confidence is low or occlusion is high; rendered
     as translucent gray zones, never as veins.
2. **Confidence capping.** Final displayed confidence =
   `min(segment_confidence, robustness_stability_cap, group_calibration_cap)`.
3. **No silent upgrades.** Enhancement or ML may only add `inferred` evidence; only
   cross-method agreement upgrades to `observed`.

## 5. Data Flow (single analysis run)

1. Client creates session (consent recorded) → `POST /sessions`.
2. Client captures burst (3–5 frames), runs local pre-checks, uploads via
   `POST /captures` (multipart or chunked).
3. Client opens `GET /analyses/{run_id}/events` (SSE) after `POST /analyses`.
4. Orchestrator (Agent 8) drives the graph: quality → select best frame → enhance → detect
   → classify → robustness → merge; each node completion emits a progress event.
5. Client renders overlay from `GET /analyses/{run_id}`: PNG overlay (alpha-composited
   client-side), segment table with tiers/confidences, guidance bundle.
6. Records persist; retention job purges images after N days; deletion endpoint available.

## 6. Deployment View

- **Base tier:** single FastAPI node + PostgreSQL + local object storage dir; PyTorch CPU
  inference in-process; enough for 20 concurrent runs with modest models.
- **Scale tier:** FastAPI replicas behind LB; inference as separate GPU/CPU pool; Redis or
  Postgres LISTEN/NOTIFY for SSE fan-out; object storage S3-compatible.
- **Observability:** structured logs per agent step (`run_id`, `agent`, `duration_ms`,
  `decision`), Prometheus metrics per agent (latency, rejection rate, fallback rate).

## 7. Security Architecture

- TLS everywhere; images never leave the trust boundary except to storage backend.
- Consent token bound to session; ingestion rejects frames lacking a valid session/consent.
- Upload validation: MIME sniffing, size caps (≤ 12 MB/frame), dimension sanity check,
  per-user rate limits.
- Deletion path purges object storage and DB rows in one transactional sweep, verified by a
  background reconciliation job.
