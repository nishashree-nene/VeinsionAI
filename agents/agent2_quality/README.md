# Agent 2 — Image Quality Assessment

Receives a burst of forearm images from Agent 1, scores each frame across six
quality dimensions, selects the best acceptable frame, and routes to either
Agent 3 (enhancement) or Agent 7 (user guidance for recapture).

---

## Quick start

### 1. Install dependencies

```powershell
pip install -r requirements-agent2.txt
```

### 2. Start the service

```powershell
# From the VeinVision AI workspace root
python -m agents.agent2_quality.app
```

The server binds to `http://0.0.0.0:8002` by default.  
Interactive docs: `http://localhost:8002/docs`

### 3. Environment variable overrides

Every threshold is configurable without changing code.  
Prefix is `AGENT2_`, sub-configs use their own prefix.

```powershell
# Examples
$env:AGENT2_BLUR_REJECT_THRESHOLD    = "25.0"
$env:AGENT2_BLUR_WARNING_THRESHOLD   = "45.0"
$env:AGENT2_EXPOSURE_UNDEREXPOSED_MEAN_THRESHOLD = "35.0"
$env:AGENT2_HAIR_EXTREME_REJECT_THRESHOLD = "0.90"
$env:AGENT2_SERVICE_PORT = "8003"
$env:AGENT2_LOG_LEVEL    = "DEBUG"
```

You can also create a `.env` file in the workspace root:

```
AGENT2_BLUR_REJECT_THRESHOLD=25.0
AGENT2_SERVICE_PORT=8002
```

---

## API

### Health check

```
GET /health
→ 200 {"status":"ok","agent":"agent2_quality_assessment","schema_version":"1.0"}
```

### Assess a burst (multipart upload)

```
POST /quality/assess
Content-Type: multipart/form-data

Form fields:
  metadata   JSON string — AssessQualityRequest body (accepts Agent 1 CaptureRecord fields)
  frames     1–8 image files (JPEG / PNG / WebP / BMP via OpenCV; HEIC requires pillow-heif)

Validation limits:
  - Max payload per frame: 12 MB (`AGENT2_MAX_FRAME_BYTES`) → HTTP 413 `E_FRAME_TOO_LARGE`
  - Max image dimension: 8192 px (`AGENT2_MAX_DIMENSION`)
  - Exact `metadata.frame_metadata` length must match uploaded `frames` count → HTTP 422 `E_QUALITY_VALIDATION`
  - `schema_version` must match `AGENT2_SCHEMA_VERSION` (`"1.0"`) → HTTP 422 `E_SCHEMA_VERSION_MISMATCH`
  - All HTTP errors return RFC 7807-style problem bodies (`type`, `title`, `status`, `code`, `detail`, `retryable`)

Response 200 — AssessQualityResponse
```

**Example with curl:**

```bash
curl -X POST http://localhost:8002/quality/assess \
  -F 'metadata={"task_id":"run-1","session_id":"sess-1","schema_version":"1.0","frame_metadata":[{"frame_id":"f1","captured_at":"2026-12-24T10:00:00Z"}]}' \
  -F "frames=@forearm.jpg"
```

**Example response:**

```json
{
  "schema_version": "1.0",
  "task_id": "run-1",
  "agent_id": "agent2_quality_assessment",
  "status": "ok",
  "quality_reports": [
    {
      "frame_id": "f1",
      "verdict": "acceptable_with_warnings",
      "metrics": {
        "blur":        { "laplacian_variance": 48.3, "normalised_score": 0.68 },
        "exposure":    { "mean_luminance": 122.1, "normalised_score": 0.91 },
        "contrast":    { "rms_contrast": 32.4,   "normalised_score": 0.84 },
        "noise":       { "estimated_sigma": 3.1,  "normalised_score": 0.95 },
        "resolution":  { "width": 3024, "height": 4032, "megapixels": 12.19, "normalised_score": 1.0 },
        "compression": { "block_artifact_score": 0.08, "normalised_score": 0.92 },
        "hair_density":{ "density_score": 0.21, "normalised_score": 0.78 },
        "forearm_roi": { "forearm_detected": true, "forearm_fraction": 0.44, "elongation_ratio": 3.1, "roi_bbox": [210, 95, 2600, 3840] },
        "composite_score": 0.84
      },
      "reason_codes": ["W_BLUR_MARGINAL"],
      "skin_tone_cluster": 1,
      "rank_in_burst": 1
    }
  ],
  "selected_frame_id": "f1",
  "next_agent": "agent3_enhancement",
  "errors": []
}
```

### Dev / test endpoint (base64 JSON)

```
POST /quality/assess-json
Content-Type: application/json
Request schema: AssessQualityJsonRequest (1–8 frames, strict base64 validation)

{
  "schema_version": "1.0",
  "task_id": "run-1",
  "frames": [
    { "frame_id": "f1", "data_b64": "<base64-encoded image>" }
  ]
}
```

---

## Response fields

| Field | Type | Description |
|-------|------|-------------|
| `status` | `ok \| all_rejected \| error` | Burst-level outcome |
| `quality_reports[].verdict` | `acceptable \| acceptable_with_warnings \| reject` | Per-frame verdict |
| `quality_reports[].reason_codes` | `list[str]` | `E_*` = reject-level, `W_*` = warning-level |
| `quality_reports[].metrics.composite_score` | `float 0-1` | Weighted quality score |
| `quality_reports[].skin_tone_cluster` | `int 0-4 \| null` | Fitzpatrick group (fairness gating only) |
| `quality_reports[].rank_in_burst` | `int ≥ 1` | 1 = best frame |
| `selected_frame_id` | `str \| null` | Best non-rejected frame; null when all rejected |
| `next_agent` | `agent3_enhancement \| agent7_guidance \| none` | LangGraph routing hint |

### Reason codes

| Code | Meaning |
|------|---------|
| `E_BLUR` | Laplacian variance below reject threshold |
| `E_EXPOSURE_LOW` | Mean luminance too dark |
| `E_EXPOSURE_HIGH` | Mean luminance too bright / blown out |
| `E_LOW_CONTRAST` | RMS contrast below reject threshold |
| `E_HIGH_NOISE` | Estimated noise sigma above reject threshold |
| `E_LOW_RESOLUTION` | Frame dimensions below minimum |
| `E_COMPRESSION` | JPEG block artifact score above reject threshold |
| `E_HAIR_DENSITY_EXTREME` | Hair Gabor density above extreme threshold |
| `E_NO_FOREARM` | No skin-coloured elongated region detected |
| `W_BLUR_MARGINAL` | Blur marginal (between reject and warning) |
| `W_EXPOSURE_LOW/HIGH_MARGINAL` | Exposure marginal |
| `W_LOW_CONTRAST_MARGINAL` | Contrast marginal |
| `W_HIGH_NOISE_MARGINAL` | Noise marginal |
| `W_LOW_RESOLUTION` | Resolution below warning but above minimum |
| `W_COMPRESSION` | Compression marginal |
| `W_HAIR_DENSITY_HIGH` | Hair density elevated (not extreme) |
| `W_ROI_UNCERTAIN` | Forearm region ambiguous (small area or low elongation) |

---

## Module structure

```
agents/agent2_quality/
  config.py           All thresholds — Pydantic Settings, env-overridable
  schemas.py          Request/response/state Pydantic models
  logging_config.py   JSON structured logging + log_step() context manager
  agent.py            Pipeline orchestrator: assess_frame(), assess_frames_from_bytes(),
                      assess_quality_node() (LangGraph node)
  app.py              FastAPI application
  burst_ranker.py     Rank frames by verdict + score, select best
  verdict.py          Translate per-metric scores → reason codes + verdict
  skin_tone.py        Fitzpatrick cluster estimator (CrCb nearest-centroid)
  metrics/
    blur.py           Laplacian variance sharpness
    exposure.py       Luma histogram + trapezoid score
    contrast.py       RMS contrast (global + ROI-restricted)
    noise.py          High-frequency residual noise sigma
    resolution.py     Dimension gate
    compression.py    JPEG block-boundary artifact score
    hair_density.py   Multi-orientation Gabor + local-mean normalisation
  roi/
    forearm_detector.py   YCrCb + HSV skin mask → largest blob → elongation
    roi_quality.py        ROI-restricted contrast + hair helpers
```

---

## Running tests

```powershell
# From workspace root
python -m pytest tests/agent2/ -v
```

All 160 tests should pass (including `asyncio` and `trio` runs for the new API error tests). Tests are fully offline — no real images needed.

```
tests/agent2/test_metrics.py               (40 tests) — per-metric unit tests
tests/agent2/test_roi.py                   (11 tests) — forearm ROI detection
tests/agent2/test_skin_tone.py             ( 9 tests) — Fitzpatrick estimator
tests/agent2/test_burst_ranker.py          (12 tests) — ranking logic
tests/agent2/test_verdict.py               (15 tests) — verdict engine + invariants
tests/agent2/test_contract.py              (18 tests) — Pydantic schema validation
tests/agent2/test_api.py                   (22 tests) — FastAPI integration (ASGI, no network)
tests/agent2/test_validation_and_handoff.py(33 tests) — validation, lighting/skin tones, Agent 1 handoff, RFC 7807 errors
```

---

## LangGraph integration

`agent.py` exports `assess_quality_node(state: dict) -> dict`.

```python
from agents.agent2_quality.agent import assess_quality_node
from langgraph.graph import StateGraph

graph = StateGraph(RunState)
graph.add_node("assess_quality", assess_quality_node)
```

The node reads `state["captures"]` (list of Agent 1 `CaptureRecord` dicts), validates
`state["schema_version"]` when present, propagates `state["run_id"]` as `task_id`, and loads
bytes from either `state["_frame_bytes"]` (`frame_id → bytes`) or an optional
`state["_storage"]` adapter exposing `.get(storage_key) -> bytes`. It writes
`state["quality_reports"]`, `state["selected_frame_id"]`, and appends to `state["errors"]`.

---

## Configuration reference

| Env variable | Default | Description |
|---|---|---|
| `AGENT2_BLUR_REJECT_THRESHOLD` | `30.0` | Laplacian variance reject floor |
| `AGENT2_BLUR_WARNING_THRESHOLD` | `50.0` | Laplacian variance warning floor |
| `AGENT2_EXPOSURE_UNDEREXPOSED_MEAN_THRESHOLD` | `40.0` | Dark reject mean luma |
| `AGENT2_EXPOSURE_OVEREXPOSED_MEAN_THRESHOLD` | `220.0` | Bright reject mean luma |
| `AGENT2_CONTRAST_RMS_REJECT_THRESHOLD` | `15.0` | RMS contrast reject floor |
| `AGENT2_CONTRAST_RMS_WARNING_THRESHOLD` | `25.0` | RMS contrast warning floor |
| `AGENT2_NOISE_HIGH_NOISE_REJECT_THRESHOLD` | `25.0` | Noise sigma reject ceiling |
| `AGENT2_NOISE_HIGH_NOISE_WARN_THRESHOLD` | `15.0` | Noise sigma warning ceiling |
| `AGENT2_RES_MIN_WIDTH` | `640` | Minimum frame width (px) |
| `AGENT2_RES_MIN_HEIGHT` | `480` | Minimum frame height (px) |
| `AGENT2_COMPRESSION_REJECT_THRESHOLD` | `0.65` | Block artifact reject ceiling |
| `AGENT2_HAIR_EXTREME_REJECT_THRESHOLD` | `0.95` | Hair density reject ceiling |
| `AGENT2_HAIR_HIGH_WARNING_THRESHOLD` | `0.70` | Hair density warning ceiling |
| `AGENT2_ROI_MIN_FOREARM_FRACTION` | `0.10` | Min skin-area fraction for forearm |
| `AGENT2_SERVICE_HOST` | `0.0.0.0` | Bind host |
| `AGENT2_SERVICE_PORT` | `8002` | Bind port |
| `AGENT2_LOG_LEVEL` | `INFO` | Logging level |
