# 05 — Database Design

PostgreSQL is the system of record for run history. Images and derived rasters live in
object storage; the DB stores keys and hashes only.

## 1. ER Overview

```
user ──< session ──< run ──< capture ──< quality_report
                       │        └── frame files in object storage (keys only)
                       ├──< enhancement_artifact
                       ├──< detection_set ──< segment ──< segment_classification
                       │                      └──< robustness_score
                       ├──< guidance_event
                       └──< agent_step_log (1 row per agent execution)
```

## 2. Tables (DDL sketch)

```sql
CREATE TABLE users (
    user_id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    display_name    TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at      TIMESTAMPTZ            -- soft delete; triggers image purge
);

-- A session groups captures under one consent grant.
CREATE TABLE sessions (
    session_id      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         UUID REFERENCES users(user_id) ON DELETE CASCADE,
    consent_text_hash TEXT NOT NULL,        -- hash of the consent copy shown
    consent_at      TIMESTAMPTZ NOT NULL,
    client_meta     JSONB NOT NULL,         -- user agent, device class, screen
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE runs (
    run_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id      UUID NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    status          TEXT NOT NULL CHECK (status IN
                      ('queued','running','completed','completed_with_caveats',
                       'inconclusive','failed')),
    outcome_reasons JSONB NOT NULL DEFAULT '[]',
    schema_version  TEXT NOT NULL,
    guidance_catalog_version TEXT NOT NULL,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at     TIMESTAMPTZ,
    p95_target_ms   INT
);
CREATE INDEX idx_runs_session ON runs(session_id, created_at DESC);

CREATE TABLE captures (
    frame_id        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id          UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    storage_key     TEXT NOT NULL UNIQUE,
    checksum_sha256 TEXT NOT NULL,
    width           INT NOT NULL, height INT NOT NULL,
    captured_at     TIMESTAMPTZ NOT NULL,
    device_class    TEXT NOT NULL,
    prechecks       JSONB NOT NULL,
    capture_metadata JSONB NOT NULL DEFAULT '{}',  -- best-effort client settings
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    purged_at       TIMESTAMPTZ
);
CREATE INDEX idx_captures_run ON captures(run_id);

CREATE TABLE quality_reports (
    id              BIGSERIAL PRIMARY KEY,
    frame_id        UUID NOT NULL REFERENCES captures(frame_id) ON DELETE CASCADE,
    verdict         TEXT NOT NULL CHECK (verdict IN
                      ('acceptable','acceptable_with_warnings','reject')),
    metrics         JSONB NOT NULL,
    reason_codes    JSONB NOT NULL DEFAULT '[]',
    skin_tone_cluster INT CHECK (skin_tone_cluster BETWEEN 0 AND 5),
    rank_in_burst   INT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (frame_id)
);

CREATE TABLE enhancement_artifacts (
    id              BIGSERIAL PRIMARY KEY,
    run_id          UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    frame_id        UUID NOT NULL REFERENCES captures(frame_id) ON DELETE CASCADE,
    enhanced_key    TEXT NOT NULL,
    contrast_key    TEXT NOT NULL,
    hair_mask_key   TEXT,
    roi_mask_key    TEXT NOT NULL,
    provenance      JSONB NOT NULL,          -- ordered op chain
    contrast_sufficiency TEXT NOT NULL CHECK (contrast_sufficiency IN
                      ('sufficient','marginal','insufficient')),
    caveats         JSONB NOT NULL DEFAULT '[]',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE detection_sets (
    id              BIGSERIAL PRIMARY KEY,
    run_id          UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    frame_id        UUID NOT NULL REFERENCES captures(frame_id) ON DELETE CASCADE,
    detectability_score REAL NOT NULL,
    fallback_used   BOOLEAN NOT NULL DEFAULT false,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (run_id)
);

CREATE TABLE segments (
    segment_id      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    detection_set_id BIGINT NOT NULL REFERENCES detection_sets(id) ON DELETE CASCADE,
    polyline_px     JSONB NOT NULL,           -- [[x,y], ...]
    width_px        REAL NOT NULL,
    confidence      REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    evidence_tier   TEXT NOT NULL CHECK (evidence_tier IN
                      ('observed','inferred','not_assessable'))
);
CREATE INDEX idx_segments_set ON segments(detection_set_id);

CREATE TABLE topology_edges (        -- optional but useful; branch connectivity
    detection_set_id BIGINT REFERENCES detection_sets(id) ON DELETE CASCADE,
    segment_a        UUID REFERENCES segments(segment_id) ON DELETE CASCADE,
    segment_b        UUID REFERENCES segments(segment_id) ON DELETE CASCADE,
    PRIMARY KEY (segment_a, segment_b)
);

CREATE TABLE segment_classifications (
    segment_id      UUID PRIMARY KEY REFERENCES segments(segment_id) ON DELETE CASCADE,
    label           TEXT NOT NULL CHECK (label IN ('vein','hair','crease','shadow_edge',
                      'pigmentation_boundary','tendon_edge','artifact')),
    probability     REAL NOT NULL,
    depth_ordinal   TEXT NOT NULL CHECK (depth_ordinal IN
                      ('surface_apparent','subsurface_apparent','unknown')),
    explanation_codes JSONB NOT NULL DEFAULT '[]',
    final_tier      TEXT NOT NULL,
    final_confidence REAL NOT NULL              -- after robustness caps
);

CREATE TABLE robustness_scores (
    segment_id      UUID REFERENCES segments(segment_id) ON DELETE CASCADE,
    stability       REAL NOT NULL,
    confidence_cap  REAL,
    run_flags       JSONB NOT NULL DEFAULT '[]',
    group_flags     JSONB NOT NULL DEFAULT '[]',
    PRIMARY KEY (segment_id)
);

CREATE TABLE guidance_events (
    id              BIGSERIAL PRIMARY KEY,
    run_id          UUID REFERENCES runs(run_id) ON DELETE CASCADE,
    phase           TEXT NOT NULL CHECK (phase IN ('pre_capture','post_analysis')),
    reason_code     TEXT NOT NULL,
    severity        TEXT NOT NULL CHECK (severity IN ('info','warning','action_required')),
    message         TEXT NOT NULL,
    catalog_version TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE agent_step_logs (
    id              BIGSERIAL PRIMARY KEY,
    run_id          UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    agent           TEXT NOT NULL,            -- 'agent1'..'agent8' names
    node            TEXT NOT NULL,
    started_at      TIMESTAMPTZ NOT NULL,
    duration_ms     INT NOT NULL,
    status          TEXT NOT NULL,            -- ok | fallback | error | skipped
    detail          JSONB NOT NULL DEFAULT '{}'   -- decisions, thresholds, fallback cause
);
CREATE INDEX idx_step_logs_run ON agent_step_logs(run_id);
```

## 3. Result Read Model

Analysis results are read mainly from the joined tables above; for map rendering the client
receives an assembled `AnalysisResult` (doc 06). Optionally, materialize
`run_results_materialized` if list-view queries become slow; not required initially.

## 4. Data Retention and Privacy

- Image files (captures + derivatives) purged after 30 days by scheduled job; DB rows keep
  metadata and derived *vector* results (segments/classifications), not raster data.
  `captures.purged_at` records the sweep.
- User deletion: `users.deleted_at` set; cascade purge job removes sessions → runs →
  object-storage keys; reconciliation job verifies zero orphan objects.
- Consent audit: `sessions.consent_text_hash` + `consent_at` demonstrate what the user agreed
  to and when, without storing the full text repeatedly.

## 5. Operational Notes

- JSONB GIN indexes on `quality_reports.metrics` and `agent_step_logs.detail` support
  analytics queries (rejection-rate dashboards, fairness group reporting).
- All timestamps `TIMESTAMPTZ` UTC.
- Migrations via Alembic; every DDL change ships with a backfill plan.
