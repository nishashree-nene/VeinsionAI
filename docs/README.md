# VeinVision AI — Specification Set

VeinVision AI is a multi-agent system that analyzes forearm images captured with an ordinary
smartphone RGB camera, detects visible and faint vein-like structures, and produces a vein
visualization map annotated with per-region confidence and evidence levels.

## Documents

| # | Document | Purpose |
|---|----------|---------|
| 01 | [System Requirements](01-system-requirements.md) | Goals, scope, functional/non-functional requirements, constraints, risks |
| 02 | [System Architecture](02-system-architecture.md) | Component topology, technology stack, data flow, uncertainty policy |
| 03 | [Agent Responsibilities](03-agent-responsibilities.md) | Responsibilities, inputs, outputs, failure modes for all 8 agents |
| 04 | [Agent Communication Workflow](04-agent-communication-workflow.md) | LangGraph topology, shared state schema, message contracts, routing rules |
| 05 | [Database Design](05-database-design.md) | ER model, DDL, retention and privacy rules |
| 06 | [API Design](06-api-design.md) | REST + streaming endpoints, schemas, error model, auth |
| 07 | [Development Milestones](07-development-milestones.md) | Phased delivery plan with acceptance criteria |
| 08 | [Testing Strategy](08-testing-strategy.md) | Test layers, fairness benchmark, regression corpus, calibration checks |
| A1 | [Agent 1 — Image Acquisition](agents/01-image-acquisition-agent.md) | Full architecture and specification of the Image Acquisition Agent |

## Governing Principles

1. **Evidence over inference.** Every visualization element is labeled as one of:
   `observed` (direct image evidence), `inferred` (model prediction with uncertainty), or
   `not_assessable` (insufficient evidence). A rendered map must never present an inferred
   vein segment with the same visual encoding as an observed one.
2. **RGB camera limits are acknowledged, not hidden.** Consumer RGB sensors, with their
   IR-blocking filters and lossy compression, cannot reliably reveal deep or non-surface
   veins. The system targets only veins whose absorption signature influences the recorded
   RGB pixels, and reports uncertainty where it cannot separate vein from hair, shadow,
   tendon, or pigment variation.
3. **Fairness across skin tones and forearm variants.** Performance is measured and gated
   per skin-tone group, hair-density group, and forearm thickness group; a release is blocked
   if any group degrades beyond thresholds (see Testing Strategy).
4. **Non-clinical positioning.** The system is a visualization and study aid. It must not be
   marketed or used for venipuncture guidance, diagnosis, or any clinical decision without
   future regulatory clearance.
