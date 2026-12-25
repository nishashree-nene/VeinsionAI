from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.agent1_acquisition.checksum import sha256_hex, verify_client_checksum
from app.agents.agent1_acquisition.metrics import agent1_metrics
from app.agents.agent1_acquisition.sanitizer import sanitize_image
from app.agents.agent1_acquisition.validator import ImageValidator
from app.config import Settings
from app.db.models import AgentStepLog, CaptureModel, RunModel, SessionModel
from app.errors import ProblemError, make_problem
from app.schemas.api import (
    CaptureManifest,
    CaptureUploadItem,
    FrameManifestItem,
    RejectedFrameItem,
)
from app.schemas.contracts import CaptureRecord
from app.storage.local import LocalObjectStorage

logger = logging.getLogger(__name__)


def _parse_captured_at(value: str) -> datetime:
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise make_problem(
            "E_UPLOAD_VALIDATION",
            f"Invalid captured_at ISO-8601 timestamp: '{value}'.",
        ) from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _compute_prechecks_passed(item: FrameManifestItem) -> bool:
    if item.prechecks.prechecks_passed is not None:
        return item.prechecks.prechecks_passed
    blur_ok = item.prechecks.blur is None or item.prechecks.blur >= 0.08
    exposure_ok = item.prechecks.exposure is None or (0.12 <= item.prechecks.exposure <= 0.92)
    return blur_ok and exposure_ok and not item.prechecks.motion_flag


def _model_to_upload_item(model: CaptureModel, *, deduplicated: bool = False) -> CaptureUploadItem:
    meta = model.capture_metadata or {}
    checksums = meta.get("checksums", {})
    prechecks = model.prechecks or {}
    return CaptureUploadItem(
        frame_id=model.frame_id,
        frame_ref=model.frame_ref,
        storage_key=model.storage_key,
        checksum_sha256=model.checksum_sha256,
        client_sha256=checksums.get("client_sha256", ""),
        checksum_ok=bool(checksums.get("checksum_ok", True)),
        prechecks_passed=bool(prechecks.get("prechecks_passed", True)),
        width=model.width,
        height=model.height,
        mime_type=meta.get("mime_type", "image/jpeg"),
        size_bytes=int(meta.get("stored_size_bytes", 0)),
        captured_at=model.captured_at.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        device_class=model.device_class,
        deduplicated=deduplicated,
        image_url=f"/api/v1/captures/{model.frame_id}/image",
        metadata=meta,
    )


def to_capture_record(model: CaptureModel) -> CaptureRecord:
    """Emit authoritative CaptureRecord matching docs/04-agent-communication-workflow.md §3."""
    return CaptureRecord(
        frame_id=model.frame_id,
        storage_key=model.storage_key,
        checksum_sha256=model.checksum_sha256,
        width=model.width,
        height=model.height,
        captured_at=model.captured_at.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        device_class=model.device_class,
        prechecks=dict(model.prechecks or {}),
        metadata=dict(model.capture_metadata or {}),
    )


class IngestionService:
    """Server-side Agent 1 ingestion service.

    Responsibilities:
    1. Validate active consent on session.
    2. Validate frame bytes (magic bytes, size, polyglot, decompression bomb, dimensions, decode).
    3. Verify client SHA-256 checksum against raw uploaded bytes.
    4. Sanitize (orientation-normalize + strip EXIF/GPS metadata).
    5. Persist storage-first, DB-second (with orphan cleanup on DB failure).
    6. Enforce idempotency per (session_id, frame_ref).
    7. Emit CaptureRecord-compatible outputs and write an agent_step_logs audit row.
    """

    def __init__(self, settings: Settings, storage: LocalObjectStorage) -> None:
        self.settings = settings
        self.storage = storage
        self.validator = ImageValidator(settings)

    async def validate_active_session(
        self, db: AsyncSession, session_id: str
    ) -> SessionModel:
        session = await db.get(SessionModel, session_id)
        if session is None:
            raise make_problem("E_NOT_FOUND", f"Session '{session_id}' not found.")

        if session.consent_revoked_at is not None:
            raise make_problem(
                "E_CONSENT_EXPIRED",
                "Consent for this session was revoked. Please re-consent to continue.",
            )

        now = datetime.now(timezone.utc)
        expires_at = session.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if now >= expires_at:
            raise make_problem(
                "E_CONSENT_EXPIRED",
                "Session consent has expired. Please start a new consented session.",
            )
        return session

    async def _get_or_create_run(
        self, db: AsyncSession, session_id: str, requested_run_id: str | None
    ) -> RunModel:
        if requested_run_id:
            existing = await db.get(RunModel, requested_run_id)
            if existing is not None and existing.session_id == session_id:
                return existing
            if existing is not None and existing.session_id != session_id:
                raise make_problem(
                    "E_UPLOAD_VALIDATION",
                    "Requested run_id belongs to a different session.",
                )
            run = RunModel(
                run_id=requested_run_id,
                session_id=session_id,
                status="queued",
                schema_version=self.settings.SCHEMA_VERSION,
                guidance_catalog_version=self.settings.GUIDANCE_CATALOG_VERSION,
            )
        else:
            run = RunModel(
                run_id=str(uuid.uuid4()),
                session_id=session_id,
                status="queued",
                schema_version=self.settings.SCHEMA_VERSION,
                guidance_catalog_version=self.settings.GUIDANCE_CATALOG_VERSION,
            )
        db.add(run)
        await db.flush()
        return run

    async def ingest_burst(
        self,
        *,
        db: AsyncSession,
        session_id: str,
        manifest: CaptureManifest,
        frame_bytes_list: list[bytes],
    ) -> tuple[str, list[CaptureUploadItem], list[RejectedFrameItem], list[CaptureRecord]]:
        started_at = datetime.now(timezone.utc)
        t0 = time.perf_counter()

        await self.validate_active_session(db, session_id)

        if len(frame_bytes_list) == 0:
            raise make_problem("E_UPLOAD_VALIDATION", "No image frames were uploaded.")
        if len(frame_bytes_list) > self.settings.MAX_BURST_FRAMES:
            raise make_problem(
                "E_UPLOAD_VALIDATION",
                f"Too many frames ({len(frame_bytes_list)}). Maximum burst size is {self.settings.MAX_BURST_FRAMES}.",
            )
        if len(frame_bytes_list) != len(manifest.frames):
            raise make_problem(
                "E_UPLOAD_VALIDATION",
                (
                    f"Frame count ({len(frame_bytes_list)}) does not match manifest entries "
                    f"({len(manifest.frames)})."
                ),
            )

        run = await self._get_or_create_run(db, session_id, manifest.run_id)
        accepted_items: list[CaptureUploadItem] = []
        rejected_items: list[RejectedFrameItem] = []
        capture_records: list[CaptureRecord] = []

        for item, raw_bytes in zip(manifest.frames, frame_bytes_list, strict=True):
            agent1_metrics.frames_attempted += 1
            agent1_metrics.retries_reported += item.retry_count
            prechecks_passed = _compute_prechecks_passed(item)
            if not prechecks_passed:
                agent1_metrics.precheck_failed_frames += 1

            # Idempotency check: return existing record if frame_ref was already ingested in session
            existing_stmt = select(CaptureModel).where(
                CaptureModel.session_id == session_id,
                CaptureModel.frame_ref == item.frame_ref,
            )
            existing = (await db.execute(existing_stmt)).scalar_one_or_none()
            if existing is not None:
                agent1_metrics.frames_succeeded += 1
                agent1_metrics.frames_deduplicated += 1
                accepted_items.append(_model_to_upload_item(existing, deduplicated=True))
                capture_records.append(to_capture_record(existing))
                continue

            written_key: str | None = None
            try:
                captured_at = _parse_captured_at(item.captured_at)

                # Step 1: Validate magic bytes, size, polyglot, decompression bomb, dimensions, decode
                validated = self.validator.validate(raw_bytes)

                # Step 2: Verify client SHA-256 against raw uploaded bytes
                raw_sha256 = verify_client_checksum(raw_bytes, item.sha256)

                # Step 3: Sanitize (orientation-normalize + strip EXIF/GPS)
                sanitized = sanitize_image(raw_bytes, validated.pil_format)
                stored_sha256 = sha256_hex(sanitized.data)

                # Step 4: Storage-first write
                frame_id = str(uuid.uuid4())
                storage_key = f"captures/{run.run_id}/{frame_id}.{sanitized.extension}"
                self.storage.put(storage_key, sanitized.data)
                written_key = storage_key

                # Preserve honest metadata (nulls survive verbatim; no fabricated defaults)
                prechecks_dict: dict[str, Any] = {
                    "blur": item.prechecks.blur,
                    "exposure": item.prechecks.exposure,
                    "motion_flag": item.prechecks.motion_flag,
                    "prechecks_passed": prechecks_passed,
                }
                capture_metadata: dict[str, Any] = {
                    "frame_ref": item.frame_ref,
                    "source": item.source,
                    "torch_on": item.torch_on,
                    "orientation_lock": item.orientation_lock,
                    "client_width": item.width,
                    "client_height": item.height,
                    "raw_width": validated.raw_width,
                    "raw_height": validated.raw_height,
                    "mime_type": sanitized.mime_type,
                    "raw_size_bytes": validated.size_bytes,
                    "stored_size_bytes": len(sanitized.data),
                    "exif_stripped": True,
                    "orientation_normalized": True,
                    "settings_reported": item.settings_reported.model_dump(),
                    "checksums": {
                        "client_sha256": item.sha256.strip().lower(),
                        "raw_sha256": raw_sha256,
                        "stored_sha256": stored_sha256,
                        "checksum_ok": True,
                    },
                    "retry_count": item.retry_count,
                }

                # Step 5: DB insert (second, after storage write)
                capture = CaptureModel(
                    frame_id=frame_id,
                    run_id=run.run_id,
                    session_id=session_id,
                    frame_ref=item.frame_ref,
                    storage_key=storage_key,
                    checksum_sha256=stored_sha256,
                    width=sanitized.width,
                    height=sanitized.height,
                    captured_at=captured_at,
                    device_class=item.device_class,
                    prechecks=prechecks_dict,
                    capture_metadata=capture_metadata,
                )
                db.add(capture)
                await db.flush()

                agent1_metrics.frames_succeeded += 1
                accepted_items.append(_model_to_upload_item(capture, deduplicated=False))
                capture_records.append(to_capture_record(capture))

            except ProblemError as exc:
                if written_key is not None:
                    self.storage.delete(written_key)
                agent1_metrics.frames_rejected += 1
                rejected_items.append(
                    RejectedFrameItem(
                        frame_ref=item.frame_ref,
                        code=exc.code,
                        status=exc.status,
                        detail=exc.detail,
                        retryable=exc.retryable,
                    )
                )
            except Exception as exc:
                if written_key is not None:
                    self.storage.delete(written_key)
                logger.exception("Unexpected error ingesting frame %s", item.frame_ref)
                agent1_metrics.frames_rejected += 1
                rejected_items.append(
                    RejectedFrameItem(
                        frame_ref=item.frame_ref,
                        code="E_INTERNAL",
                        status=500,
                        detail="Unexpected error processing frame.",
                        retryable=True,
                    )
                )

        duration_ms = int((time.perf_counter() - t0) * 1000)
        agent1_metrics.record_duration(duration_ms)

        step_status = "ok" if accepted_items else "error"
        db.add(
            AgentStepLog(
                run_id=run.run_id,
                agent="agent1",
                node="ingest_captures",
                started_at=started_at,
                duration_ms=duration_ms,
                status=step_status,
                detail={
                    "accepted_count": len(accepted_items),
                    "rejected_count": len(rejected_items),
                    "rejected_codes": [r.code for r in rejected_items],
                },
            )
        )
        await db.commit()

        # If zero frames survived validation, raise the specific error code
        # so single-frame failures return their exact RFC 7807 status (413/415/422).
        if not accepted_items:
            if len(rejected_items) == 1:
                r = rejected_items[0]
                raise make_problem(
                    r.code,
                    r.detail,
                    status=r.status,
                    retryable=r.retryable,
                    run_id=run.run_id,
                    extra={"rejected": [r.model_dump()]},
                )
            raise make_problem(
                "E_UPLOAD_VALIDATION",
                "All submitted frames failed validation.",
                status=422,
                run_id=run.run_id,
                extra={"rejected": [r.model_dump() for r in rejected_items]},
            )

        return run.run_id, accepted_items, rejected_items, capture_records
