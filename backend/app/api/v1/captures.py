from __future__ import annotations

import json

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import Response
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.agent1_acquisition.service import _model_to_upload_item
from app.api.v1.sessions import get_db
from app.db.models import CaptureModel
from app.errors import make_problem
from app.schemas.api import (
    CaptureListResponse,
    CaptureManifest,
    CaptureUploadResponse,
)

router = APIRouter(prefix="/api/v1", tags=["captures"])


@router.post(
    "/sessions/{session_id}/captures",
    response_model=CaptureUploadResponse,
    status_code=201,
)
async def upload_captures(
    session_id: str,
    request: Request,
    frames: list[UploadFile] = File(...),
    manifest: str = Form(...),
    db: AsyncSession = Depends(get_db),
) -> CaptureUploadResponse:
    """Ingest 1..8 forearm image frames with manifest metadata (Agent 1)."""
    settings = request.app.state.settings
    ingestion_service = request.app.state.ingestion_service

    # Validate manifest JSON before reading full frame payloads
    try:
        manifest_raw = json.loads(manifest)
        parsed_manifest = CaptureManifest.model_validate(manifest_raw)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise make_problem(
            "E_UPLOAD_VALIDATION",
            f"Invalid capture manifest: {exc}",
        ) from exc

    if parsed_manifest.schema_version != settings.SCHEMA_VERSION:
        raise make_problem(
            "E_UPLOAD_VALIDATION",
            (
                f"Unsupported manifest schema_version '{parsed_manifest.schema_version}'. "
                f"Expected '{settings.SCHEMA_VERSION}'."
            ),
        )

    # Read frame bytes with bounded overflow read (MAX_FRAME_BYTES + 1) to avoid unbounded RAM use
    frame_bytes_list: list[bytes] = []
    max_read = settings.MAX_FRAME_BYTES + 1
    for upload in frames:
        data = await upload.read(max_read)
        frame_bytes_list.append(data)

    run_id, accepted, rejected, _capture_records = await ingestion_service.ingest_burst(
        db=db,
        session_id=session_id,
        manifest=parsed_manifest,
        frame_bytes_list=frame_bytes_list,
    )

    return CaptureUploadResponse(
        schema_version=settings.SCHEMA_VERSION,
        session_id=session_id,
        run_id=run_id,
        captures=accepted,
        rejected=rejected,
    )


@router.get(
    "/sessions/{session_id}/captures",
    response_model=CaptureListResponse,
)
async def list_session_captures(
    session_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> CaptureListResponse:
    """List persisted capture records for a session."""
    settings = request.app.state.settings
    stmt = (
        select(CaptureModel)
        .where(CaptureModel.session_id == session_id)
        .order_by(CaptureModel.created_at.asc())
    )
    rows = (await db.execute(stmt)).scalars().all()
    return CaptureListResponse(
        schema_version=settings.SCHEMA_VERSION,
        session_id=session_id,
        captures=[_model_to_upload_item(row) for row in rows],
    )


@router.get("/captures/{frame_id}/image")
async def get_capture_image(
    frame_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Return the sanitized, EXIF-stripped stored frame image."""
    capture = await db.get(CaptureModel, frame_id)
    if capture is None or capture.purged_at is not None:
        raise make_problem("E_NOT_FOUND", f"Capture '{frame_id}' not found.")

    storage = request.app.state.storage
    if not storage.exists(capture.storage_key):
        raise make_problem("E_NOT_FOUND", f"Stored image for capture '{frame_id}' is missing.")

    data = storage.get(capture.storage_key)
    mime_type = (capture.capture_metadata or {}).get("mime_type", "image/jpeg")
    return Response(content=data, media_type=mime_type)
