"""
FastAPI application for Agent 2 — Image Quality Assessment.

Endpoints
---------
GET  /health
POST /quality/assess          (multipart: frames[] + JSON body as form field)
POST /quality/assess-json     (JSON body with base64-encoded frames, dev/test only)

The /quality/assess endpoint matches the contract in docs/06-api-design.md.
It accepts:
  - multipart form field "metadata" containing a JSON-serialised
    AssessQualityRequest.
  - one or more file upload fields named "frames" (1–8 files).

Returns AssessQualityResponse with verdict, all metrics, reason codes,
selected_frame_id, and next_agent routing hint.
"""

from __future__ import annotations

import base64
import io
import json
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from agents.agent2_quality.agent import assess_frames_from_bytes
from agents.agent2_quality.config import settings
from agents.agent2_quality.logging_config import configure_logging, get_logger
from agents.agent2_quality.schemas import (
    AssessQualityRequest,
    AssessQualityResponse,
    FrameMetadata,
    HealthResponse,
    QualityBurstResult,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

@asynccontextmanager
async def _lifespan(app: FastAPI):
    configure_logging()
    logger.info("agent2_quality_assessment starting", extra={"extra_fields": {"port": settings.service_port}})
    yield
    logger.info("agent2_quality_assessment stopping")


def create_app() -> FastAPI:
    app = FastAPI(
        title="VeinVision AI — Agent 2: Image Quality Assessment",
        version="1.0.0",
        description=(
            "Assesses the quality of forearm images captured by Agent 1 "
            "and gates downstream processing."
        ),
        lifespan=_lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],       # tighten in production
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------ #
    # Error handlers                                                       #
    # ------------------------------------------------------------------ #

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_error", extra={"extra_fields": {"path": str(request.url)}})
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "type": "https://veinvision.ai/errors/E_INTERNAL",
                "title": "Internal server error",
                "status": 500,
                "code": "E_INTERNAL",
                "detail": str(exc),
                "retryable": False,
            },
        )

    # ------------------------------------------------------------------ #
    # Health                                                               #
    # ------------------------------------------------------------------ #

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    async def health() -> HealthResponse:
        return HealthResponse()

    # ------------------------------------------------------------------ #
    # POST /quality/assess  — multipart upload                            #
    # ------------------------------------------------------------------ #

    @app.post(
        "/quality/assess",
        response_model=AssessQualityResponse,
        status_code=status.HTTP_200_OK,
        tags=["quality"],
        summary="Assess image quality for one burst of frames.",
    )
    async def assess_quality(
        metadata: Annotated[str, Form(description="JSON-serialised AssessQualityRequest")],
        frames: Annotated[list[UploadFile], File(description="1–8 image files")],
    ) -> AssessQualityResponse:
        """
        Accepts a multipart POST with:
        - `metadata` form field: JSON AssessQualityRequest
        - `frames`   file fields: up to 8 image files

        Frame order in `metadata.frame_metadata` must correspond to the order
        of `frames` files.
        """
        # Parse metadata
        try:
            req = AssessQualityRequest.model_validate(json.loads(metadata))
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid metadata JSON: {exc}",
            ) from exc

        if len(frames) == 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="At least one frame file is required.",
            )

        if len(frames) > 8:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Maximum 8 frames per request.",
            )

        # Build (frame_id, raw_bytes) pairs using supplied metadata or fallback IDs.
        pairs: list[tuple[str, bytes]] = []
        for idx, upload in enumerate(frames):
            # Match by position to frame_metadata list; fall back to generated ID.
            if idx < len(req.frame_metadata):
                frame_id = req.frame_metadata[idx].frame_id
            else:
                frame_id = str(uuid.uuid4())

            raw = await upload.read()
            if not raw:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Frame {idx} uploaded with empty body.",
                )
            pairs.append((frame_id, raw))

        result: QualityBurstResult = assess_frames_from_bytes(pairs)
        result = result.model_copy(update={"task_id": req.task_id})

        return _to_response(result)

    # ------------------------------------------------------------------ #
    # POST /quality/assess-json  — base64 payload (dev/test use only)     #
    # ------------------------------------------------------------------ #

    @app.post(
        "/quality/assess-json",
        response_model=AssessQualityResponse,
        status_code=status.HTTP_200_OK,
        tags=["quality", "dev"],
        summary="[Dev] Assess quality with base64-encoded frames in JSON body.",
    )
    async def assess_quality_json(body: dict) -> AssessQualityResponse:
        """
        Accepts a JSON body:
        {
          "task_id": "...",
          "session_id": "...",
          "frames": [{"frame_id": "...", "data_b64": "<base64>"}]
        }

        Intended for integration tests and local development only.
        Do NOT use in production — base64 encoding ~33% payload overhead.
        """
        frames_data = body.get("frames", [])
        if not frames_data:
            raise HTTPException(status_code=422, detail="'frames' list is required.")

        pairs: list[tuple[str, bytes]] = []
        for item in frames_data:
            frame_id = item.get("frame_id", str(uuid.uuid4()))
            data_b64 = item.get("data_b64", "")
            try:
                raw = base64.b64decode(data_b64)
            except Exception as exc:
                raise HTTPException(
                    status_code=422,
                    detail=f"Frame {frame_id}: invalid base64 — {exc}",
                ) from exc
            pairs.append((frame_id, raw))

        result = assess_frames_from_bytes(pairs)
        task_id = body.get("task_id", str(uuid.uuid4()))
        result = result.model_copy(update={"task_id": task_id})

        return _to_response(result)

    return app


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _to_response(result: QualityBurstResult) -> AssessQualityResponse:
    return AssessQualityResponse(
        task_id=result.task_id,
        status=result.status,
        quality_reports=result.quality_reports,
        selected_frame_id=result.selected_frame_id,
        next_agent=result.next_agent,
        errors=result.errors,
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "agents.agent2_quality.app:app",
        host=settings.service_host,
        port=settings.service_port,
        reload=False,
        log_config=None,   # use our JSON logger
    )
