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
import json
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from agents.agent2_quality.agent import assess_frames_from_bytes
from agents.agent2_quality.config import settings
from agents.agent2_quality.logging_config import configure_logging, get_logger
from agents.agent2_quality.schemas import (
    AssessQualityJsonRequest,
    AssessQualityRequest,
    AssessQualityResponse,
    HealthResponse,
    QualityBurstResult,
)

logger = get_logger(__name__)


def _problem_response(
    *,
    code: str,
    title: str,
    status_code: int,
    detail: str,
    retryable: bool = False,
    run_id: str | None = None,
) -> JSONResponse:
    """Return an RFC 7807-style problem body per docs/06-api-design.md §3."""
    body: dict[str, object] = {
        "type": f"https://veinvision.ai/errors/{code}",
        "title": title,
        "status": status_code,
        "code": code,
        "detail": detail,
        "retryable": retryable,
    }
    if run_id is not None:
        body["run_id"] = run_id
    return JSONResponse(status_code=status_code, content=body)


class _ProblemError(Exception):
    def __init__(
        self,
        *,
        code: str,
        title: str,
        status_code: int,
        detail: str,
        retryable: bool = False,
        run_id: str | None = None,
    ) -> None:
        super().__init__(detail)
        self.code = code
        self.title = title
        self.status_code = status_code
        self.detail = detail
        self.retryable = retryable
        self.run_id = run_id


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
    # Error handlers (RFC 7807)                                            #
    # ------------------------------------------------------------------ #

    @app.exception_handler(_ProblemError)
    async def _problem_handler(request: Request, exc: _ProblemError) -> JSONResponse:
        logger.warning(
            "request_error",
            extra={"extra_fields": {"path": str(request.url), "code": exc.code, "status": exc.status_code}},
        )
        return _problem_response(
            code=exc.code,
            title=exc.title,
            status_code=exc.status_code,
            detail=exc.detail,
            retryable=exc.retryable,
            run_id=exc.run_id,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        logger.warning(
            "validation_error",
            extra={"extra_fields": {"path": str(request.url), "errors": exc.errors()}},
        )
        return _problem_response(
            code="E_QUALITY_VALIDATION",
            title="Invalid request payload",
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc.errors()),
            retryable=False,
        )

    @app.exception_handler(HTTPException)
    async def _http_handler(request: Request, exc: HTTPException) -> JSONResponse:
        code = "E_FRAME_TOO_LARGE" if exc.status_code == 413 else "E_QUALITY_VALIDATION"
        return _problem_response(
            code=code,
            title="Request error",
            status_code=exc.status_code,
            detail=str(exc.detail),
            retryable=False,
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_error", extra={"extra_fields": {"path": str(request.url)}})
        return _problem_response(
            code="E_INTERNAL",
            title="Internal server error",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected server error occurred.",
            retryable=True,
        )

    # ------------------------------------------------------------------ #
    # Health                                                               #
    # ------------------------------------------------------------------ #

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    async def health() -> HealthResponse:
        return HealthResponse(schema_version=settings.schema_version)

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
        try:
            req = AssessQualityRequest.model_validate(json.loads(metadata))
        except Exception as exc:
            raise _ProblemError(
                code="E_QUALITY_VALIDATION",
                title="Invalid metadata JSON",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid metadata JSON: {exc}",
            ) from exc

        if req.schema_version != settings.schema_version:
            raise _ProblemError(
                code="E_SCHEMA_VERSION_MISMATCH",
                title="Unsupported schema version",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Unsupported schema_version '{req.schema_version}'; "
                    f"expected '{settings.schema_version}'."
                ),
                run_id=req.task_id,
            )

        if len(frames) == 0:
            raise _ProblemError(
                code="E_QUALITY_VALIDATION",
                title="No frames provided",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="At least one frame file is required.",
                run_id=req.task_id,
            )

        if len(frames) > 8:
            raise _ProblemError(
                code="E_QUALITY_VALIDATION",
                title="Too many frames",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Maximum 8 frames per request.",
                run_id=req.task_id,
            )

        if len(req.frame_metadata) != len(frames):
            raise _ProblemError(
                code="E_QUALITY_VALIDATION",
                title="Frame count mismatch",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Uploaded frame count ({len(frames)}) does not match "
                    f"metadata.frame_metadata length ({len(req.frame_metadata)})."
                ),
                run_id=req.task_id,
            )

        max_read = settings.max_frame_bytes + 1
        pairs: list[tuple[str, bytes]] = []
        for idx, upload in enumerate(frames):
            frame_id = req.frame_metadata[idx].frame_id
            raw = await upload.read(max_read)
            if not raw:
                raise _ProblemError(
                    code="E_QUALITY_VALIDATION",
                    title="Empty frame upload",
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Frame {idx} ({frame_id}) uploaded with empty body.",
                    run_id=req.task_id,
                )
            if len(raw) > settings.max_frame_bytes:
                raise _ProblemError(
                    code="E_FRAME_TOO_LARGE",
                    title="Frame exceeds size limit",
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=(
                        f"Frame {idx} ({frame_id}) exceeds maximum allowed size "
                        f"of {settings.max_frame_bytes} bytes."
                    ),
                    run_id=req.task_id,
                )
            pairs.append((frame_id, raw))

        result: QualityBurstResult = assess_frames_from_bytes(pairs, task_id=req.task_id)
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
    async def assess_quality_json(body: AssessQualityJsonRequest) -> AssessQualityResponse:
        """
        Accepts a typed JSON body with 1–8 base64-encoded image frames.
        Intended for integration tests and local development only.
        """
        task_id = body.task_id or str(uuid.uuid4())
        if body.schema_version != settings.schema_version:
            raise _ProblemError(
                code="E_SCHEMA_VERSION_MISMATCH",
                title="Unsupported schema version",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Unsupported schema_version '{body.schema_version}'; "
                    f"expected '{settings.schema_version}'."
                ),
                run_id=task_id,
            )

        pairs: list[tuple[str, bytes]] = []
        for item in body.frames:
            try:
                raw = base64.b64decode(item.data_b64, validate=True)
            except Exception as exc:
                raise _ProblemError(
                    code="E_QUALITY_VALIDATION",
                    title="Invalid base64 payload",
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Frame {item.frame_id}: invalid base64 — {exc}",
                    run_id=task_id,
                ) from exc
            if not raw:
                raise _ProblemError(
                    code="E_QUALITY_VALIDATION",
                    title="Empty frame payload",
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Frame {item.frame_id}: decoded image payload is empty.",
                    run_id=task_id,
                )
            if len(raw) > settings.max_frame_bytes:
                raise _ProblemError(
                    code="E_FRAME_TOO_LARGE",
                    title="Frame exceeds size limit",
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=(
                        f"Frame {item.frame_id} exceeds maximum allowed size "
                        f"of {settings.max_frame_bytes} bytes."
                    ),
                    run_id=task_id,
                )
            pairs.append((item.frame_id, raw))

        result = assess_frames_from_bytes(pairs, task_id=task_id)
        return _to_response(result)

    return app


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _to_response(result: QualityBurstResult) -> AssessQualityResponse:
    return AssessQualityResponse(
        schema_version=result.schema_version,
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
