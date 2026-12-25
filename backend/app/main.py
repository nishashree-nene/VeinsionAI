from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.agents.agent1_acquisition.service import IngestionService
from app.api.v1 import captures, health, sessions
from app.config import Settings
from app.config import settings as default_settings
from app.db.base import Base, build_engine, build_sessionmaker
from app.errors import ProblemError, make_problem
from app.middleware import RateLimitMiddleware, SecurityHeadersMiddleware
from app.storage.local import LocalObjectStorage

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = REPO_ROOT / "frontend"


def create_app(
    override_settings: Settings | None = None,
    *,
    auto_create_tables: bool = False,
) -> FastAPI:
    cfg = override_settings or default_settings
    engine = build_engine(cfg.DATABASE_URL)
    sessionmaker = build_sessionmaker(engine)
    storage = LocalObjectStorage(cfg.STORAGE_DIR)
    ingestion_service = IngestionService(cfg, storage)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if auto_create_tables or cfg.DATABASE_URL.startswith("sqlite"):
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
        yield
        await engine.dispose()

    app = FastAPI(
        title="VeinVision AI API",
        version="0.1.0",
        description="VeinVision AI — Agent 1 (Image Acquisition Agent) ingestion service.",
        lifespan=lifespan,
    )

    app.state.settings = cfg
    app.state.engine = engine
    app.state.sessionmaker = sessionmaker
    app.state.storage = storage
    app.state.ingestion_service = ingestion_service

    # Middleware
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(RateLimitMiddleware, requests_per_minute=cfg.RATE_LIMIT_PER_MIN)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "Idempotency-Key"],
    )

    # RFC 7807 Exception handlers
    @app.exception_handler(ProblemError)
    async def handle_problem_error(_request: Request, exc: ProblemError):
        return exc.to_response()

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_request: Request, exc: RequestValidationError):
        return make_problem(
            "E_UPLOAD_VALIDATION",
            f"Request validation error: {exc.errors()}",
            status=422,
        ).to_response()

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, _exc: Exception):
        return make_problem("E_INTERNAL", "An unexpected server error occurred.").to_response()

    # API routes
    app.include_router(health.router)
    app.include_router(sessions.router)
    app.include_router(captures.router)

    # Serve mobile-responsive web capture client from the same origin when present
    if FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

    return app


app = create_app()
