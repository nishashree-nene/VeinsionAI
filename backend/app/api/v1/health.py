from __future__ import annotations

from fastapi import APIRouter, Request

from app.agents.agent1_acquisition.metrics import agent1_metrics

router = APIRouter(tags=["health"])


@router.get("/healthz")
async def healthz(request: Request) -> dict[str, str]:
    settings = request.app.state.settings
    return {"status": "ok", "agent": "agent1", "schema_version": settings.SCHEMA_VERSION}


@router.get("/api/v1/metrics/agent1")
async def get_agent1_metrics() -> dict[str, object]:
    return agent1_metrics.snapshot()
