from __future__ import annotations

from typing import Any, TypedDict


class CaptureRecord(TypedDict):
    """Authoritative Agent 1 output contract per docs/04-agent-communication-workflow.md §3."""

    frame_id: str
    storage_key: str
    checksum_sha256: str
    width: int
    height: int
    captured_at: str  # ISO-8601 UTC
    device_class: str
    prechecks: dict[str, Any]  # {"blur": float, "exposure": float, "motion_flag": bool}
    metadata: dict[str, Any]  # capture settings as reported by client (best-effort)


class RunState(TypedDict, total=False):
    """Shared state shape (Agent 1 fields populated; Agents 2–8 fields reserved)."""

    run_id: str
    session_id: str
    captures: list[CaptureRecord]
