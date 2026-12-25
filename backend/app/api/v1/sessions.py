from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import SessionModel
from app.errors import make_problem
from app.schemas.api import (
    SessionCreateRequest,
    SessionCreateResponse,
    SessionStatusResponse,
)

router = APIRouter(prefix="/api/v1/sessions", tags=["sessions"])

# Canonical hash reference when client doesn't send its own copy hash
DEFAULT_CONSENT_COPY = (
    "VeinVision AI non-clinical forearm imaging consent v1.0. "
    "RGB forearm images only; stored up to 30 days; consent may be revoked anytime."
)


async def get_db(request: Request):
    async with request.app.state.sessionmaker() as session:
        yield session


def _is_session_active(session: SessionModel) -> bool:
    if session.consent_revoked_at is not None:
        return False
    expires_at = session.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) < expires_at


@router.post("", response_model=SessionCreateResponse, status_code=201)
async def create_session(
    payload: SessionCreateRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> SessionCreateResponse:
    """Create a consented capture session per docs/06-api-design.md."""
    if not payload.consent_acknowledged:
        raise make_problem(
            "E_CONSENT_REQUIRED",
            "Explicit user consent is required before creating a capture session.",
        )

    settings = request.app.state.settings
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(hours=settings.SESSION_TTL_HOURS)
    consent_hash = (
        payload.consent_text_hash.strip()
        if payload.consent_text_hash and payload.consent_text_hash.strip()
        else hashlib.sha256(DEFAULT_CONSENT_COPY.encode("utf-8")).hexdigest()
    )

    session = SessionModel(
        session_id=str(uuid.uuid4()),
        consent_text_hash=consent_hash,
        consent_at=now,
        expires_at=expires_at,
        client_meta=payload.client_meta.model_dump(),
    )
    db.add(session)
    await db.commit()
    await db.refresh(session)

    return SessionCreateResponse(
        schema_version=settings.SCHEMA_VERSION,
        session_id=session.session_id,
        consent_at=session.consent_at,
        expires_at=session.expires_at,
        retention_days=settings.RETENTION_DAYS,
        consent_text_hash=session.consent_text_hash,
    )


@router.get("/{session_id}", response_model=SessionStatusResponse)
async def get_session(
    session_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> SessionStatusResponse:
    session = await db.get(SessionModel, session_id)
    if session is None:
        raise make_problem("E_NOT_FOUND", f"Session '{session_id}' not found.")
    settings = request.app.state.settings
    return SessionStatusResponse(
        schema_version=settings.SCHEMA_VERSION,
        session_id=session.session_id,
        active=_is_session_active(session),
        consent_at=session.consent_at,
        consent_revoked_at=session.consent_revoked_at,
        expires_at=session.expires_at,
        retention_days=settings.RETENTION_DAYS,
    )


@router.post("/{session_id}/revoke", response_model=SessionStatusResponse)
async def revoke_session_consent(
    session_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> SessionStatusResponse:
    """Revoke consent mid-session so subsequent uploads halt immediately."""
    session = await db.get(SessionModel, session_id)
    if session is None:
        raise make_problem("E_NOT_FOUND", f"Session '{session_id}' not found.")

    if session.consent_revoked_at is None:
        session.consent_revoked_at = datetime.now(timezone.utc)
        await db.commit()
        await db.refresh(session)

    settings = request.app.state.settings
    return SessionStatusResponse(
        schema_version=settings.SCHEMA_VERSION,
        session_id=session.session_id,
        active=False,
        consent_at=session.consent_at,
        consent_revoked_at=session.consent_revoked_at,
        expires_at=session.expires_at,
        retention_days=settings.RETENTION_DAYS,
    )
