from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import JSON

from app.db.base import Base

# Use PostgreSQL JSONB when running on Postgres, portable JSON on SQLite (tests/local dev).
JSONType = JSON().with_variant(JSONB(), "postgresql")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_uuid_str() -> str:
    return str(uuid.uuid4())


class User(Base):
    """Minimal users table matching docs/05-database-design.md."""

    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid_str)
    display_name: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class SessionModel(Base):
    """A session groups captures under one consent grant (docs/05-database-design.md)."""

    __tablename__ = "sessions"

    session_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid_str)
    user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=True
    )
    consent_text_hash: Mapped[str] = mapped_column(Text, nullable=False)
    consent_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    consent_revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    client_meta: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    runs: Mapped[list[RunModel]] = relationship(back_populates="session", cascade="all, delete-orphan")


class RunModel(Base):
    """Run record matching docs/05-database-design.md.

    Note: In Agent 1 milestone, runs are created in 'queued' status only; Agents 2–8 are not implemented.
    """

    __tablename__ = "runs"
    __table_args__ = (Index("idx_runs_session", "session_id", "created_at"),)

    run_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid_str)
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    outcome_reasons: Mapped[list[str]] = mapped_column(JSONType, nullable=False, default=list)
    schema_version: Mapped[str] = mapped_column(String(16), nullable=False, default="1.0")
    guidance_catalog_version: Mapped[str] = mapped_column(String(16), nullable=False, default="1.0")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    p95_target_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    session: Mapped[SessionModel] = relationship(back_populates="runs")
    captures: Mapped[list[CaptureModel]] = relationship(back_populates="run", cascade="all, delete-orphan")


class CaptureModel(Base):
    """Validated, sanitized capture frame record (docs/05-database-design.md)."""

    __tablename__ = "captures"
    __table_args__ = (
        Index("idx_captures_run", "run_id"),
        Index("idx_captures_session", "session_id"),
        UniqueConstraint("session_id", "frame_ref", name="uq_captures_session_frame_ref"),
    )

    frame_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid_str)
    run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("runs.run_id", ondelete="CASCADE"), nullable=False
    )
    session_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False
    )
    frame_ref: Mapped[str] = mapped_column(String(128), nullable=False)
    storage_key: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    checksum_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    device_class: Mapped[str] = mapped_column(Text, nullable=False)
    prechecks: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    capture_metadata: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    purged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    run: Mapped[RunModel] = relationship(back_populates="captures")


class AgentStepLog(Base):
    """Audit log of agent execution steps (docs/05-database-design.md)."""

    __tablename__ = "agent_step_logs"
    __table_args__ = (Index("idx_step_logs_run", "run_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("runs.run_id", ondelete="CASCADE"), nullable=False
    )
    agent: Mapped[str] = mapped_column(String(32), nullable=False)
    node: Mapped[str] = mapped_column(String(64), nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)  # ok | fallback | error | skipped
    detail: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
