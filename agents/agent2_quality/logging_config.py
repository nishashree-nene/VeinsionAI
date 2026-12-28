"""
Structured JSON logging for Agent 2.

Every log record emitted by Agent 2 code should include:
  - timestamp (ISO-8601 UTC)
  - level
  - logger name
  - message
  - run_id / frame_id when available (injected via LogContext)
  - duration_ms when timing a step

Usage
-----
from agents.agent2_quality.logging_config import get_logger, log_step

logger = get_logger(__name__)
logger.info("assess_quality started", extra={"run_id": run_id, "frame_id": frame_id})

with log_step(logger, "blur_detection", run_id=run_id, frame_id=frame_id) as ctx:
    score = compute_blur(img)
    ctx["blur_score"] = score
"""

import json
import logging
import sys
import time
from contextlib import contextmanager
from typing import Any, Generator

from agents.agent2_quality.config import settings


class _JSONFormatter(logging.Formatter):
    """Render every log record as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # Thread extras attached via logger.info(..., extra={...})
        for key in ("run_id", "frame_id", "agent", "node", "duration_ms"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        # Arbitrary extras
        if hasattr(record, "extra_fields"):
            payload.update(record.extra_fields)
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging() -> None:
    """Call once at application startup."""
    root = logging.getLogger()
    if root.handlers:
        return  # already configured (e.g. during tests)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JSONFormatter())
    root.addHandler(handler)
    root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))

    # Silence noisy third-party loggers.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a logger for the given module name."""
    configure_logging()
    return logging.getLogger(name)


@contextmanager
def log_step(
    logger: logging.Logger,
    step_name: str,
    **extra: Any,
) -> Generator[dict[str, Any], None, None]:
    """
    Context manager that logs step start/end with timing.

    Yields a dict the caller can mutate to attach extra fields to the
    completion log record.

        with log_step(logger, "blur_detection", run_id=rid) as ctx:
            ctx["blur_score"] = score
    """
    ctx: dict[str, Any] = {}
    t0 = time.perf_counter()
    logger.debug("step_start", extra={"extra_fields": {"step": step_name, **extra}})
    try:
        yield ctx
    except Exception:
        duration_ms = int((time.perf_counter() - t0) * 1000)
        logger.exception(
            "step_error",
            extra={
                "extra_fields": {
                    "step": step_name,
                    "duration_ms": duration_ms,
                    **extra,
                    **ctx,
                }
            },
        )
        raise
    else:
        duration_ms = int((time.perf_counter() - t0) * 1000)
        logger.info(
            "step_complete",
            extra={
                "extra_fields": {
                    "step": step_name,
                    "duration_ms": duration_ms,
                    **extra,
                    **ctx,
                }
            },
        )
