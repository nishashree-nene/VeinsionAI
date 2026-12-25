from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Agent1Metrics:
    """In-process counters matching docs/agents/01-image-acquisition-agent.md §5."""

    frames_attempted: int = 0
    frames_succeeded: int = 0
    frames_rejected: int = 0
    frames_deduplicated: int = 0
    precheck_failed_frames: int = 0
    retries_reported: int = 0
    ingest_durations_ms: list[int] = field(default_factory=list)

    def record_duration(self, duration_ms: int) -> None:
        self.ingest_durations_ms.append(duration_ms)
        # Keep bounded ring buffer
        if len(self.ingest_durations_ms) > 1000:
            self.ingest_durations_ms = self.ingest_durations_ms[-1000:]

    def snapshot(self) -> dict[str, object]:
        total = max(self.frames_attempted, 1)
        avg_ms = (
            round(sum(self.ingest_durations_ms) / len(self.ingest_durations_ms), 2)
            if self.ingest_durations_ms
            else 0.0
        )
        return {
            "acq_upload_success_rate": round(self.frames_succeeded / total, 4)
            if self.frames_attempted
            else None,
            "acq_retry_count": self.retries_reported,
            "acq_precheck_reject_rate": round(self.precheck_failed_frames / total, 4)
            if self.frames_attempted
            else None,
            "acq_ingest_duration_ms_avg": avg_ms,
            "frames_attempted": self.frames_attempted,
            "frames_succeeded": self.frames_succeeded,
            "frames_rejected": self.frames_rejected,
            "frames_deduplicated": self.frames_deduplicated,
        }


agent1_metrics = Agent1Metrics()
