"""
Burst ranker for Agent 2.

Given a list of QualityReports (one per frame), this module:
  1. Assigns a rank_in_burst (1 = best) to each report.
  2. Selects the best acceptable frame for downstream analysis.

Ranking criterion (descending priority):
  a. verdict tier: "acceptable" > "acceptable_with_warnings" > "reject"
  b. composite_score (higher is better) within the same tier
  c. frame order (earlier = more stable capture) as tiebreaker

The returned reports have rank_in_burst set in-place (via model_copy).
selected_frame_id is None when all frames are rejected.
"""

from __future__ import annotations

from agents.agent2_quality.schemas import QualityReport

_VERDICT_RANK = {
    "acceptable": 0,
    "acceptable_with_warnings": 1,
    "reject": 2,
}


def rank_burst(
    reports: list[QualityReport],
) -> tuple[list[QualityReport], str | None]:
    """
    Rank frames within a burst and select the best acceptable frame.

    Parameters
    ----------
    reports:
        Unranked QualityReport objects in capture order (index 0 = earliest).

    Returns
    -------
    (ranked_reports, selected_frame_id)
        ranked_reports: same reports with rank_in_burst set (1 = best).
        selected_frame_id: frame_id of the best non-rejected frame, or None.
    """
    if not reports:
        return [], None

    # Sort key: (verdict_tier, -composite_score, capture_order)
    indexed = list(enumerate(reports))
    indexed.sort(
        key=lambda pair: (
            _VERDICT_RANK[pair[1].verdict],
            -pair[1].metrics.composite_score,
            pair[0],
        )
    )

    ranked: list[QualityReport] = []
    selected_frame_id: str | None = None

    for rank, (_, report) in enumerate(indexed, start=1):
        updated = report.model_copy(update={"rank_in_burst": rank})
        ranked.append(updated)
        if rank == 1 and updated.verdict != "reject":
            selected_frame_id = updated.frame_id

    # Reorder to original capture order for consistent downstream consumption.
    # Callers that want sorted order should sort by rank_in_burst themselves.
    original_order: dict[str, QualityReport] = {r.frame_id: r for r in ranked}
    final = [original_order[r.frame_id] for r in reports]

    return final, selected_frame_id
