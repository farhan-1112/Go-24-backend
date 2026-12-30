"""Factor F: Duplicate Evidence Scorer (weight 10%).

Integrates Go-24's existing `master_complaints` verified duplicate grouping.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def score_duplicate_evidence(
    *,
    verified_report_count: Optional[int] = None,
    master_complaint_id: Optional[str] = None,
    direct_score: Optional[float] = None,
) -> Dict[str, Any]:
    if direct_score is not None:
        val = max(0.0, min(100.0, float(direct_score)))
        return {
            "score": round(val, 2),
            "missing": False,
            "provisional": False,
            "review_required": False,
            "evidence": f"Direct duplicate evidence score ({val:.0f}/100).",
        }

    if verified_report_count is None:
        return {
            "score": 10.0,
            "missing": False,
            "provisional": True,
            "review_required": False,
            "evidence": "Not yet clustered — single report baseline (10/100).",
        }

    n = max(1, int(verified_report_count))
    if n <= 1:
        score = 10.0
        band = "1 report"
    elif n <= 5:
        score = 30.0
        band = "2–5 reports"
    elif n <= 15:
        score = 60.0
        band = "6–15 reports"
    elif n <= 30:
        score = 80.0
        band = "16–30 reports"
    else:
        score = 100.0
        band = ">30 reports"

    mid_note = f" under {master_complaint_id}" if master_complaint_id else ""
    return {
        "score": score,
        "missing": False,
        "provisional": False,
        "review_required": False,
        "evidence": f"{n} verified report(s){mid_note} (band {band} → {score:.0f}/100).",
    }
