"""Factor E: Unresolved Duration Scorer (weight 10%).

Calculates from original complaint submission time.
Resolved / closed / rejected complaints STOP escalating duration priority.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

TERMINAL_STATUSES = {"resolved", "closed", "rejected"}


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def score_unresolved_duration(
    *,
    created_at: Optional[datetime] = None,
    status: Optional[str] = None,
    resolved_at: Optional[datetime] = None,
    days_unresolved: Optional[float] = None,
    direct_score: Optional[float] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    if direct_score is not None:
        val = max(0.0, min(100.0, float(direct_score)))
        return {
            "score": round(val, 2),
            "days_unresolved": round(float(days_unresolved), 2) if days_unresolved is not None else None,
            "escalating": (status or "").lower() not in TERMINAL_STATUSES,
            "missing": False,
            "provisional": False,
            "review_required": False,
            "evidence": f"Direct unresolved duration score ({val:.0f}/100).",
        }

    st = (status or "submitted").strip().lower()
    if st in TERMINAL_STATUSES:
        frozen_days: Optional[float] = None
        if created_at is not None and resolved_at is not None:
            frozen_days = max(0.0, (_as_utc(resolved_at) - _as_utc(created_at)).total_seconds() / 86400.0)
        return {
            "score": 0.0,
            "days_unresolved": round(frozen_days, 2) if frozen_days is not None else 0.0,
            "escalating": False,
            "missing": False,
            "provisional": False,
            "review_required": False,
            "evidence": f"Complaint status is '{st}' — active duration escalation stopped.",
        }

    if days_unresolved is not None:
        days = max(0.0, float(days_unresolved))
    elif created_at is not None:
        ref = _as_utc(now) if now else datetime.now(timezone.utc)
        days = max(0.0, (ref - _as_utc(created_at)).total_seconds() / 86400.0)
    else:
        return {
            "score": None,
            "days_unresolved": None,
            "escalating": True,
            "missing": True,
            "provisional": True,
            "review_required": False,
            "evidence": "Complaint creation timestamp missing — duration score unavailable.",
        }

    if days < 1.0:
        score = 10.0
        band = "< 1 day"
    elif days <= 3.0:
        score = 30.0
        band = "1–3 days"
    elif days <= 7.0:
        score = 60.0
        band = "4–7 days"
    elif days <= 14.0:
        score = 80.0
        band = "8–14 days"
    else:
        score = 100.0
        band = "> 14 days"

    return {
        "score": score,
        "days_unresolved": round(days, 2),
        "escalating": True,
        "missing": False,
        "provisional": False,
        "review_required": False,
        "evidence": f"Unresolved for {days:.1f} days (band {band} → {score:.0f}/100).",
    }
