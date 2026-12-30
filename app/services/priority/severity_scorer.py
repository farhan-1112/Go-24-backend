"""Factor A: Severity Scorer (weight 30%). Uses Go-24 AI Vision severity honestly."""

from __future__ import annotations

from typing import Any, Dict, Optional

SEVERITY_SCORE_MAP: Dict[str, float] = {
    "low": 20.0,
    "minor": 20.0,
    "small": 20.0,
    "medium": 50.0,
    "moderate": 50.0,
    "high": 80.0,
    "large": 80.0,
    "severe": 80.0,
    "critical": 100.0,
}


def score_severity(
    *,
    severity: Optional[str] = None,
    ai_confidence: Optional[float] = None,
    uncertainty_status: Optional[str] = None,
    direct_score: Optional[float] = None,
) -> Dict[str, Any]:
    """Normalises severity to [0, 100]. Never treats uncertain predictions as verified."""
    if direct_score is not None:
        val = max(0.0, min(100.0, float(direct_score)))
        return {
            "score": round(val, 2),
            "missing": False,
            "provisional": False,
            "review_required": False,
            "evidence": f"Direct validated severity score ({val:.0f}/100).",
        }

    sev_norm = (severity or "").strip().lower()
    if not sev_norm or sev_norm in ("pending", "unknown", "uncertain", "none", "n/a"):
        return {
            "score": None,
            "missing": True,
            "provisional": True,
            "review_required": True,
            "evidence": "AI severity is pending/uncertain — flagged for officer review (not defaulted to 0).",
        }

    mapped = SEVERITY_SCORE_MAP.get(sev_norm)
    if mapped is None:
        return {
            "score": None,
            "missing": True,
            "provisional": True,
            "review_required": True,
            "evidence": f"Unrecognized severity label '{severity}' — officer review required.",
        }

    uncertain = (uncertainty_status or "").upper() in ("BORDERLINE", "LOW_QUALITY_IMAGE") or (
        ai_confidence is not None and float(ai_confidence) < 0.55
    )
    if uncertain:
        return {
            "score": mapped,
            "missing": False,
            "provisional": True,
            "review_required": True,
            "evidence": (
                f"Severity '{sev_norm.upper()}' mapped to {mapped:.0f}/100 "
                f"(provisional: low/borderline AI confidence{f' {ai_confidence:.0%}' if ai_confidence is not None else ''})."
            ),
        }

    return {
        "score": mapped,
        "missing": False,
        "provisional": False,
        "review_required": False,
        "evidence": f"Severity '{sev_norm.upper()}' mapped to {mapped:.0f}/100.",
    }
