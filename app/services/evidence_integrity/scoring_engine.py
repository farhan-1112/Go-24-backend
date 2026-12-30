"""Deterministic 6-Component Evidence Integrity Scoring Engine (v2.0.0).

Strictly SEPARATE from Complaint Priority Score:
  - Priority Score = urgency/danger of the civic problem.
  - Evidence Integrity Score = technical consistency & integrity of submitted evidence.
  - NOT a probability of authenticity (a score of 95 does NOT mean "95% genuine").

Unavailable-component policy:
  - Components with status 'NOT AVAILABLE' / 'NOT CHECKED' (score=None) are NOT silently
    awarded full points and NOT silently treated as FAILED.
  - Final score is normalized over evaluable component weights, and always reports
    `evaluated_count`, `unavailable_count`, `warning_count`.
  - A confirmed SHA-256 mismatch (`hash_mismatch_critical`) always caps the classification
    to 'High evidence risk' with a critical integrity warning.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.services.evidence_integrity.config import (
    INTEGRITY_ENGINE_VERSION,
    INTEGRITY_THRESHOLDS,
    INTEGRITY_WEIGHTS,
    IntegrityConfig,
)

COMPONENT_LABELS: Dict[str, str] = {
    "metadata_originality": "Original Evidence & Metadata",
    "gps_verification": "GPS Location Verification",
    "duplicate_detection": "Duplicate Evidence Detection",
    "manipulation_screening": "Image Manipulation Screening",
    "quality_assessment": "Image Quality Assessment",
    "cryptographic_integrity": "SHA-256 File Integrity",
}


def classify_integrity_score(score: Optional[float], *, sha256_mismatch: bool = False) -> str:
    if sha256_mismatch:
        return "High evidence risk"
    if score is None:
        return "Needs manual verification"
    s = max(0.0, min(100.0, float(score)))
    for lo, hi, label in INTEGRITY_THRESHOLDS:
        if lo <= s <= hi:
            return label
    return "High evidence risk"


def calculate_evidence_integrity_score(
    *,
    metadata_verification: Dict[str, Any],
    gps_verification: Dict[str, Any],
    duplicate_verification: Dict[str, Any],
    manipulation_screening: Dict[str, Any],
    quality_assessment: Dict[str, Any],
    cryptographic_integrity: Dict[str, Any],
    config: Optional[IntegrityConfig] = None,
    evaluated_at: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Deterministically aggregates all 6 verification components into an explainable report."""
    cfg = config or IntegrityConfig()
    w_map = cfg.weights or INTEGRITY_WEIGHTS
    if sum(w_map.values()) != 100:
        raise ValueError(f"Evidence integrity weights must sum to 100 (got {sum(w_map.values())}).")

    components: Dict[str, Dict[str, Any]] = {
        "metadata_originality": metadata_verification,
        "gps_verification": gps_verification,
        "duplicate_detection": duplicate_verification,
        "manipulation_screening": manipulation_screening,
        "quality_assessment": quality_assessment,
        "cryptographic_integrity": cryptographic_integrity,
    }

    available_weight = 0.0
    weighted_sum = 0.0
    evaluated_count = 0
    unavailable_count = 0
    warning_count = 0
    component_scores: Dict[str, Optional[float]] = {}
    component_statuses: Dict[str, str] = {}
    risk_flags: List[str] = []
    breakdown: List[Dict[str, Any]] = []

    for key, comp in components.items():
        wt = float(w_map[key])
        st = str(comp.get("status") or "NOT CHECKED").upper()
        sc = comp.get("score")
        component_statuses[key] = st

        if st in ("WARNING", "SUSPICIOUS", "FAILED"):
            warning_count += 1

        if sc is None or st in ("NOT AVAILABLE", "NOT CHECKED"):
            unavailable_count += 1
            component_scores[key] = None
            contrib: Optional[float] = None
        else:
            val = max(0.0, min(100.0, float(sc)))
            evaluated_count += 1
            available_weight += wt
            weighted_sum += val * wt
            component_scores[key] = round(val, 2)
            contrib = round((val * wt) / 100.0, 2)

        exp = str(comp.get("explanation") or comp.get("screening_explanation") or "")
        breakdown.append(
            {
                "key": key,
                "label": COMPONENT_LABELS.get(key, key),
                "weight": int(wt),
                "status": st,
                "score": component_scores[key],
                "contribution": contrib,
                "risk_level": comp.get("risk_level") or comp.get("forensic_risk_level") or comp.get("duplicate_risk_level") or "unknown",
                "explanation": exp,
            }
        )

    # Collect structured risk flags
    for fl in metadata_verification.get("metadata_anomaly_flags") or []:
        risk_flags.append(str(fl))
    for fl in gps_verification.get("location_risk_flags") or []:
        risk_flags.append(str(fl))
    if duplicate_verification.get("exact_duplicate"):
        risk_flags.append("exact_duplicate_sha256")
    elif duplicate_verification.get("perceptual_duplicate"):
        risk_flags.append("perceptual_duplicate_phash")
    for fl in manipulation_screening.get("suspicious_editing_indicators") or []:
        risk_flags.append(str(fl))
    for fl in quality_assessment.get("quality_warnings") or []:
        risk_flags.append(str(fl))

    sha256_mismatch = cryptographic_integrity.get("integrity_status") == "hash_mismatch_critical"
    if sha256_mismatch:
        risk_flags.append("critical_sha256_mismatch")

    if available_weight <= 0.0:
        final_score: Optional[float] = None
    else:
        final_score = round(max(0.0, min(100.0, weighted_sum / available_weight)), 2)

    # Critical SHA-256 tamper override: cap score & force high evidence risk
    if sha256_mismatch and final_score is not None:
        final_score = min(final_score, 25.0)

    classification = classify_integrity_score(final_score, sha256_mismatch=sha256_mismatch)
    ts = (evaluated_at or datetime.now(timezone.utc)).isoformat()

    return {
        "engine_version": INTEGRITY_ENGINE_VERSION,
        "integrity_score": final_score,
        "integrity_classification": classification,
        "evaluated_count": evaluated_count,
        "unavailable_count": unavailable_count,
        "warning_count": warning_count,
        "total_components": len(components),
        "weights": dict(w_map),
        "component_scores": component_scores,
        "component_statuses": component_statuses,
        "breakdown": breakdown,
        "risk_flags": sorted(set(risk_flags)),
        "critical_integrity_warning": sha256_mismatch,
        "disclaimer": (
            "Score reflects technical consistency across evaluated checks, NOT a probability "
            "that the photo is authentic. Officer judgement is authoritative."
        ),
        "evaluated_at": ts,
        "metadata_verification": metadata_verification,
        "gps_verification": gps_verification,
        "duplicate_verification": duplicate_verification,
        "manipulation_screening": manipulation_screening,
        "quality_assessment": quality_assessment,
        "cryptographic_integrity": cryptographic_integrity,
    }
