"""Main Weighted Priority Risk Engine for Go-24 (v2.0.0).

Strictly 3 operational risk levels:
  - 0–34:  LOW    (#16a34a)
  - 35–69: MEDIUM (#eab308)
  - 70–100: HIGH  (#dc2626)

6-factor weights (sum = 100%):
  - severity:                        25%
  - traffic_road_exposure:           20%
  - sensitive_facility_exposure:     20%
  - residential_population_exposure: 15%
  - safety_environmental_impact:     15%
  - unresolved_duration:              5%

Assessment confidence and review-required status are returned separately from risk level.
Missing factors are NEVER silently assigned 0; weights are re-normalized and flagged provisional.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.services.priority.config import (
    ALGORITHM_VERSION,
    PRIORITY_COLORS,
    PRIORITY_THRESHOLDS,
    PRIORITY_WEIGHTS,
)
from app.services.priority.duration_scorer import TERMINAL_STATUSES, score_unresolved_duration
from app.services.priority.impact_scorer import score_residential_population_exposure
from app.services.priority.location_scorer import (
    infer_nearest_road,
    score_sensitive_facility_exposure,
)
from app.services.priority.safety_scorer import score_safety_environmental_impact
from app.services.priority.severity_scorer import score_severity
from app.services.priority.traffic_scorer import score_traffic_road_exposure


def score_to_level(score: float) -> str:
    s = max(0.0, min(100.0, float(score)))
    for lo, hi, level in PRIORITY_THRESHOLDS:
        if lo <= s <= hi:
            return level
    return "HIGH" if s >= 70.0 else "LOW"


def calculate_priority_score(
    *,
    severity: Optional[str] = None,
    ai_confidence: Optional[float] = None,
    uncertainty_status: Optional[str] = None,
    category: Optional[str] = None,
    description: Optional[str] = None,
    status: Optional[str] = "submitted",
    created_at: Optional[datetime] = None,
    resolved_at: Optional[datetime] = None,
    days_unresolved: Optional[float] = None,
    nearby_places: Optional[List[Dict[str, Any]]] = None,
    has_valid_gps: bool = True,
    explicit_road_class: Optional[str] = None,
    explicit_road_name: Optional[str] = None,
    verified_traffic: Optional[Dict[str, Any]] = None,
    unique_reporting_citizens: Optional[int] = None,
    verified_affected_population: Optional[int] = None,
    verified_report_count: Optional[int] = None,
    master_complaint_id: Optional[str] = None,
    direct_factors: Optional[Dict[str, float]] = None,
    weights: Optional[Dict[str, int]] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Calculates the complete explainable 3-tier (LOW/MEDIUM/HIGH) risk assessment."""
    w_map = weights or PRIORITY_WEIGHTS
    if sum(w_map.values()) != 100:
        raise ValueError(f"Priority weights must sum to 100 (got {sum(w_map.values())}).")

    df = direct_factors or {}

    road_info = infer_nearest_road(
        nearby_places,
        explicit_road_class=explicit_road_class,
        explicit_road_name=explicit_road_name,
    )

    f_sev = score_severity(
        severity=severity,
        ai_confidence=ai_confidence,
        uncertainty_status=uncertainty_status,
        direct_score=df.get("severity"),
    )
    f_trf = score_traffic_road_exposure(
        road_info=road_info,
        nearby_places=nearby_places,
        has_valid_gps=has_valid_gps,
        verified_traffic=verified_traffic,
        direct_score=df.get("traffic_road_exposure"),
    )
    f_fac = score_sensitive_facility_exposure(
        nearby_places=nearby_places,
        has_valid_gps=has_valid_gps,
        description=description,
        direct_score=df.get("sensitive_facility_exposure", df.get("location_sensitivity")),
    )
    f_res = score_residential_population_exposure(
        unique_reporting_citizens=unique_reporting_citizens,
        verified_affected_population=verified_affected_population,
        nearby_places=nearby_places,
        has_valid_gps=has_valid_gps,
        direct_score=df.get("residential_population_exposure", df.get("citizens_affected")),
    )
    f_saf = score_safety_environmental_impact(
        category=category,
        severity=severity,
        description=description,
        traffic_exposure_score=f_trf.get("score"),
        access_impact_detected=bool(f_fac.get("access_impact_detected")),
        direct_score=df.get("safety_environmental_impact"),
    )
    f_dur = score_unresolved_duration(
        created_at=created_at,
        status=status,
        resolved_at=resolved_at,
        days_unresolved=days_unresolved,
        direct_score=df.get("unresolved_duration"),
        now=now,
    )

    all_factors = {
        "severity": f_sev,
        "traffic_road_exposure": f_trf,
        "sensitive_facility_exposure": f_fac,
        "residential_population_exposure": f_res,
        "safety_environmental_impact": f_saf,
        "unresolved_duration": f_dur,
    }

    missing_factors: List[str] = []
    available_weight = 0.0
    weighted_sum = 0.0
    contributions: Dict[str, Optional[float]] = {}
    factor_values: Dict[str, Optional[float]] = {}
    evidence_map: Dict[str, str] = {}
    review_required = False
    provisional = False

    for name, res in all_factors.items():
        wt = float(w_map[name])
        val = res.get("score")
        evidence_map[name] = str(res.get("evidence") or "")
        if res.get("review_required"):
            review_required = True
        if res.get("provisional"):
            provisional = True
        if res.get("missing") or val is None:
            missing_factors.append(name)
            factor_values[name] = None
            contributions[name] = None
        else:
            factor_values[name] = round(float(val), 2)
            contrib = (float(val) * wt) / 100.0
            contributions[name] = round(contrib, 2)
            weighted_sum += float(val) * wt
            available_weight += wt

    if available_weight <= 0:
        final_score = 0.0
        provisional = True
        review_required = True
    elif available_weight < 100.0:
        final_score = round(max(0.0, min(100.0, weighted_sum / available_weight)), 2)
        provisional = True
    else:
        final_score = round(max(0.0, min(100.0, weighted_sum / 100.0)), 2)

    is_terminal = (status or "").strip().lower() in TERMINAL_STATUSES
    level = score_to_level(final_score)

    # Separate honest assessment confidence (0..1 & band) independent of LOW/MEDIUM/HIGH risk
    conf = 1.0
    conf -= 0.16 * len(missing_factors)
    if f_trf.get("data_mode") == "estimated_proxy":
        conf -= 0.12
    elif f_trf.get("data_mode") == "unknown":
        conf -= 0.18
    if f_res.get("data_mode") == "proxy_osm_context":
        conf -= 0.10
    if f_sev.get("review_required"):
        conf -= 0.15
    conf = round(max(0.15, min(1.0, conf)), 2)
    conf_band = "high" if conf >= 0.80 else "medium" if conf >= 0.55 else "low"

    # Top concise reasons for officer dashboard display
    key_reasons = [
        f"{k.replace('_', ' ').title()}: {evidence_map[k]}"
        for k, _v in sorted(
            ((k, v) for k, v in contributions.items() if v is not None),
            key=lambda kv: kv[1],
            reverse=True,
        )[:3]
    ]

    return {
        "score": final_score,
        "level": level,
        "color": PRIORITY_COLORS.get(level, "#64748b"),
        "factors": factor_values,
        "weights": dict(w_map),
        "contributions": contributions,
        "evidence": evidence_map,
        "key_reasons": key_reasons,
        "missing_factors": missing_factors,
        "provisional": provisional,
        "review_required": review_required,
        "assessment_confidence": conf,
        "assessment_confidence_band": conf_band,
        "escalating": not is_terminal,
        "days_unresolved": f_dur.get("days_unresolved"),
        "road_classification": road_info,
        "traffic_exposure": {
            "data_mode": f_trf.get("data_mode"),
            "source": f_trf.get("traffic_source"),
            "timestamp": f_trf.get("traffic_timestamp"),
            "period": f_trf.get("traffic_period"),
            "measured_vehicles_per_hour": f_trf.get("measured_vehicles_per_hour"),
            "vehicle_exposure": f_trf.get("vehicle_exposure"),
            "pedestrian_exposure": f_trf.get("pedestrian_exposure"),
            "distinct_roads_200m": f_trf.get("distinct_roads_200m"),
        },
        "residential_exposure": {
            "data_mode": f_res.get("data_mode"),
            "score": f_res.get("score"),
            "unique_reporting_citizens": unique_reporting_citizens,
            "verified_affected_population": verified_affected_population,
        },
        "corroboration": {
            "master_complaint_id": master_complaint_id,
            "verified_report_count": verified_report_count,
            "unique_reporting_citizens": unique_reporting_citizens,
            "note": "Duplicate reports corroborate the issue; report count is NOT treated as population affected or severity.",
        },
        "algorithm_version": ALGORITHM_VERSION,
        "calculated_at": datetime.now(timezone.utc),
        "nearby_sensitive_locations": f_fac.get("nearby_summary") or [],
    }
