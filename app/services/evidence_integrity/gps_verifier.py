"""Component 2: GPS Location & Service Boundary Verification (weight 20%).

Configurable bands:
  - <= 50 m:   strong location agreement
  - 50–200 m:  moderate difference
  - > 200 m:   location mismatch requiring review

Missing EXIF GPS is marked NOT AVAILABLE (never automatically rejected as fake).
Uses real Mysuru polygon from GeofenceService when available; never invents boundaries.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.core.utils import haversine_distance_meters
from app.services.evidence_integrity.config import IntegrityConfig


def _valid_coords(lat: Optional[float], lng: Optional[float]) -> bool:
    if lat is None or lng is None:
        return False
    try:
        la, lo = float(lat), float(lng)
    except (TypeError, ValueError):
        return False
    if not (-90.0 <= la <= 90.0 and -180.0 <= lo <= 180.0):
        return False
    if la == 0.0 and lo == 0.0:
        return False
    return True


def verify_gps_location(
    *,
    image_lat: Optional[float] = None,
    image_lng: Optional[float] = None,
    complaint_lat: Optional[float] = None,
    complaint_lng: Optional[float] = None,
    browser_lat: Optional[float] = None,
    browser_lng: Optional[float] = None,
    browser_accuracy_m: Optional[float] = None,
    inside_service_boundary: Optional[bool] = None,
    boundary_source_available: bool = True,
    config: Optional[IntegrityConfig] = None,
) -> Dict[str, Any]:
    cfg = config or IntegrityConfig()
    img_ok = _valid_coords(image_lat, image_lng)
    comp_ok = _valid_coords(complaint_lat, complaint_lng)
    brw_ok = _valid_coords(browser_lat, browser_lng)

    flags: List[str] = []

    if not comp_ok:
        return {
            "status": "NOT AVAILABLE",
            "score": None,
            "risk_level": "unknown",
            "image_gps_available": img_ok,
            "image_latitude": round(float(image_lat), 6) if img_ok else None,
            "image_longitude": round(float(image_lng), 6) if img_ok else None,
            "complaint_latitude": None,
            "complaint_longitude": None,
            "distance_meters": None,
            "inside_service_boundary": None,
            "location_match_status": "complaint_gps_missing",
            "location_risk_flags": ["complaint_gps_missing"],
            "explanation": "Complaint pin coordinates are missing or invalid.",
        }

    # Check service boundary (never invent a fake polygon!)
    if not boundary_source_available or inside_service_boundary is None:
        flags.append("geofence_unavailable")
    elif inside_service_boundary is False:
        flags.append("outside_service_boundary")

    # Primary comparison: EXIF GPS vs complaint pin
    distance_m: Optional[float] = None
    comparison_source = "none"
    if img_ok:
        distance_m = haversine_distance_meters(
            (float(image_lat), float(image_lng)),
            (float(complaint_lat), float(complaint_lng)),
        )
        comparison_source = "exif_gps"
    elif brw_ok:
        distance_m = haversine_distance_meters(
            (float(browser_lat), float(browser_lng)),
            (float(complaint_lat), float(complaint_lng)),
        )
        comparison_source = "browser_gps"
        flags.append("exif_gps_missing")
    else:
        flags.append("exif_gps_missing")
        if inside_service_boundary is False:
            return {
                "status": "WARNING",
                "score": 25.0,
                "risk_level": "high",
                "image_gps_available": False,
                "image_latitude": None,
                "image_longitude": None,
                "complaint_latitude": round(float(complaint_lat), 6),
                "complaint_longitude": round(float(complaint_lng), 6),
                "distance_meters": None,
                "inside_service_boundary": False,
                "location_match_status": "outside_boundary",
                "location_risk_flags": flags,
                "explanation": "No image/device GPS metadata available, and complaint pin falls outside the Mysuru service boundary.",
            }
        return {
            "status": "NOT AVAILABLE",
            "score": None,
            "risk_level": "unknown",
            "image_gps_available": False,
            "image_latitude": None,
            "image_longitude": None,
            "complaint_latitude": round(float(complaint_lat), 6),
            "complaint_longitude": round(float(complaint_lng), 6),
            "distance_meters": None,
            "inside_service_boundary": inside_service_boundary,
            "location_match_status": "missing_gps",
            "location_risk_flags": flags,
            "explanation": (
                "Neither EXIF GPS nor device GPS is available to compare against the complaint pin. "
                "Missing GPS does NOT prove the photo is invalid."
            ),
        }

    # Account gently for reported browser GPS accuracy radius when comparing browser coordinates
    effective_dist = distance_m
    if comparison_source == "browser_gps" and browser_accuracy_m and browser_accuracy_m > 0:
        effective_dist = max(0.0, distance_m - min(float(browser_accuracy_m), 100.0))

    if effective_dist <= cfg.gps_strong_match_m:
        match_status = "strong_match"
        score = 96.0 if comparison_source == "exif_gps" else 88.0
        status, risk_level = "VERIFIED", "low"
        explanation = f"{comparison_source.upper()} agrees closely with complaint pin ({distance_m:.1f} m <= {int(cfg.gps_strong_match_m)} m)."
    elif effective_dist <= cfg.gps_moderate_diff_m:
        match_status = "moderate_difference"
        score = 72.0 if comparison_source == "exif_gps" else 68.0
        status, risk_level = "PASS", "low"
        flags.append("moderate_gps_difference")
        explanation = f"{comparison_source.upper()} is {distance_m:.1f} m from the complaint pin (moderate difference, within {int(cfg.gps_moderate_diff_m)} m)."
    else:
        match_status = "location_mismatch"
        score = 28.0 if distance_m <= 1000.0 else 15.0
        status, risk_level = "WARNING", "high"
        flags.append("location_mismatch")
        explanation = (
            f"{comparison_source.upper()} is {distance_m:.1f} m from the complaint pin "
            f"(exceeds {int(cfg.gps_moderate_diff_m)} m; manual review recommended). GPS metadata can also be spoofed."
        )

    if inside_service_boundary is False:
        score = min(score, 20.0)
        status, risk_level = "WARNING", "high"
        match_status = "outside_boundary"
        explanation += " Coordinates fall outside the configured Mysuru service boundary."

    return {
        "status": status,
        "score": round(score, 2),
        "risk_level": risk_level,
        "image_gps_available": img_ok,
        "image_latitude": round(float(image_lat), 6) if img_ok else None,
        "image_longitude": round(float(image_lng), 6) if img_ok else None,
        "complaint_latitude": round(float(complaint_lat), 6),
        "complaint_longitude": round(float(complaint_lng), 6),
        "distance_meters": round(distance_m, 1),
        "inside_service_boundary": inside_service_boundary,
        "comparison_source": comparison_source,
        "location_match_status": match_status,
        "location_risk_flags": flags,
        "explanation": explanation,
    }
