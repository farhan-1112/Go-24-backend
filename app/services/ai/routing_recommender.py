"""Department mapping and officer routing recommender for Go-24."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

DEPARTMENT_CATALOG: Dict[str, Dict[str, Any]] = {
    "ROADS": {
        "code": "ROADS",
        "name": "Roads & Highways Department",
        "sla_hours": 48,
        "description": "Handles potholes, broken roads, road cracks, and asphalt resurfacing.",
    },
    "SANITATION": {
        "code": "SANITATION",
        "name": "Solid Waste & Sanitation Department",
        "sla_hours": 24,
        "description": "Handles illegal garbage dumps, waste collection delays, and street cleaning.",
    },
    "DRAINAGE": {
        "code": "DRAINAGE",
        "name": "Drainage & Sewerage Department",
        "sla_hours": 12,
        "description": "Handles open manholes, sewer overflows, and waterlogging / stormwater drains.",
    },
    "STREETLIGHT": {
        "code": "STREETLIGHT",
        "name": "Street Lighting & Electrical Department",
        "sla_hours": 36,
        "description": "Handles non-functioning streetlights, exposed poles, and electrical hazards.",
    },
    "WATER": {
        "code": "WATER",
        "name": "Water Supply & Pipeline Department",
        "sla_hours": 24,
        "description": "Handles pipeline leaks, contaminated water, and supply outages.",
    },
}

CATEGORY_TO_DEPT_CODE: Dict[str, str] = {
    "pothole": "ROADS",
    "broken road": "ROADS",
    "road crack": "ROADS",
    "garbage": "SANITATION",
    "garbage dump": "SANITATION",
    "open manhole": "DRAINAGE",
    "waterlogging": "DRAINAGE",
    "streetlight": "STREETLIGHT",
    "water_supply": "WATER",
    "other": "ROADS",
}


def resolve_department_code(issue_category: str) -> str:
    normalized = (issue_category or "").strip().lower()
    return CATEGORY_TO_DEPT_CODE.get(normalized, "ROADS")


def resolve_department_info(issue_category: str) -> Dict[str, Any]:
    code = resolve_department_code(issue_category)
    return dict(DEPARTMENT_CATALOG.get(code, DEPARTMENT_CATALOG["ROADS"]))


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 3)


def recommend_routing(
    issue_category: str,
    zone: str = "Central Zone",
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    officers: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Map an issue category to a department and rank the best officer from Go-24 officer records."""
    department = resolve_department_info(issue_category)
    dept_code = department["code"]
    target_zone = (zone or "Central Zone").strip()

    routing_criteria = {
        "department_code": dept_code,
        "preferred_zone": target_zone,
        "require_available": True,
        "priority_order": ["department_match", "zone_match_or_nearest_gps", "lowest_active_load"],
    }

    if not officers:
        return {
            "routing_mode": "CRITERIA_ONLY",
            "department": department,
            "recommended_officer": None,
            "candidate_count": 0,
            "officer_routing_criteria": routing_criteria,
        }

    available = [
        o for o in officers
        if o.get("is_available", True) and o.get("status", "active") == "active"
    ]
    if not available:
        return {
            "routing_mode": "NO_AVAILABLE_OFFICER",
            "department": department,
            "recommended_officer": None,
            "candidate_count": len(officers),
            "officer_routing_criteria": routing_criteria,
        }

    scored = []
    for off in available:
        off_dept = str(off.get("department_code") or off.get("department_id") or off.get("department") or "").strip().upper()
        off_zone = str(off.get("zone") or off.get("ward") or "").strip()
        dept_match = off_dept == dept_code
        zone_match = bool(off_zone) and off_zone.lower() == target_zone.lower()

        off_lat = off.get("latitude")
        off_lon = off.get("longitude")
        dist_km: Optional[float] = None
        if latitude is not None and longitude is not None and off_lat is not None and off_lon is not None:
            try:
                dist_km = _haversine_km(float(latitude), float(longitude), float(off_lat), float(off_lon))
            except (TypeError, ValueError):
                dist_km = None

        active_load = int(
            off.get("active_load")
            if off.get("active_load") is not None
            else off.get("assigned_count", 0)
        )
        off_id = str(off.get("officer_id") or off.get("id") or off.get("_id") or "")

        rank_key = (
            0 if dept_match else 1,
            0 if zone_match else 1,
            dist_km if dist_km is not None else float("inf"),
            active_load,
            off_id,
        )
        scored.append((rank_key, off, dist_km, dept_match, zone_match, active_load))

    scored.sort(key=lambda item: item[0])
    _, best_raw, best_dist, dept_match, zone_match, active_load = scored[0]

    reason_parts = [f"department={'matched' if dept_match else 'fallback'} ({dept_code})"]
    reason_parts.append(f"zone={'matched' if zone_match else 'nearest_available'} ({best_raw.get('zone', 'N/A')})")
    if best_dist is not None:
        reason_parts.append(f"distance={best_dist}km")
    reason_parts.append(f"active_load={active_load}")

    recommended_officer = {
        "officer_id": str(best_raw.get("officer_id") or best_raw.get("id") or best_raw.get("_id") or ""),
        "name": best_raw.get("name"),
        "designation": best_raw.get("designation", "Department Officer"),
        "department_code": str(
            best_raw.get("department_code") or best_raw.get("department_id") or best_raw.get("department") or dept_code
        ).upper(),
        "zone": best_raw.get("zone") or best_raw.get("ward") or target_zone,
        "active_load": active_load,
        "distance_km": best_dist,
        "department_matched": dept_match,
        "zone_matched": zone_match,
        "routing_reason": ", ".join(reason_parts),
    }

    return {
        "routing_mode": "OFFICER_SELECTED",
        "department": department,
        "recommended_officer": recommended_officer,
        "candidate_count": len(available),
        "officer_routing_criteria": routing_criteria,
    }
