"""Factor B: Traffic, Vehicle & Pedestrian Exposure Scorer (weight 20%).

Strict 4-tier traffic data hierarchy:
  1. measured_verified — official/verified vehicle counts (with source, date, period)
  2. local_verified    — reliable local traffic survey tier
  3. estimated_proxy   — transparent proxy from OSM road class, connectivity density,
                         transit hubs & nearby public land use (NEVER invents vehicle counts!)
  4. unknown           — missing GPS / insufficient evidence (NEVER treated as zero traffic!)

Evaluates vehicle exposure and pedestrian exposure separately.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.services.priority.config import ROAD_CLASS_PROFILES


def score_traffic_road_exposure(
    *,
    road_info: Optional[Dict[str, Any]] = None,
    nearby_places: Optional[List[Dict[str, Any]]] = None,
    has_valid_gps: bool = True,
    verified_traffic: Optional[Dict[str, Any]] = None,
    direct_score: Optional[float] = None,
) -> Dict[str, Any]:
    """Scores traffic & road exposure [0, 100] with explicit measured-vs-estimated provenance."""
    if direct_score is not None:
        val = max(0.0, min(100.0, float(direct_score)))
        return {
            "score": round(val, 2),
            "missing": False,
            "provisional": False,
            "review_required": False,
            "data_mode": "direct_override",
            "traffic_source": "direct_input",
            "traffic_timestamp": None,
            "vehicle_exposure": round(val, 1),
            "pedestrian_exposure": round(val, 1),
            "measured_vehicles_per_hour": None,
            "road_class": (road_info or {}).get("road_class") or "unknown",
            "road_name": (road_info or {}).get("name"),
            "evidence": f"Direct traffic & road exposure score ({val:.0f}/100).",
        }

    ri = road_info or {}
    r_class = str(ri.get("road_class") or "unknown").lower()
    r_name = ri.get("name")
    r_label, base_veh, base_ped = ROAD_CLASS_PROFILES.get(r_class, ROAD_CLASS_PROFILES["unknown"])

    # Tier 1 & Tier 2: Verified measured or local traffic data
    if isinstance(verified_traffic, dict) and (
        verified_traffic.get("vehicles_per_hour") is not None
        or verified_traffic.get("traffic_tier") is not None
    ):
        vph = verified_traffic.get("vehicles_per_hour")
        src = str(verified_traffic.get("source") or "verified_local_traffic")
        ts = verified_traffic.get("measured_at")
        period = verified_traffic.get("period") or "unspecified_period"
        mode = "measured_verified" if vph is not None else "local_verified"

        if vph is not None:
            v = max(0.0, float(vph))
            if v < 150:
                veh_score = 22.0
            elif v < 500:
                veh_score = 45.0
            elif v < 1200:
                veh_score = 72.0
            else:
                veh_score = 94.0
            v_note = f"Measured {int(round(v))} veh/hr ({period}, source: {src})"
        else:
            tier_map = {"very_low": 15.0, "low": 28.0, "moderate": 52.0, "high": 78.0, "very_high": 94.0}
            tier = str(verified_traffic.get("traffic_tier") or "moderate").lower()
            veh_score = tier_map.get(tier, 50.0)
            v_note = f"Verified local traffic tier '{tier}' (source: {src})"

        ped_score = float(verified_traffic.get("pedestrian_score") or base_ped or 40.0)
        combined = round(max(0.0, min(100.0, 0.65 * veh_score + 0.35 * ped_score)), 2)
        return {
            "score": combined,
            "missing": False,
            "provisional": False,
            "review_required": False,
            "data_mode": mode,
            "traffic_source": src,
            "traffic_timestamp": ts,
            "traffic_period": period,
            "measured_vehicles_per_hour": float(vph) if vph is not None else None,
            "vehicle_exposure": round(veh_score, 1),
            "pedestrian_exposure": round(ped_score, 1),
            "road_class": r_class,
            "road_name": r_name,
            "evidence": f"{v_note}; pedestrian exposure={ped_score:.0f}/100 → {combined:.0f}/100.",
        }

    # Tier 4: Missing GPS and no explicit road classification -> unknown (NEVER assume zero traffic!)
    if not has_valid_gps and r_class == "unknown":
        return {
            "score": None,
            "missing": True,
            "provisional": True,
            "review_required": True,
            "data_mode": "unknown",
            "traffic_source": None,
            "traffic_timestamp": None,
            "measured_vehicles_per_hour": None,
            "vehicle_exposure": None,
            "pedestrian_exposure": None,
            "road_class": "unknown",
            "road_name": None,
            "evidence": "Traffic & road exposure unknown (missing GPS and road data — NOT treated as zero traffic).",
        }

    # Tier 3: Transparent proxy from OSM road class + connectivity + transit + land use
    # NEVER fabricates a vehicle count!
    if r_class == "unknown":
        # GPS exists but no road segment in local OSM cache
        if not nearby_places:
            return {
                "score": None,
                "missing": True,
                "provisional": True,
                "review_required": True,
                "data_mode": "unknown",
                "traffic_source": "openstreetmap_cache_insufficient",
                "traffic_timestamp": None,
                "measured_vehicles_per_hour": None,
                "vehicle_exposure": None,
                "pedestrian_exposure": None,
                "road_class": "unknown",
                "road_name": None,
                "evidence": "Verified traffic counts unavailable and no OSM road class found nearby (NOT assumed zero).",
            }
        r_label, base_veh, base_ped = ("Unclassified Road (proxy)", 38.0, 38.0)

    places = nearby_places or []
    # Connectivity proxy: count of distinct road entries within 200m
    distinct_roads_200m = len({
        str(p.get("name") or "").strip().lower()
        for p in places
        if p.get("category") == "road" and float(p.get("distance_m") or 999.0) <= 200.0
    })
    conn_bonus = min(14.0, max(0, distinct_roads_200m - 1) * 3.5)

    # Transit & footfall proxy within 200m (kept separate from sensitive-facility access-zone scoring)
    transit_near = any(
        p.get("category") in ("bus_stop", "railway_station") and float(p.get("distance_m") or 999.0) <= 200.0
        for p in places
    )
    market_near = any(
        p.get("category") == "market" and float(p.get("distance_m") or 999.0) <= 200.0
        for p in places
    )
    park_or_temple_near = any(
        p.get("category") in ("park", "temple") and float(p.get("distance_m") or 999.0) <= 200.0
        for p in places
    )

    veh_score = min(100.0, base_veh + conn_bonus + (8.0 if transit_near else 0.0))
    ped_score = min(
        100.0,
        base_ped
        + (14.0 if transit_near else 0.0)
        + (14.0 if market_near else 0.0)
        + (6.0 if park_or_temple_near else 0.0),
    )

    combined = round(max(0.0, min(100.0, 0.60 * veh_score + 0.40 * ped_score)), 2)
    name_part = f" '{r_name}'" if r_name else ""
    return {
        "score": combined,
        "missing": False,
        "provisional": True,
        "review_required": False,
        "data_mode": "estimated_proxy",
        "traffic_source": "osm_road_class_connectivity_proxy",
        "traffic_timestamp": None,
        "measured_vehicles_per_hour": None,
        "vehicle_exposure": round(veh_score, 1),
        "pedestrian_exposure": round(ped_score, 1),
        "road_class": r_class,
        "road_name": r_name,
        "distinct_roads_200m": distinct_roads_200m,
        "evidence": (
            f"Estimated proxy (NO verified vehicle count): {r_label}{name_part}, "
            f"{distinct_roads_200m} nearby roads (<=200m)"
            f"{', transit nearby' if transit_near else ''}"
            f"{', market footfall' if market_near else ''}. "
            f"Vehicle proxy={veh_score:.0f}/100, pedestrian proxy={ped_score:.0f}/100 → {combined:.0f}/100."
        ),
    }
