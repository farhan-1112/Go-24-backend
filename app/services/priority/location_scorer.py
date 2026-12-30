"""Factor C: Location Intelligence & Sensitive Facility Exposure Scorer (weight 20%).

Reuses Go-24's existing MongoDB `places` collection (2,504 verified OpenStreetMap Mysuru
records with `2dsphere` index, `osm_id`, `source: "openstreetmap"`, `license: "ODbL-1.0"`).

Key fixes over v1.0.0:
  - Excludes numbered residential grid streets ("15th Main Road", "12th Cross Road") from
    being falsely elevated to "Major Road".
  - Uses explicit access-zone attenuation (<=60m direct access, 60-150m immediate vicinity,
    150-300m nearby context, 300-500m distant context) so a school/hospital 350-450m away
    cannot inflate priority as if it blocked the entrance!
  - Classifies road importance separately for the Traffic & Road Exposure scorer.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.core.utils import haversine_distance_meters
from app.services.priority.config import (
    ACCESS_ZONE_METERS,
    HIGHWAY_CORRIDOR_KEYWORDS,
    IMMEDIATE_VICINITY_METERS,
    NEARBY_CONTEXT_METERS,
    NUMBERED_GRID_ROAD_RE,
    PEDESTRIAN_ROAD_RE,
    PRIMARY_CORRIDOR_KEYWORDS,
    PROXIMITY_BANDS_METERS,
    ROAD_CLASS_PROFILES,
    SENSITIVE_PLACE_RULES,
    SERVICE_ROAD_RE,
)
from app.services.priority.validators import extract_geojson_point, validate_lat_lng


def _band_for_distance(distance_m: float) -> str:
    for band in sorted(PROXIMITY_BANDS_METERS):
        if distance_m <= band:
            return f"<= {band}m"
    return f"> {max(PROXIMITY_BANDS_METERS)}m"


def _impact_relation(distance_m: float, access_radius_m: float) -> Tuple[str, float]:
    """Maps distance to access-impact relationship and attenuation multiplier."""
    if distance_m <= max(ACCESS_ZONE_METERS, access_radius_m):
        return "direct_access_zone", 1.00
    if distance_m <= IMMEDIATE_VICINITY_METERS:
        return "immediate_vicinity", 0.72
    if distance_m <= NEARBY_CONTEXT_METERS:
        return "nearby_context", 0.42
    return "distant_context", 0.20


def classify_road(
    name: Optional[str],
    *,
    explicit_road_class: Optional[str] = None,
    osm_priority_weight: Optional[int] = None,
) -> Tuple[str, str]:
    """Classifies a road segment honestly using OSM tag, Mysuru corridor rules, and grid regex."""
    if explicit_road_class:
        norm = str(explicit_road_class).strip().lower().replace(" ", "_")
        alias = {
            "motorway": "highway",
            "trunk": "highway",
            "motorway_link": "highway",
            "trunk_link": "highway",
            "primary_link": "primary",
            "secondary_link": "secondary",
            "tertiary_link": "tertiary",
            "living_street": "residential",
            "unclassified": "residential",
            "footway": "pedestrian",
            "path": "pedestrian",
        }
        mapped = alias.get(norm, norm)
        if mapped in ROAD_CLASS_PROFILES:
            return mapped, "explicit_osm_tag"

    raw = (name or "").strip()
    low = raw.lower()
    if not low:
        return "unknown", "missing_name"

    if PEDESTRIAN_ROAD_RE.search(low):
        return "pedestrian", "name_pattern_pedestrian"
    if NUMBERED_GRID_ROAD_RE.match(low):
        return "residential", "mysuru_numbered_grid_road"
    if SERVICE_ROAD_RE.search(low):
        return "service", "name_pattern_service"
    if any(kw in low for kw in HIGHWAY_CORRIDOR_KEYWORDS):
        return "highway", "mysuru_arterial_corridor"
    if any(kw in low for kw in PRIMARY_CORRIDOR_KEYWORDS):
        return "primary", "mysuru_primary_corridor"

    if osm_priority_weight is not None and int(osm_priority_weight) >= 70:
        return "secondary", "osm_priority_weight_70"
    if any(tok in low for tok in ("circle", "junction", "square", "market road")):
        return "secondary", "name_pattern_connector"
    if "road" in low or "street" in low:
        return "tertiary" if (osm_priority_weight or 0) >= 60 else "residential", "osm_local_road_default"
    return "residential", "default_local"


def infer_nearest_road(
    nearby_places: Optional[List[Dict[str, Any]]],
    *,
    explicit_road_class: Optional[str] = None,
    explicit_road_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Determines the governing road class around the complaint without inflating residential grid roads."""
    if explicit_road_class:
        rc, src = classify_road(explicit_road_name, explicit_road_class=explicit_road_class)
        label = ROAD_CLASS_PROFILES.get(rc, ROAD_CLASS_PROFILES["unknown"])[0]
        return {
            "name": explicit_road_name,
            "road_class": rc,
            "road_class_label": label,
            "distance_m": 0.0,
            "classification_source": src,
        }

    roads = [p for p in (nearby_places or []) if p.get("category") == "road"]
    if not roads:
        return {
            "name": None,
            "road_class": "unknown",
            "road_class_label": "Unknown Road Class",
            "distance_m": None,
            "classification_source": "no_osm_road_in_cache",
        }

    roads_sorted = sorted(roads, key=lambda r: float(r.get("distance_m") or 999.0))
    nearest = roads_sorted[0]
    rc = nearest.get("road_class") or classify_road(
        nearest.get("name"), osm_priority_weight=nearest.get("osm_priority_weight")
    )[0]
    src = nearest.get("road_class_source") or "nearest_osm_road"
    label = ROAD_CLASS_PROFILES.get(rc, ROAD_CLASS_PROFILES["unknown"])[0]
    return {
        "name": nearest.get("name"),
        "road_class": rc,
        "road_class_label": label,
        "distance_m": nearest.get("distance_m"),
        "classification_source": src,
    }


async def find_nearby_sensitive_locations(
    db: Any,
    lat: float,
    lng: float,
    max_radius_m: int = 500,
    limit: int = 20,
) -> List[Dict[str, Any]]:
    """Queries existing OSM-derived `places` collection via MongoDB 2dsphere `$nearSphere`."""
    la, lo, err = validate_lat_lng(lat, lng)
    if err or la is None or lo is None or db is None:
        return []

    places_col = db["places"]
    docs: List[Dict[str, Any]] = []
    try:
        query = {
            "location": {
                "$nearSphere": {
                    "$geometry": {"type": "Point", "coordinates": [lo, la]},
                    "$maxDistance": int(max_radius_m),
                }
            }
        }
        docs = await places_col.find(query).limit(limit * 3).to_list(length=limit * 3)
    except Exception:
        docs = await places_col.find({}).limit(300).to_list(length=300)

    now_iso = datetime.now(timezone.utc).isoformat()
    results: List[Dict[str, Any]] = []
    for doc in docs:
        p_lat, p_lng = extract_geojson_point(doc.get("location"))
        if p_lat is None or p_lng is None:
            continue
        dist_m = float(haversine_distance_meters((la, lo), (p_lat, p_lng)))
        if dist_m > max_radius_m:
            continue
        p_type = str(doc.get("type") or "road").lower()
        name = str(doc.get("name") or "").strip()
        if not name:
            continue

        label, base_score, access_radius = SENSITIVE_PLACE_RULES.get(p_type, ("Public Place", 50, 60))
        osm_pw = doc.get("priority_weight")
        r_class = None
        r_class_src = None
        if p_type == "road":
            r_class, r_class_src = classify_road(name, osm_priority_weight=osm_pw)
            label = ROAD_CLASS_PROFILES.get(r_class, ROAD_CLASS_PROFILES["unknown"])[0]
            base_score = int(round(ROAD_CLASS_PROFILES.get(r_class, ROAD_CLASS_PROFILES["unknown"])[1]))

        relation, _ = _impact_relation(dist_m, access_radius)
        results.append(
            {
                "name": name,
                "name_kn": doc.get("name_kn") or "",
                "category": p_type,
                "category_label": label,
                "distance_m": round(dist_m, 1),
                "proximity_band": _band_for_distance(dist_m),
                "within_access_zone": relation == "direct_access_zone",
                "impact_relation": relation,
                "base_sensitivity": base_score,
                "road_class": r_class,
                "road_class_source": r_class_src,
                "osm_priority_weight": osm_pw,
                "lat": p_lat,
                "lng": p_lng,
                "osm_id": doc.get("osm_id"),
                "osm_key": doc.get("osm_key"),
                "source": doc.get("source") or "openstreetmap",
                "license": doc.get("license") or "ODbL-1.0",
                "verified": True,
                "looked_up_at": now_iso,
            }
        )

    results.sort(key=lambda x: (x["distance_m"], -x["base_sensitivity"]))
    return results[:limit]


SENSITIVE_FACILITY_TYPES = {
    "hospital", "clinic", "school", "college", "university",
    "railway_station", "bus_stop", "market", "government_office",
    "temple", "park", "landmark",
}


def score_sensitive_facility_exposure(
    *,
    nearby_places: Optional[List[Dict[str, Any]]] = None,
    has_valid_gps: bool = True,
    description: Optional[str] = None,
    direct_score: Optional[float] = None,
) -> Dict[str, Any]:
    """Scores sensitive facility exposure [0, 100] based on access-zone impact, NOT flat proximity."""
    if direct_score is not None:
        val = max(0.0, min(100.0, float(direct_score)))
        return {
            "score": round(val, 2),
            "missing": False,
            "provisional": False,
            "review_required": False,
            "access_impact_detected": val >= 70.0,
            "evidence": f"Direct sensitive facility exposure score ({val:.0f}/100).",
            "nearby_summary": (nearby_places or [])[:6],
        }

    if not has_valid_gps:
        return {
            "score": None,
            "missing": True,
            "provisional": True,
            "review_required": True,
            "access_impact_detected": False,
            "evidence": "Complaint GPS coordinates missing/invalid — sensitive facility exposure unknown.",
            "nearby_summary": [],
        }

    facilities = [p for p in (nearby_places or []) if p.get("category") in SENSITIVE_FACILITY_TYPES]
    if not facilities:
        return {
            "score": 15.0,
            "missing": False,
            "provisional": True,
            "review_required": False,
            "access_impact_detected": False,
            "evidence": "No sensitive OSM facilities found within 500m (absence in OSM does not guarantee zero facilities; baseline 15/100).",
            "nearby_summary": [],
        }

    desc_low = (description or "").lower()
    access_words = ("gate", "entrance", "access", "block", "outside school", "outside hospital", "ambulance", "crossing")
    explicit_access_mention = any(w in desc_low for w in access_words)

    best_score = 15.0
    driver: Optional[Dict[str, Any]] = None
    driver_relation = "distant_context"
    access_impact = False

    for place in facilities:
        cat = str(place.get("category") or "")
        label, rule_base, rule_access_r = SENSITIVE_PLACE_RULES.get(cat, ("Public Place", 50, 60))
        base = float(place.get("base_sensitivity") or rule_base)
        d = float(place.get("distance_m") or 500.0)
        relation, mult = _impact_relation(d, rule_access_r)

        # If citizen explicitly reports blocking/obstructing a nearby facility's access within 150m, elevate cautiously
        if relation == "immediate_vicinity" and explicit_access_mention and cat in ("school", "college", "hospital", "clinic"):
            mult = max(mult, 0.90)
            relation = "access_route_mentioned"

        eff = max(15.0, min(100.0, base * mult))
        if eff > best_score:
            best_score = eff
            driver = place
            driver_relation = relation
            access_impact = relation in ("direct_access_zone", "access_route_mentioned")

    if driver is None:
        return {
            "score": 15.0,
            "missing": False,
            "provisional": False,
            "review_required": False,
            "access_impact_detected": False,
            "evidence": "No significant facility exposure within 500m (15/100).",
            "nearby_summary": facilities[:6],
        }

    relation_label = driver_relation.replace("_", " ")
    note = (
        f"{driver.get('category_label') or driver.get('category')} '{driver.get('name')}' "
        f"at {driver.get('distance_m')}m ({relation_label}). "
        f"{'Access-zone safety impact detected.' if access_impact else 'Proximity context only — does NOT automatically trigger HIGH.'}"
    )
    return {
        "score": round(best_score, 2),
        "missing": False,
        "provisional": False,
        "review_required": False,
        "access_impact_detected": access_impact,
        "evidence": note,
        "nearby_summary": facilities[:6],
    }


# Backwards-compatible alias
score_location_sensitivity = score_sensitive_facility_exposure
