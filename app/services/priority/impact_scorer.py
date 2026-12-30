"""Factor D: Residential & Public Population Exposure Scorer (weight 15%).

Strict honesty rules:
  - Uses `verified_affected_population` when explicitly supplied.
  - NEVER invents population counts.
  - Otherwise blends verified unique reporting citizens (NOT raw duplicate count!) with
    transparent OSM residential/public land-use indicators clearly labelled as a proxy.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def score_residential_population_exposure(
    *,
    unique_reporting_citizens: Optional[int] = None,
    verified_affected_population: Optional[int] = None,
    nearby_places: Optional[List[Dict[str, Any]]] = None,
    has_valid_gps: bool = True,
    direct_score: Optional[float] = None,
) -> Dict[str, Any]:
    if direct_score is not None:
        val = max(0.0, min(100.0, float(direct_score)))
        return {
            "score": round(val, 2),
            "missing": False,
            "provisional": False,
            "review_required": False,
            "data_mode": "direct_override",
            "evidence": f"Direct residential/public exposure score ({val:.0f}/100).",
        }

    # Tier 1: Explicitly verified affected population count
    if verified_affected_population is not None:
        n = max(0, int(verified_affected_population))
        if n <= 5:
            score, band = 20.0, "1–5"
        elif n <= 20:
            score, band = 42.0, "6–20"
        elif n <= 50:
            score, band = 68.0, "21–50"
        elif n <= 150:
            score, band = 86.0, "51–150"
        else:
            score, band = 98.0, ">150"
        return {
            "score": score,
            "missing": False,
            "provisional": False,
            "review_required": False,
            "data_mode": "verified_population",
            "evidence": f"{n} verified affected residents/people (band {band} → {score:.0f}/100).",
        }

    # Missing GPS AND no citizen count -> unknown
    if not has_valid_gps and (unique_reporting_citizens is None or int(unique_reporting_citizens) <= 0):
        return {
            "score": None,
            "missing": True,
            "provisional": True,
            "review_required": True,
            "data_mode": "unknown",
            "evidence": "Residential/public exposure unknown (missing GPS and verified count; never invented).",
        }

    places = nearby_places or []
    # Transparent OSM context proxy (NO invented headcounts!)
    res_roads_200 = sum(
        1 for p in places
        if p.get("category") == "road" and p.get("road_class") == "residential" and float(p.get("distance_m") or 999.0) <= 200.0
    )
    has_locality = any(p.get("category") == "locality" and float(p.get("distance_m") or 999.0) <= 350.0 for p in places)
    public_gatherings_300 = sum(
        1 for p in places
        if p.get("category") in ("market", "bus_stop", "railway_station", "temple", "park", "school", "college", "hospital")
        and float(p.get("distance_m") or 999.0) <= 300.0
    )

    if not has_valid_gps:
        osm_proxy = 30.0
        ctx_desc = "no GPS (OSM context unavailable)"
    else:
        osm_proxy = 18.0
        if has_locality:
            osm_proxy += 12.0
        osm_proxy += min(24.0, res_roads_200 * 6.0)
        osm_proxy += min(32.0, public_gatherings_300 * 8.0)
        osm_proxy = min(88.0, osm_proxy)
        ctx_desc = (
            f"OSM proxy: {res_roads_200} residential streets (<=200m), "
            f"{public_gatherings_300} public/gathering sites (<=300m)"
            f"{', within mapped locality' if has_locality else ''}"
        )

    # Corroborated unique reporting citizens (excludes same-citizen duplicates!)
    n_cit = max(0, int(unique_reporting_citizens or 0))
    if n_cit <= 1:
        cit_score = 18.0
    elif n_cit <= 5:
        cit_score = 38.0
    elif n_cit <= 15:
        cit_score = 62.0
    elif n_cit <= 30:
        cit_score = 80.0
    else:
        cit_score = 96.0

    # Blend 65% area context proxy + 35% unique reporters so a single citizen reporting
    # a busy market dump isn't crushed down to 20/100!
    combined = round(max(0.0, min(100.0, 0.65 * osm_proxy + 0.35 * cit_score)), 2)
    return {
        "score": combined,
        "missing": False,
        "provisional": True,
        "review_required": False,
        "data_mode": "proxy_osm_context",
        "evidence": (
            f"Estimated exposure proxy (NO invented population count): {ctx_desc}; "
            f"{n_cit} unique reporter(s) → {combined:.0f}/100."
        ),
    }


# Backwards-compatible alias
score_citizens_affected = score_residential_population_exposure
