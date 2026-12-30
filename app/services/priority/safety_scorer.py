"""Factor E: Category-Aware Safety & Environmental Consequences Scorer (weight 15%).

Dedicated domain logic for:
  - Road / Pothole / Crack / Surface Damage
  - Garbage / Solid Waste
  - Water Leakage / Waterlogging / Drainage
Never invents environmental consequences not supported by inputs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

ROAD_TERMS: List[Tuple[str, float, str]] = [
    ("accident", 22.0, "accident hazard"),
    ("crash", 22.0, "crash risk"),
    ("deep", 16.0, "deep depression"),
    ("dangerous", 14.0, "reported safety risk"),
    ("block", 14.0, "movement obstruction"),
    ("obstruct", 14.0, "movement obstruction"),
    ("skid", 16.0, "skidding risk"),
    ("open manhole", 30.0, "open manhole hazard"),
    ("wheel", 12.0, "vehicle damage risk"),
    ("ambulance", 16.0, "emergency vehicle access"),
    ("school", 10.0, "student safety"),
    ("hospital", 12.0, "hospital access"),
]

GARBAGE_TERMS: List[Tuple[str, float, str]] = [
    ("medical waste", 28.0, "bio-medical waste hazard"),
    ("toxic", 24.0, "hazardous/toxic waste"),
    ("drain", 20.0, "drainage blockage risk"),
    ("overflow", 16.0, "overflowing accumulation"),
    ("block", 14.0, "road/footpath obstruction"),
    ("obstruct", 14.0, "road/footpath obstruction"),
    ("foul", 10.0, "sanitation/odor nuisance"),
    ("smell", 10.0, "sanitation/odor nuisance"),
    ("rotting", 14.0, "decaying public-health hazard"),
    ("animal", 12.0, "stray/vector attraction"),
    ("market", 12.0, "food/market sanitation risk"),
    ("school", 10.0, "child health exposure"),
    ("hospital", 14.0, "healthcare sanitation risk"),
]

WATER_TERMS: List[Tuple[str, float, str]] = [
    ("continuous", 18.0, "continuous active leakage"),
    ("burst", 24.0, "main pipe burst"),
    ("slip", 18.0, "slippery road/skid hazard"),
    ("skid", 18.0, "vehicle skidding risk"),
    ("flood", 20.0, "standing water/flooding"),
    ("waterlog", 20.0, "waterlogging hazard"),
    ("stagnant", 14.0, "vector-borne disease risk"),
    ("road damage", 14.0, "pavement erosion"),
    ("block", 14.0, "access obstruction"),
    ("hospital", 16.0, "hospital access impact"),
    ("school", 12.0, "student slip/access hazard"),
    ("electric", 24.0, "water-electrical hazard"),
]


def _category_family(cat: str) -> str:
    if cat in ("pothole", "broken_road", "road_surface_damage", "road_crack", "open_manhole"):
        return "road"
    if cat in ("garbage", "garbage_dump", "solid_waste", "waste"):
        return "garbage"
    if cat in ("water_supply", "water_leakage", "waterlogging", "drainage"):
        return "water"
    return "other"


def score_safety_environmental_impact(
    *,
    category: Optional[str] = None,
    severity: Optional[str] = None,
    description: Optional[str] = None,
    traffic_exposure_score: Optional[float] = None,
    access_impact_detected: bool = False,
    direct_score: Optional[float] = None,
) -> Dict[str, Any]:
    if direct_score is not None:
        val = max(0.0, min(100.0, float(direct_score)))
        return {
            "score": round(val, 2),
            "missing": False,
            "provisional": False,
            "review_required": False,
            "category_family": _category_family((category or "").strip().lower()),
            "evidence": f"Direct safety/environmental score ({val:.0f}/100).",
        }

    cat = (category or "").strip().lower().replace(" ", "_")
    family = _category_family(cat)
    text = (description or "").strip().lower()

    if not cat and not text:
        return {
            "score": None,
            "missing": True,
            "provisional": True,
            "review_required": True,
            "category_family": "other",
            "evidence": "Insufficient category/description evidence for safety & environmental scoring.",
        }

    base_map = {
        "open_manhole": 82.0,
        "broken_road": 48.0,
        "pothole": 42.0,
        "road_surface_damage": 38.0,
        "road_crack": 22.0,
        "garbage": 36.0,
        "garbage_dump": 48.0,
        "solid_waste": 38.0,
        "water_supply": 42.0,
        "water_leakage": 44.0,
        "waterlogging": 64.0,
        "drainage": 56.0,
        "streetlight": 42.0,
    }
    score = float(base_map.get(cat, 32.0))
    reasons: List[str] = [f"{family}-risk '{cat or 'unknown'}' base={score:.0f}"]

    sev = (severity or "").strip().lower()
    if sev in ("critical",):
        score += 32.0
        reasons.append("critical severity (+32)")
    elif sev in ("high", "severe", "large"):
        score += 22.0
        reasons.append("high severity (+22)")
    elif sev in ("medium", "moderate"):
        score += 4.0
        reasons.append("moderate severity (+4)")
    elif sev in ("low", "minor", "small"):
        score -= 16.0
        reasons.append("minor severity (-16)")

    # Category-specific terms
    terms = ROAD_TERMS if family == "road" else GARBAGE_TERMS if family == "garbage" else WATER_TERMS if family == "water" else ROAD_TERMS
    matched: List[str] = []
    kw_bonus = 0.0
    for kw, bonus, label in terms:
        if kw in text:
            kw_bonus += bonus
            matched.append(label)
    if kw_bonus > 0:
        capped = min(34.0, kw_bonus)
        score += capped
        reasons.append(f"evidence ({', '.join(matched[:3])}, +{capped:.0f})")

    # Interaction effect: busy traffic amplifies road & slippery water hazards specifically
    if family in ("road", "water") and traffic_exposure_score is not None:
        if traffic_exposure_score >= 68.0 and sev not in ("low", "minor", "small"):
            score += 10.0
            reasons.append("high traffic interaction (+10)")
        elif traffic_exposure_score <= 28.0 and sev in ("low", "minor", "small"):
            score -= 6.0
            reasons.append("quiet street minor defect (-6)")

    if access_impact_detected:
        score += 10.0
        reasons.append("sensitive facility access impact (+10)")

    final = max(8.0, min(100.0, round(score, 2)))
    return {
        "score": final,
        "missing": False,
        "provisional": sev in ("", "pending", "uncertain"),
        "review_required": False,
        "category_family": family,
        "evidence": "; ".join(reasons) + f" → {final:.0f}/100.",
    }
