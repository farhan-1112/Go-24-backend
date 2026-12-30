"""GPS proximity, category compatibility & combined duplicate scoring engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from app.core.utils import haversine_distance_meters
from app.services.clustering.embeddings import CivicTextSimilarityEngine, cosine_similarity

# Category compatibility matrix (symmetric lookup)
CATEGORY_COMPATIBILITY: Dict[Tuple[str, str], float] = {
    ("pothole", "pothole"): 1.0,
    ("broken_road", "broken_road"): 1.0,
    ("road_crack", "road_crack"): 1.0,
    ("pothole", "broken_road"): 0.85,
    ("pothole", "road_crack"): 0.75,
    ("broken_road", "road_crack"): 0.80,
    ("garbage", "garbage"): 1.0,
    ("garbage", "garbage_accumulation"): 1.0,
    ("garbage", "solid_waste"): 1.0,
    ("water_supply", "water_supply"): 1.0,
    ("water_supply", "water_leakage"): 0.95,
    ("streetlight", "streetlight"): 1.0,
    ("drainage", "drainage"): 1.0,
    ("open_manhole", "drainage"): 0.80,
    ("waterlogging", "drainage"): 0.80,
}


@dataclass
class DuplicateScoringConfig:
    """Configurable experimental weights & guard thresholds (calibrate on labelled pairs)."""

    max_radius_meters: float = 20.0
    gps_decay_meters: float = 12.0
    weight_image: float = 0.40
    weight_gps: float = 0.30
    weight_text: float = 0.20
    weight_category: float = 0.10
    high_confidence_threshold: float = 0.76
    possible_match_threshold: float = 0.52
    # Hard safety guards preventing false merges (calibrated on real Go-24 dataset pairs:
    # same pothole varied crops/lighting: min=0.890, med=0.949;
    # distinct potholes: med=0.627, p95=0.746 — 0.58 allowed 55/66 false passes!)
    min_image_for_auto_merge: float = 0.78
    min_text_or_strong_image: float = 0.30
    max_gps_for_auto_merge: float = 20.0


def category_compatibility_score(cat_a: Optional[str], cat_b: Optional[str]) -> float:
    a = (cat_a or "other").strip().lower()
    b = (cat_b or "other").strip().lower()
    if a == b:
        return 1.0 if a != "other" else 0.4
    if (a, b) in CATEGORY_COMPATIBILITY:
        return CATEGORY_COMPATIBILITY[(a, b)]
    if (b, a) in CATEGORY_COMPATIBILITY:
        return CATEGORY_COMPATIBILITY[(b, a)]
    # Clearly incompatible civic categories (e.g. pothole vs garbage, water vs road)
    return 0.0


def gps_proximity_score(distance_m: float, decay_m: float = 12.0, max_radius_m: float = 20.0) -> float:
    """Converts Haversine distance in metres to a bounded [0, 1] proximity score."""
    if distance_m <= 0.0:
        return 1.0
    if distance_m > max_radius_m * 2.5:
        return 0.0
    score = math.exp(-distance_m / max(1.0, decay_m))
    if distance_m > max_radius_m:
        score *= 0.35
    return round(float(max(0.0, min(1.0, score))), 4)


def compute_pair_similarity(
    *,
    complaint_a: Dict[str, Any],
    complaint_b: Dict[str, Any],
    text_engine: CivicTextSimilarityEngine,
    config: Optional[DuplicateScoringConfig] = None,
) -> Dict[str, Any]:
    """Scores whether two complaints refer to the same physical civic issue with hard guards."""
    cfg = config or DuplicateScoringConfig()

    # 1. Category compatibility
    cat_score = category_compatibility_score(complaint_a.get("category"), complaint_b.get("category"))
    if cat_score == 0.0:
        return {
            "combined_score": 0.0,
            "decision": "different_issue",
            "reason": "incompatible_categories",
            "distance_m": None,
            "gps_score": 0.0,
            "image_similarity": 0.0,
            "text_similarity": 0.0,
            "category_compatibility": 0.0,
        }

    # 2. GPS distance (expects lat/lng or GeoJSON [lng, lat])
    def _lat_lng(c: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
        loc = c.get("location") or {}
        if loc.get("lat") is not None and loc.get("lng") is not None:
            return float(loc["lat"]), float(loc["lng"])
        coords = loc.get("coordinates")
        if isinstance(coords, (list, tuple)) and len(coords) >= 2:
            return float(coords[1]), float(coords[0])
        return None, None

    lat1, lng1 = _lat_lng(complaint_a)
    lat2, lng2 = _lat_lng(complaint_b)
    if lat1 is None or lng1 is None or lat2 is None or lng2 is None:
        return {
            "combined_score": 0.0,
            "decision": "different_issue",
            "reason": "missing_gps",
            "distance_m": None,
            "gps_score": 0.0,
            "image_similarity": 0.0,
            "text_similarity": 0.0,
            "category_compatibility": cat_score,
        }

    dist_m = float(haversine_distance_meters((lat1, lng1), (lat2, lng2)))
    g_score = gps_proximity_score(dist_m, decay_m=cfg.gps_decay_meters, max_radius_m=cfg.max_radius_meters)

    # 3. Image similarity (cosine over normalized MobileNetV2-12 embeddings; compares multiple if present)
    img_embs_a: List[List[float]] = complaint_a.get("image_embeddings") or []
    img_embs_b: List[List[float]] = complaint_b.get("image_embeddings") or []
    img_available = bool(img_embs_a and img_embs_b)
    if img_available:
        img_score = max(cosine_similarity(ea, eb) for ea in img_embs_a for eb in img_embs_b)
    else:
        img_score = 0.0

    # 4. Semantic description similarity
    txt_score = text_engine.similarity(
        complaint_a.get("description") or "",
        complaint_b.get("description") or "",
        complaint_a.get("text_embedding"),
        complaint_b.get("text_embedding"),
    )

    # Weighted sum (re-normalizes gracefully if image embeddings temporarily missing,
    # while prohibiting auto-merge without image evidence!)
    if img_available:
        combined = (
            cfg.weight_image * img_score
            + cfg.weight_gps * g_score
            + cfg.weight_text * txt_score
            + cfg.weight_category * cat_score
        )
    else:
        denom = cfg.weight_gps + cfg.weight_text + cfg.weight_category
        combined = (
            cfg.weight_gps * g_score
            + cfg.weight_text * txt_score
            + cfg.weight_category * cat_score
        ) / max(1e-6, denom)
        combined = min(combined, cfg.high_confidence_threshold - 0.01)

    combined = round(float(max(0.0, min(1.0, combined))), 4)

    # Hard anti-false-merge rules
    if dist_m > cfg.max_gps_for_auto_merge:
        decision = "possible_match" if combined >= cfg.possible_match_threshold and dist_m <= cfg.max_radius_meters * 2.0 else "different_issue"
        reason = "outside_auto_merge_radius"
    elif not img_available:
        decision = "possible_match" if combined >= cfg.possible_match_threshold else "different_issue"
        reason = "missing_image_embedding_requires_review"
    elif img_score < cfg.min_image_for_auto_merge:
        # Never auto-merge solely on GPS/landmark text when MobileNetV2 visual match is below calibrated threshold
        decision = "possible_match" if combined >= cfg.possible_match_threshold else "different_issue"
        reason = "gps_alone_insufficient_weak_image_match"
    elif combined >= cfg.high_confidence_threshold and (txt_score >= cfg.min_text_or_strong_image or img_score >= 0.85):
        decision = "high_confidence_match"
        reason = "strong_multi_signal_match"
    elif combined >= cfg.possible_match_threshold:
        decision = "possible_match"
        reason = "moderate_similarity_requires_officer_review"
    else:
        decision = "different_issue"
        reason = "below_similarity_threshold"

    return {
        "combined_score": combined,
        "decision": decision,
        "reason": reason,
        "distance_m": round(dist_m, 2),
        "gps_score": g_score,
        "image_similarity": round(float(img_score), 4),
        "text_similarity": round(float(txt_score), 4),
        "category_compatibility": round(float(cat_score), 4),
    }
