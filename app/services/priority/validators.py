"""Input & GPS coordinate validators for Go-24 Priority Scorer."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple


def validate_lat_lng(lat: Any, lng: Any) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    """Validates geographic coordinates without inventing fallback values.

    Returns (lat, lng, error_message).
    """
    if lat is None or lng is None:
        return None, None, "missing_coordinates"
    try:
        la = float(lat)
        lo = float(lng)
    except (TypeError, ValueError):
        return None, None, "non_numeric_coordinates"
    if not (math.isfinite(la) and math.isfinite(lo)):
        return None, None, "non_finite_coordinates"
    if la == 0.0 and lo == 0.0:
        return None, None, "zero_placeholder_coordinates"
    if not (-90.0 <= la <= 90.0 and -180.0 <= lo <= 180.0):
        return None, None, "out_of_range_coordinates"
    return la, lo, None


def extract_geojson_point(location: Optional[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    """Extracts (lat, lng) from either {lat, lng} or GeoJSON Point [lng, lat]."""
    if not isinstance(location, dict):
        return None, None
    if location.get("lat") is not None and location.get("lng") is not None:
        la, lo, err = validate_lat_lng(location.get("lat"), location.get("lng"))
        if not err:
            return la, lo
    coords = location.get("coordinates")
    if isinstance(coords, (list, tuple)) and len(coords) >= 2:
        # GeoJSON order is STRICTLY [longitude, latitude]
        la, lo, err = validate_lat_lng(coords[1], coords[0])
        if not err:
            return la, lo
    return None, None


def to_geojson_point(lat: float, lng: float) -> Dict[str, Any]:
    """Formats validated coordinates as GeoJSON Point strictly in [longitude, latitude] order."""
    la, lo, err = validate_lat_lng(lat, lng)
    if err or la is None or lo is None:
        raise ValueError(f"Invalid GPS coordinates: {err}")
    return {"type": "Point", "coordinates": [lo, la]}


def clamp_score(value: float) -> float:
    return round(float(max(0.0, min(100.0, value))), 2)
