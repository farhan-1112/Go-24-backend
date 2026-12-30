"""Configurable weights, thresholds, road classes & proximity zones for Go-24 Priority Risk Engine v2.0.0."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

ALGORITHM_VERSION = "2.0.0"

# Proposed starting weights (validate & calibrate on human-reviewed labels). MUST sum to 100.
PRIORITY_WEIGHTS: Dict[str, int] = {
    "severity": 25,
    "traffic_road_exposure": 20,
    "sensitive_facility_exposure": 20,
    "residential_population_exposure": 15,
    "safety_environmental_impact": 15,
    "unresolved_duration": 5,
}

# Strictly THREE operational risk levels (provisional thresholds pending independent review labels)
PRIORITY_THRESHOLDS: List[Tuple[float, float, str]] = [
    (70.0, 100.0, "HIGH"),
    (35.0, 69.9999, "MEDIUM"),
    (0.0, 34.9999, "LOW"),
]

# UI / Leaflet marker colors (green=LOW, yellow=MEDIUM, red=HIGH)
PRIORITY_COLORS: Dict[str, str] = {
    "LOW": "#16a34a",     # Green
    "MEDIUM": "#eab308",  # Yellow / Amber
    "HIGH": "#dc2626",    # Red
}

# Proximity zones around a complaint GPS point (in metres)
ACCESS_ZONE_METERS = 60.0       # Direct entrance / access road impact zone
IMMEDIATE_VICINITY_METERS = 150.0
NEARBY_CONTEXT_METERS = 300.0
MAX_CONTEXT_METERS = 500.0
PROXIMITY_BANDS_METERS: List[int] = [100, 250, 500]

# OSM `places` type -> (label, base risk if in direct access zone, direct-impact radius m)
SENSITIVE_PLACE_RULES: Dict[str, Tuple[str, int, int]] = {
    "hospital": ("Hospital / Emergency Healthcare", 95, 80),
    "clinic": ("Clinic / Healthcare", 85, 65),
    "school": ("School", 90, 75),
    "college": ("College", 85, 75),
    "university": ("University Campus", 85, 90),
    "railway_station": ("Railway Station", 90, 120),
    "bus_stop": ("Bus Stop / Transit", 78, 60),
    "market": ("Public Market / Shopping", 82, 80),
    "government_office": ("Government Office", 72, 60),
    "temple": ("Place of Worship", 65, 60),
    "park": ("Public Park", 58, 60),
    "landmark": ("Public Landmark / Junction", 70, 60),
    "road": ("Road Segment", 50, 50),
    "locality": ("Residential Locality", 40, 300),
}

# Road classification -> (label, base vehicle exposure 0-100, base pedestrian exposure 0-100)
ROAD_CLASS_PROFILES: Dict[str, Tuple[str, float, float]] = {
    "highway": ("Highway / Arterial Corridor", 92.0, 45.0),
    "primary": ("Primary Arterial Road", 82.0, 68.0),
    "secondary": ("Secondary Connecting Road", 66.0, 62.0),
    "tertiary": ("Tertiary / Local Connector", 48.0, 50.0),
    "major_connecting": ("Major Connecting Road", 74.0, 64.0),
    "residential": ("Residential / Local Street", 24.0, 36.0),
    "service": ("Service / Lane", 18.0, 28.0),
    "pedestrian": ("Pedestrian Path / Footway", 10.0, 62.0),
    "unknown": ("Unknown Road Class", 0.0, 0.0),
}

# Mysuru-specific arterial corridors (NEVER matches numbered grid roads like "15th Main Road"!)
HIGHWAY_CORRIDOR_KEYWORDS: Tuple[str, ...] = (
    "outer ring",
    "ring road",
    "highway",
    "nh-",
    "nh ",
    "sh-",
    "mysuru-bengaluru",
    "bengaluru-mysuru",
    "bangalore nilgiri",
)

PRIMARY_CORRIDOR_KEYWORDS: Tuple[str, ...] = (
    "hunsur road",
    "bannur road",
    "nanjangud road",
    "krishnaraja sagara road",
    "krishnaraja boulevard",
    "sayyaji rao",
    "jlb road",
    "jhansi lakshmi",
    "ashoka road",
    "irwin road",
    "albert victor",
    "devaraja urs",
    "narayana shastri",
    "sri harsha road",
    "nilgiri road",
    "bogadi road",
    "hebbal main",
    "metagalli",
    "krs road",
)

# Matches numbered residential grid streets in Mysuru ("1st Main Road", "15th Main Road", "12th Cross Road")
NUMBERED_GRID_ROAD_RE = re.compile(
    r"^\s*\d+(st|nd|rd|th)\s+(main|cross|stage|block|phase|lane|avenue)\b",
    re.IGNORECASE,
)

# Explicit lane / alley / service indicators
SERVICE_ROAD_RE = re.compile(r"\b(service|lane|alley|galli|by[- ]?lane|passage|court|dead[- ]?end)\b", re.IGNORECASE)
PEDESTRIAN_ROAD_RE = re.compile(r"\b(footpath|footway|pedestrian|walkway|promenade|path)\b", re.IGNORECASE)

assert sum(PRIORITY_WEIGHTS.values()) == 100, "PRIORITY_WEIGHTS must sum to 100"
