"""Comprehensive automated tests for Go-24 Location-Aware Priority Risk Engine v2.0.0."""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import pytest

from app.core.errors import AppException
from app.services.priority.config import PRIORITY_WEIGHTS
from app.services.priority.duration_scorer import score_unresolved_duration
from app.services.priority.impact_scorer import score_residential_population_exposure
from app.services.priority.location_scorer import (
    classify_road,
    find_nearby_sensitive_locations,
    score_sensitive_facility_exposure,
)
from app.services.priority.priority_service import PriorityService
from app.services.priority.safety_scorer import score_safety_environmental_impact
from app.services.priority.scoring_engine import calculate_priority_score, score_to_level
from app.services.priority.severity_scorer import score_severity
from app.services.priority.traffic_scorer import score_traffic_road_exposure
from app.services.priority.validators import (
    extract_geojson_point,
    to_geojson_point,
    validate_lat_lng,
)


class _FakeCursor:
    def __init__(self, docs: List[Dict[str, Any]]):
        self._docs = docs

    def sort(self, key: str, direction: int):
        self._docs = sorted(self._docs, key=lambda d: str(d.get(key) or ""), reverse=(direction < 0))
        return self

    def limit(self, n: int):
        self._docs = self._docs[:n]
        return self

    async def to_list(self, length: int = 100):
        return [copy.deepcopy(d) for d in self._docs[:length]]


def _apply_dot(doc: Dict[str, Any], key: str, val: Any) -> None:
    parts = key.split(".")
    cur = doc
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = copy.deepcopy(val)


def _match(doc: Dict[str, Any], query: Dict[str, Any]) -> bool:
    for k, v in query.items():
        if k == "location" and isinstance(v, dict) and ("$nearSphere" in v or "$geoWithin" in v):
            continue
        cur = doc.get(k)
        if isinstance(v, dict):
            if "$in" in v and cur not in v["$in"]:
                return False
            if "$nin" in v and cur in v["$nin"]:
                return False
        elif cur != v:
            return False
    return True


class _FakeCol:
    def __init__(self):
        self.docs: List[Dict[str, Any]] = []

    async def insert_one(self, doc: Dict[str, Any]):
        self.docs.append(copy.deepcopy(doc))

    async def find_one(self, query: Dict[str, Any]):
        for d in self.docs:
            if _match(d, query):
                return copy.deepcopy(d)
        return None

    def find(self, query: Dict[str, Any], projection: Any = None):
        return _FakeCursor([d for d in self.docs if _match(d, query)])

    async def update_one(self, query: Dict[str, Any], update: Dict[str, Any], upsert: bool = False):
        for d in self.docs:
            if _match(d, query):
                for k, v in (update.get("$set") or {}).items():
                    _apply_dot(d, k, v)
                return
        if upsert:
            nd = copy.deepcopy(query)
            for k, v in (update.get("$set") or {}).items():
                _apply_dot(nd, k, v)
            self.docs.append(nd)


class _FakeDB:
    def __init__(self):
        self.cols: Dict[str, _FakeCol] = {}

    def __getitem__(self, name: str) -> _FakeCol:
        return self.cols.setdefault(name, _FakeCol())


def test_weights_sum_to_100_and_three_levels_only():
    assert sum(PRIORITY_WEIGHTS.values()) == 100
    assert score_to_level(0) == "LOW"
    assert score_to_level(34.9) == "LOW"
    assert score_to_level(35.0) == "MEDIUM"
    assert score_to_level(69.9) == "MEDIUM"
    assert score_to_level(70.0) == "HIGH"
    assert score_to_level(100.0) == "HIGH"


def test_road_classification_does_not_inflate_numbered_grid_roads():
    assert classify_road("15th Main Road", osm_priority_weight=70)[0] == "residential"
    assert classify_road("1st Main Road", osm_priority_weight=70)[0] == "residential"
    assert classify_road("12th Cross Road", osm_priority_weight=55)[0] == "residential"
    assert classify_road("Outer Ring Road", osm_priority_weight=70)[0] == "highway"
    assert classify_road("Hunsur Road", osm_priority_weight=70)[0] == "primary"
    assert classify_road("Ashoka Road", osm_priority_weight=70)[0] == "primary"
    assert classify_road("Temple Service Lane", osm_priority_weight=55)[0] == "service"
    assert classify_road("Kuvempunagar Walkway", osm_priority_weight=55)[0] == "pedestrian"


def test_traffic_hierarchy_measured_vs_proxy_vs_unknown():
    # Tier 1: Verified measured count
    t1 = score_traffic_road_exposure(
        road_info={"road_class": "primary", "name": "Hunsur Road"},
        verified_traffic={"vehicles_per_hour": 1450, "source": "MCC_survey", "measured_at": "2026-11-01", "period": "08:00-10:00"},
    )
    assert t1["data_mode"] == "measured_verified"
    assert t1["measured_vehicles_per_hour"] == 1450.0
    assert t1["provisional"] is False

    # Tier 3: Proxy NEVER fabricates a vehicle count
    t3 = score_traffic_road_exposure(
        road_info={"road_class": "primary", "name": "Hunsur Road"},
        nearby_places=[{"category": "road", "name": "Hunsur Road", "distance_m": 20.0}, {"category": "bus_stop", "name": "Stop", "distance_m": 80.0}],
    )
    assert t3["data_mode"] == "estimated_proxy"
    assert t3["measured_vehicles_per_hour"] is None
    assert t3["provisional"] is True

    # Tier 4: Missing GPS -> unknown, NOT zero
    t4 = score_traffic_road_exposure(has_valid_gps=False)
    assert t4["data_mode"] == "unknown"
    assert t4["missing"] is True
    assert t4["score"] is None


def test_fifteen_real_world_scenarios_ordering_and_safeguards():
    now = datetime.now(timezone.utc)
    res_road = [{"category": "road", "name": "12th Cross Road", "road_class": "residential", "distance_m": 15.0}]
    main_road = [{"category": "road", "name": "Hunsur Road", "road_class": "primary", "distance_m": 15.0}, {"category": "bus_stop", "name": "Bus Stop", "distance_m": 90.0, "base_sensitivity": 78}]
    school_access = main_road + [{"category": "school", "category_label": "School", "name": "NPS School", "distance_m": 20.0, "base_sensitivity": 90}]
    school_far = res_road + [{"category": "school", "category_label": "School", "name": "Far School", "distance_m": 420.0, "base_sensitivity": 90}]
    hosp_access = main_road + [{"category": "hospital", "category_label": "Hospital", "name": "KR Hospital", "distance_m": 25.0, "base_sensitivity": 95}]
    market_busy = main_road + [{"category": "market", "category_label": "Public Market", "name": "Devaraja Market", "distance_m": 20.0, "base_sensitivity": 82}]

    s1 = calculate_priority_score(severity="low", category="pothole", description="Small pothole on lane", nearby_places=res_road, created_at=now, unique_reporting_citizens=1, now=now)
    s2 = calculate_priority_score(severity="low", category="pothole", description="Small pothole on main road", nearby_places=main_road, created_at=now, unique_reporting_citizens=1, now=now)
    s3 = calculate_priority_score(severity="high", category="pothole", description="Deep dangerous pothole risking accidents", nearby_places=main_road, verified_traffic={"vehicles_per_hour": 1500, "source": "verified"}, created_at=now - timedelta(days=5), unique_reporting_citizens=12, now=now)
    s4 = calculate_priority_score(severity="high", category="pothole", description="Deep dangerous pothole blocking school gate", nearby_places=school_access, created_at=now - timedelta(days=2), unique_reporting_citizens=6, now=now)
    s5 = calculate_priority_score(severity="high", category="pothole", description="Dangerous pothole blocking hospital ambulance entrance", nearby_places=hosp_access, created_at=now - timedelta(days=2), unique_reporting_citizens=5, now=now)
    s6 = calculate_priority_score(severity="low", category="garbage", description="Minor litter in empty corner", nearby_places=[], created_at=now, unique_reporting_citizens=1, now=now)
    s7 = calculate_priority_score(severity="high", category="garbage", description="Large rotting garbage pile overflowing in busy market blocking footpath", nearby_places=market_busy, created_at=now - timedelta(days=4), unique_reporting_citizens=10, now=now)
    s10 = calculate_priority_score(severity="high", category="water_leakage", description="Continuous water burst causing slippery road and skid risk", nearby_places=main_road, created_at=now - timedelta(days=2), unique_reporting_citizens=5, now=now)
    s12 = calculate_priority_score(severity="low", category="garbage", description="Small garbage bag behind boundary wall", nearby_places=school_far, created_at=now, unique_reporting_citizens=1, now=now)
    s14 = calculate_priority_score(severity="medium", category="pothole", description="No GPS report", has_valid_gps=False, created_at=now, unique_reporting_citizens=1, now=now)
    s15 = calculate_priority_score(severity="pending", category="pothole", description="Uncertain photo", nearby_places=main_road, created_at=now, unique_reporting_citizens=1, now=now)

    assert s1["level"] == "LOW"
    assert s2["score"] > s1["score"]
    assert s3["level"] == "HIGH" and s4["level"] == "HIGH" and s5["level"] == "HIGH"
    assert s6["level"] == "LOW"
    assert s7["level"] == "HIGH" and s7["score"] > s6["score"]
    assert s10["score"] > s1["score"]
    assert s12["level"] != "HIGH"  # distant school 420m away does NOT force HIGH!
    assert s14["provisional"] is True and "traffic_road_exposure" in s14["missing_factors"] and "sensitive_facility_exposure" in s14["missing_factors"]
    assert s15["provisional"] is True and s15["review_required"] is True and "severity" in s15["missing_factors"]
    # Determinism check
    s1_repeat = calculate_priority_score(severity="low", category="pothole", description="Small pothole on lane", nearby_places=res_road, created_at=now, unique_reporting_citizens=1, now=now)
    assert s1_repeat["score"] == s1["score"] and s1_repeat["level"] == s1["level"]


def test_category_aware_safety_and_individual_scorers():
    assert score_severity(severity="low")["score"] == 20.0
    assert score_severity(severity="high")["score"] == 80.0
    assert score_severity(severity="pending")["missing"] is True

    # Garbage blocking drain > plain garbage
    g_plain = score_safety_environmental_impact(category="garbage", severity="medium", description="small bag")
    g_drain = score_safety_environmental_impact(category="garbage", severity="medium", description="overflowing waste blocking drain")
    assert g_drain["score"] > g_plain["score"]

    # Water continuous slip risk > minor leak
    w_minor = score_safety_environmental_impact(category="water_leakage", severity="low", description="minor drip")
    w_slip = score_safety_environmental_impact(category="water_leakage", severity="high", description="continuous burst slippery skid hazard")
    assert w_slip["score"] > w_minor["score"]

    # Verified affected population vs proxy
    pop_v = score_residential_population_exposure(verified_affected_population=120)
    assert pop_v["data_mode"] == "verified_population" and pop_v["score"] == 86.0

    # Resolved stops escalation
    now = datetime.now(timezone.utc)
    res_dur = score_unresolved_duration(created_at=now - timedelta(days=25), status="resolved", resolved_at=now - timedelta(days=23))
    assert res_dur["score"] == 0.0 and res_dur["escalating"] is False


def test_gps_validation_and_geojson_order():
    pt = to_geojson_point(12.305656, 76.65712)
    assert pt == {"type": "Point", "coordinates": [76.65712, 12.305656]}
    lat, lng = extract_geojson_point(pt)
    assert abs(lat - 12.305656) < 1e-6 and abs(lng - 76.65712) < 1e-6
    assert validate_lat_lng(0.0, 0.0)[2] == "zero_placeholder_coordinates"
    assert validate_lat_lng(None, 76.6)[2] == "missing_coordinates"
    assert validate_lat_lng(100.0, 76.6)[2] == "out_of_range_coordinates"
    loc_missing = score_sensitive_facility_exposure(has_valid_gps=False)
    assert loc_missing["missing"] is True and loc_missing["score"] is None


async def test_service_osm_lookup_override_audit_and_deduplication():
    db = _FakeDB()
    now = datetime.now(timezone.utc)
    db["places"].docs = [
        {"osm_key": "node/1", "osm_id": 1, "name": "St. Joseph School", "name_kn": "", "type": "school", "source": "openstreetmap", "license": "ODbL-1.0", "location": {"type": "Point", "coordinates": [76.6501, 12.3001]}},
        {"osm_key": "way/2", "osm_id": 2, "name": "Hunsur Road", "name_kn": "", "type": "road", "priority_weight": 70, "source": "openstreetmap", "license": "ODbL-1.0", "location": {"type": "Point", "coordinates": [76.6500, 12.30005]}},
    ]
    db["master_complaints"].docs = [
        {"master_complaint_id": "GO24-MASTER-0001", "total_report_count": 8, "unique_reporting_citizen_count": 6},
    ]
    db["complaints"].docs = [
        {
            "tracking_id": "GO24-T1", "citizen_id": "C1", "category": "pothole", "department_code": "ROADS",
            "description": "Deep dangerous pothole at school entrance blocking gate", "status": "submitted", "severity": "high",
            "master_complaint_id": "GO24-MASTER-0001",
            "location": {"type": "Point", "coordinates": [76.6500, 12.3000], "locality": "Vontikoppal"},
            "evidence": [{"ai": {"severity": "high", "category_confidence": 0.94}}],
            "created_at": now - timedelta(days=5),
        },
        {
            "tracking_id": "GO24-T2", "citizen_id": "C2", "category": "pothole", "department_code": "ROADS",
            "description": "Same pothole outside school", "status": "submitted", "severity": "high",
            "master_complaint_id": "GO24-MASTER-0001",
            "location": {"type": "Point", "coordinates": [76.65002, 12.30001], "locality": "Vontikoppal"},
            "evidence": [{"ai": {"severity": "high", "category_confidence": 0.91}}],
            "created_at": now - timedelta(days=4),
        },
    ]

    nearby = await find_nearby_sensitive_locations(db, 12.3000, 76.6500, max_radius_m=500)
    assert len(nearby) == 2

    svc = PriorityService(db=db)
    calc = await svc.calculate_and_save("GO24-T1")
    orig_ai = calc["priority"]["score"]
    assert calc["priority"]["level"] == "HIGH"
    assert calc["priority"]["algorithm_version"] == "2.0.0"
    assert calc["priority"]["road_classification"]["road_class"] == "primary"
    assert calc["priority"]["traffic_exposure"]["data_mode"] == "estimated_proxy"

    with pytest.raises(AppException) as exc_info:
        await svc.override_priority(tracking_id="GO24-T1", officer_id="O1", action="decrease", updated_score=45, reason="  ")
    assert exc_info.value.code == "REASON_REQUIRED"

    ov = await svc.override_priority(tracking_id="GO24-T1", officer_id="O1", action="decrease", updated_score=45, reason="Temporarily patched pending resurfacing")
    assert ov["original_ai_score"] == orig_ai
    assert ov["effective_score"] == 45.0
    assert ov["effective_level"] == "MEDIUM"

    hist = await svc.get_history("GO24-T1")
    assert len(hist) >= 2 and hist[0]["event_type"] == "officer_decrease"

    dash = await svc.get_dashboard_and_map(deduplicate_masters=True)
    assert len(dash["map_markers"]) == 1
    assert dash["map_markers"][0]["priority_score"] == 45.0
    assert dash["map_markers"][0]["override_applied"] is True
    assert set(dash["summary"].keys()) >= {"HIGH", "MEDIUM", "LOW", "TOTAL"}
