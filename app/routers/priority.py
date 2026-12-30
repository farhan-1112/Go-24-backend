"""FastAPI Router for AI-Based Complaint Priority Scorer & Leaflet OSM Priority Map."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from app.dependencies import require_role
from app.services.priority.config import ALGORITHM_VERSION, PRIORITY_WEIGHTS, PROXIMITY_BANDS_METERS
from app.services.priority.location_scorer import find_nearby_sensitive_locations
from app.services.priority.priority_service import PriorityService
from app.services.priority.scoring_engine import calculate_priority_score

router = APIRouter(prefix="/api/v1/priority", tags=["Priority Scorer"])


def get_priority_service() -> PriorityService:
    return PriorityService()


class CalculatePriorityPayload(BaseModel):
    severity: Optional[str] = None
    ai_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    uncertainty_status: Optional[str] = None
    category: Optional[str] = None
    description: Optional[str] = None
    status: str = "submitted"
    created_at: Optional[datetime] = None
    resolved_at: Optional[datetime] = None
    days_unresolved: Optional[float] = Field(default=None, ge=0.0)
    lat: Optional[float] = None
    lng: Optional[float] = None
    explicit_road_class: Optional[str] = None
    explicit_road_name: Optional[str] = None
    verified_traffic: Optional[Dict[str, Any]] = None
    unique_reporting_citizens: Optional[int] = Field(default=None, ge=0)
    verified_affected_population: Optional[int] = Field(default=None, ge=0)
    verified_report_count: Optional[int] = Field(default=None, ge=1)
    master_complaint_id: Optional[str] = None
    direct_factors: Optional[Dict[str, float]] = None


class OverridePriorityBody(BaseModel):
    action: Literal["accept", "increase", "decrease"]
    updated_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    reason: str = Field(..., min_length=3, max_length=500)


@router.get("/config", summary="Get priority weights, 3-level thresholds & proximity bands")
async def get_priority_config() -> Dict[str, Any]:
    return {
        "algorithm_version": ALGORITHM_VERSION,
        "weights": PRIORITY_WEIGHTS,
        "levels": {
            "LOW": [0, 34],
            "MEDIUM": [35, 69],
            "HIGH": [70, 100],
        },
        "proximity_bands_m": PROXIMITY_BANDS_METERS,
        "osm_source": "local_verified_places_collection",
        "osm_attribution": "OpenStreetMap contributors (ODbL-1.0)",
    }


@router.post("/calculate-priority", summary="Calculate priority score from 6 factors (and optional live OSM lookup)")
async def calculate_priority_endpoint(
    body: CalculatePriorityPayload,
    user: Dict[str, Any] = Depends(require_role("officer", "admin")),
    svc: PriorityService = Depends(get_priority_service),
) -> Dict[str, Any]:
    has_gps = body.lat is not None and body.lng is not None
    nearby = (
        await find_nearby_sensitive_locations(svc.db, body.lat, body.lng, max_radius_m=500, limit=15)
        if has_gps and body.lat is not None and body.lng is not None and not (body.direct_factors or {}).get("location_sensitivity")
        else []
    )
    return calculate_priority_score(
        severity=body.severity,
        ai_confidence=body.ai_confidence,
        uncertainty_status=body.uncertainty_status,
        category=body.category,
        description=body.description,
        status=body.status,
        created_at=body.created_at,
        resolved_at=body.resolved_at,
        days_unresolved=body.days_unresolved,
        nearby_places=nearby,
        has_valid_gps=has_gps or bool((body.direct_factors or {}).get("sensitive_facility_exposure") is not None or (body.direct_factors or {}).get("location_sensitivity") is not None),
        explicit_road_class=body.explicit_road_class,
        explicit_road_name=body.explicit_road_name,
        verified_traffic=body.verified_traffic,
        unique_reporting_citizens=body.unique_reporting_citizens,
        verified_affected_population=body.verified_affected_population,
        verified_report_count=body.verified_report_count,
        master_complaint_id=body.master_complaint_id,
        direct_factors=body.direct_factors,
    )


@router.get("/dashboard", summary="Officer AI Priority Dashboard list, summary & map markers")
async def get_priority_dashboard(
    level: Optional[str] = Query(None),
    category: Optional[str] = Query(None),
    department: Optional[str] = Query(None),
    status_filter: Optional[str] = Query(None, alias="status"),
    resolved_state: Optional[str] = Query(None, pattern="^(resolved|unresolved)$"),
    sort_by: str = Query("priority_desc", pattern="^(priority_desc|priority_asc|longest_unresolved|newest|category|department)$"),
    deduplicate_masters: bool = Query(True),
    bbox: Optional[str] = Query(None, description="south,west,north,east"),
    limit: int = Query(200, ge=1, le=500),
    user: Dict[str, Any] = Depends(require_role("officer", "admin")),
    svc: PriorityService = Depends(get_priority_service),
) -> Dict[str, Any]:
    return await svc.get_dashboard_and_map(
        level=level,
        category=category,
        department=department,
        status_filter=status_filter,
        resolved_state=resolved_state,
        sort_by=sort_by,
        deduplicate_masters=deduplicate_masters,
        bbox=bbox,
        limit=limit,
    )


@router.get("/map", summary="Priority markers for Leaflet OpenStreetMap layer")
async def get_priority_map(
    level: Optional[str] = Query(None),
    category: Optional[str] = Query(None),
    resolved_state: Optional[str] = Query(None, pattern="^(resolved|unresolved)$"),
    bbox: Optional[str] = Query(None),
    deduplicate_masters: bool = Query(True),
    user: Dict[str, Any] = Depends(require_role("officer", "admin")),
    svc: PriorityService = Depends(get_priority_service),
) -> Dict[str, Any]:
    data = await svc.get_dashboard_and_map(
        level=level,
        category=category,
        resolved_state=resolved_state,
        deduplicate_masters=deduplicate_masters,
        bbox=bbox,
    )
    return {"summary": data["summary"], "markers": data["map_markers"]}


@router.get("/sensitive-locations", summary="Find nearby verified OSM sensitive locations around GPS point")
async def get_sensitive_locations(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lng: float = Query(..., ge=-180.0, le=180.0),
    radius_m: int = Query(500, ge=50, le=1500),
    limit: int = Query(20, ge=1, le=50),
    user: Dict[str, Any] = Depends(require_role("officer", "admin")),
    svc: PriorityService = Depends(get_priority_service),
) -> Dict[str, Any]:
    items = await find_nearby_sensitive_locations(svc.db, lat, lng, max_radius_m=radius_m, limit=limit)
    return {
        "center": {"lat": lat, "lng": lng},
        "radius_m": radius_m,
        "proximity_bands_m": PROXIMITY_BANDS_METERS,
        "items": items,
        "source": "openstreetmap (local MongoDB places cache)",
        "license": "ODbL-1.0",
    }


@router.get("/complaints/{tracking_id}", summary="Get complaint priority breakdown, nearby sensitive places & audit history")
async def get_complaint_priority(
    tracking_id: str,
    user: Dict[str, Any] = Depends(require_role("officer", "admin")),
    svc: PriorityService = Depends(get_priority_service),
) -> Dict[str, Any]:
    return await svc.get_priority_detail(tracking_id)


@router.post("/complaints/{tracking_id}/calculate", summary="Recalculate and persist priority score for a complaint")
async def recalculate_complaint_priority(
    tracking_id: str,
    user: Dict[str, Any] = Depends(require_role("officer", "admin")),
    svc: PriorityService = Depends(get_priority_service),
) -> Dict[str, Any]:
    actor = str(user.get("id") or user.get("email") or "officer")
    return await svc.calculate_and_save(tracking_id, actor_id=actor, reason="manual_officer_recalculation")


@router.post("/complaints/{tracking_id}/override", summary="Accept, increase, or decrease complaint priority (audited)")
async def override_complaint_priority(
    tracking_id: str,
    body: OverridePriorityBody,
    user: Dict[str, Any] = Depends(require_role("officer", "admin")),
    svc: PriorityService = Depends(get_priority_service),
) -> Dict[str, Any]:
    actor = str(user.get("id") or user.get("email") or "officer")
    return await svc.override_priority(
        tracking_id=tracking_id,
        officer_id=actor,
        action=body.action,
        updated_score=body.updated_score,
        reason=body.reason,
    )


@router.get("/history/{tracking_id}", summary="Get full priority recalculation and officer override audit history")
async def get_priority_history(
    tracking_id: str,
    user: Dict[str, Any] = Depends(require_role("officer", "admin")),
    svc: PriorityService = Depends(get_priority_service),
) -> Dict[str, Any]:
    return {"tracking_id": tracking_id, "items": await svc.get_history(tracking_id)}


@router.post("/recalculate-active", summary="Run idempotent batch duration recalculation for all unresolved complaints")
async def recalculate_active_complaints(
    user: Dict[str, Any] = Depends(require_role("admin", "officer")),
    svc: PriorityService = Depends(get_priority_service),
) -> Dict[str, Any]:
    actor = str(user.get("id") or "manual_batch")
    return await svc.recalculate_all_active(actor_id=actor)
