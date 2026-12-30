"""API Router for Intelligent Duplicate Complaint Detection, Clustering & Master Complaints."""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from app.core.errors import NotFoundException
from app.dependencies import require_role
from app.services.clustering.master_complaint_service import MasterComplaintService

router = APIRouter(prefix="/api/v1/clusters", tags=["clusters"])


def get_master_service() -> MasterComplaintService:
    return MasterComplaintService()


class ReviewSuggestionBody(BaseModel):
    action: Literal["confirm", "reject"]
    note: Optional[str] = Field(default=None, max_length=300)


class MergeMastersBody(BaseModel):
    target_master_id: str
    source_master_id: str
    reason: Optional[str] = Field(default=None, max_length=300)


class SeparateComplaintBody(BaseModel):
    tracking_id: str
    reason: Optional[str] = Field(default=None, max_length=300)


class UpdateMasterStatusBody(BaseModel):
    status: Literal["submitted", "under_review", "in_progress", "resolved", "rejected"]
    note: Optional[str] = Field(default=None, max_length=300)


@router.get("/analytics", summary="Municipality unique-issue impact analytics & map markers")
async def get_cluster_analytics(
    category: Optional[str] = Query(None),
    status_filter: Optional[str] = Query(None, alias="status"),
    locality: Optional[str] = Query(None),
    department: Optional[str] = Query(None),
    min_citizens: int = Query(0, ge=0),
    from_date: Optional[str] = Query(None),
    to_date: Optional[str] = Query(None),
    user: Dict[str, Any] = Depends(require_role("admin", "officer")),
    svc: MasterComplaintService = Depends(get_master_service),
) -> Dict[str, Any]:
    return await svc.get_analytics(
        category=category,
        status_filter=status_filter,
        locality=locality,
        department=department,
        min_citizens=min_citizens,
        from_date=from_date,
        to_date=to_date,
    )


@router.get("/masters", summary="List master complaints (1 per physical civic problem)")
async def list_master_complaints(
    category: Optional[str] = Query(None),
    status_filter: Optional[str] = Query(None, alias="status"),
    locality: Optional[str] = Query(None),
    department: Optional[str] = Query(None),
    min_citizens: int = Query(0, ge=0),
    from_date: Optional[str] = Query(None),
    to_date: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=100),
    user: Dict[str, Any] = Depends(require_role("admin", "officer")),
    svc: MasterComplaintService = Depends(get_master_service),
) -> Dict[str, Any]:
    q: Dict[str, Any] = {"current_status": {"$ne": "merged"}}
    if category:
        q["primary_category"] = category
    if status_filter:
        q["current_status"] = status_filter
    if locality:
        q["locality"] = {"$regex": locality, "$options": "i"}
    if department:
        q["responsible_department"] = department
    if min_citizens > 0:
        q["unique_reporting_citizen_count"] = {"$gte": min_citizens}
    if from_date or to_date:
        from app.core.utils import parse_ist_date_range

        utc_from, utc_to = parse_ist_date_range(from_date, to_date)
        dt_q: Dict[str, Any] = {}
        if utc_from:
            dt_q["$gte"] = utc_from
        if utc_to:
            dt_q["$lte"] = utc_to
        if dt_q:
            q["last_reported_at"] = dt_q

    col = svc.db["master_complaints"]
    total = await col.count_documents(q)
    items = (
        await col.find(q)
        .sort("total_report_count", -1)
        .skip((page - 1) * page_size)
        .limit(page_size)
        .to_list(length=page_size)
    )
    for it in items:
        it.pop("_id", None)
    return {"items": items, "total": total, "page": page, "page_size": page_size}


@router.get("/masters/{master_id}", summary="Get master complaint detail with all associated citizen reports")
async def get_master_detail(
    master_id: str,
    user: Dict[str, Any] = Depends(require_role("admin", "officer")),
    svc: MasterComplaintService = Depends(get_master_service),
) -> Dict[str, Any]:
    master = await svc.db["master_complaints"].find_one({"master_complaint_id": master_id})
    if not master:
        raise NotFoundException(code="MASTER_NOT_FOUND", message=f"Master '{master_id}' not found.")
    master.pop("_id", None)
    tids = list(master.get("associated_complaint_ids") or [])
    docs = await svc.db["complaints"].find(
        {"tracking_id": {"$in": tids}},
        {"tracking_id": 1, "category": 1, "description": 1, "status": 1, "created_at": 1, "location": 1, "citizen_id": 1, "evidence": 1},
    ).to_list(length=200)
    for d in docs:
        d.pop("_id", None)
        d.pop("citizen_id", None)  # protect citizen identity in summary response
    master["associated_complaints"] = docs
    return master


@router.get("/alerts", summary="List repeat-issue officer alerts (3+ reports on same physical issue)")
async def list_officer_repeat_alerts(
    user: Dict[str, Any] = Depends(require_role("admin", "officer")),
    svc: MasterComplaintService = Depends(get_master_service),
) -> Dict[str, Any]:
    items = (
        await svc.db["officer_notifications"]
        .find({"type": "repeat_civic_issue"})
        .sort("updated_at", -1)
        .limit(50)
        .to_list(length=50)
    )
    for it in items:
        it.pop("_id", None)
    return {"items": items, "total": len(items)}


@router.get("/suggestions", summary="List pending possible duplicate suggestions for officer review")
async def list_duplicate_suggestions(
    user: Dict[str, Any] = Depends(require_role("admin", "officer")),
    svc: MasterComplaintService = Depends(get_master_service),
) -> Dict[str, Any]:
    items = (
        await svc.db["duplicate_detection_results"]
        .find({"review_status": "pending_review"})
        .sort("created_at", -1)
        .limit(50)
        .to_list(length=50)
    )
    for it in items:
        it.pop("_id", None)
    return {"items": items, "total": len(items)}


@router.post("/suggestions/{tracking_id}/review", summary="Confirm or reject a duplicate suggestion")
async def review_duplicate_suggestion(
    tracking_id: str,
    body: ReviewSuggestionBody,
    user: Dict[str, Any] = Depends(require_role("admin", "officer")),
    svc: MasterComplaintService = Depends(get_master_service),
) -> Dict[str, Any]:
    actor = str(user.get("id") or user.get("email") or "officer")
    return await svc.review_suggestion(tracking_id, body.action, actor, body.note)


@router.post("/masters/merge", summary="Merge two master complaints (audited)")
async def merge_master_complaints(
    body: MergeMastersBody,
    user: Dict[str, Any] = Depends(require_role("admin", "officer")),
    svc: MasterComplaintService = Depends(get_master_service),
) -> Dict[str, Any]:
    actor = str(user.get("id") or user.get("email") or "officer")
    return await svc.merge_masters(body.target_master_id, body.source_master_id, actor, body.reason)


@router.post("/masters/{master_id}/separate", summary="Separate a complaint into its own master (audited)")
async def separate_complaint_from_master(
    master_id: str,
    body: SeparateComplaintBody,
    user: Dict[str, Any] = Depends(require_role("admin", "officer")),
    svc: MasterComplaintService = Depends(get_master_service),
) -> Dict[str, Any]:
    actor = str(user.get("id") or user.get("email") or "officer")
    return await svc.separate_complaint(master_id, body.tracking_id, actor, body.reason)


@router.patch("/masters/{master_id}/status", summary="Update master complaint status (audited)")
async def update_master_status(
    master_id: str,
    body: UpdateMasterStatusBody,
    user: Dict[str, Any] = Depends(require_role("admin", "officer")),
    svc: MasterComplaintService = Depends(get_master_service),
) -> Dict[str, Any]:
    actor = str(user.get("id") or user.get("email") or "officer")
    return await svc.update_master_status(master_id, body.status, actor, body.note)


@router.post("/process/{tracking_id}", summary="Run or retry idempotent duplicate clustering for a complaint")
async def process_single_complaint(
    tracking_id: str,
    user: Dict[str, Any] = Depends(require_role("admin", "officer")),
    svc: MasterComplaintService = Depends(get_master_service),
) -> Dict[str, Any]:
    return await svc.process_complaint(tracking_id)
