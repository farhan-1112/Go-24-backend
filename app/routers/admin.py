from typing import Any, Dict, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Query, Request, status

from app.core.errors import (
    AppException,
    ConflictException,
    ForbiddenException,
    NotFoundException,
    UnprocessableException,
)
from app.core.security import hash_password
from app.core.utils import parse_ist_date_range
from app.dependencies import require_role
from app.models.admin import (
    AdminStatsResponse,
    ReassignComplaintRequest,
    UpdateDepartmentRequest,
    UpdateOfficerDeptRequest,
    UpdateOfficerStatusRequest,
)
from app.models.auth import CreateOfficerRequest, OfficerResponse
from app.models.officer import (
    OfficerComplaintListResponse,
    OfficerComplaintSummaryItem,
)
from app.repositories.audit_repository import AuditRepository
from app.repositories.citizen_repository import CitizenRepository
from app.repositories.complaint_repository import ComplaintRepository
from app.repositories.department_repository import DepartmentRepository
from app.repositories.officer_repository import OfficerRepository
from app.repositories.token_repository import TokenRepository
from app.services.audit_service import AuditService
from app.services.email_service import EmailService
from app.services.evidence_service import extract_evidence_trust
from app.services.storage import get_storage_service

router = APIRouter(prefix="/api/v1/admin", tags=["Admin"])


def get_officer_repo() -> OfficerRepository:
    return OfficerRepository()


def get_citizen_repo() -> CitizenRepository:
    return CitizenRepository()


def get_department_repo() -> DepartmentRepository:
    return DepartmentRepository()


def get_complaint_repo() -> ComplaintRepository:
    return ComplaintRepository()


def get_token_repo() -> TokenRepository:
    return TokenRepository()


def get_audit_service() -> AuditService:
    return AuditService()


def get_email_service() -> EmailService:
    return EmailService()


# --- 1. Officers Management ---


@router.get(
    "/officers",
    summary="List officers with filters (Admin only)",
)
async def list_officers(
    department_id: Optional[str] = Query(None),
    status_filter: Optional[str] = Query(None, alias="status"),
    role: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    current_admin: Dict[str, Any] = Depends(require_role("admin")),
    officer_repo: OfficerRepository = Depends(get_officer_repo),
) -> Dict[str, Any]:
    return await officer_repo.list_officers(
        department_id=department_id,
        status=status_filter,
        role=role,
        page=page,
        page_size=page_size,
    )


@router.post(
    "/officers",
    response_model=OfficerResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a department officer account (Admin only)",
)
async def create_officer(
    req: CreateOfficerRequest,
    request: Request,
    current_admin: Dict[str, Any] = Depends(require_role("admin")),
    officer_repo: OfficerRepository = Depends(get_officer_repo),
    citizen_repo: CitizenRepository = Depends(get_citizen_repo),
    dept_repo: DepartmentRepository = Depends(get_department_repo),
    audit_service: AuditService = Depends(get_audit_service),
) -> OfficerResponse:
    dept_code = req.department_id.strip().upper()
    dept = await dept_repo.get_by_code(dept_code)
    if not dept or not dept.get("active"):
        raise UnprocessableException(
            code="INVALID_DEPARTMENT",
            message=f"Department code '{dept_code}' is invalid or inactive",
            details={"department_id": req.department_id},
        )

    email = req.email.strip().lower()
    existing_officer = await officer_repo.get_by_email(email)
    existing_citizen = await citizen_repo.get_by_email(email)
    if existing_officer or existing_citizen:
        raise ConflictException(
            code="EMAIL_ALREADY_EXISTS",
            message="An account with this email address already exists",
            details={"email": req.email},
        )

    password_hash = hash_password(req.password)
    doc = await officer_repo.create_officer(
        name=req.name,
        email=email,
        password_hash=password_hash,
        department_id=dept_code,
        role="officer",
        created_by=current_admin["id"],
    )

    await audit_service.record(
        actor_id=current_admin["id"],
        actor_role="admin",
        actor_email=current_admin.get("email"),
        action="OFFICER_CREATED",
        target_type="officer",
        target_id=doc["_id"],
        details={"name": req.name, "email": email, "department_id": dept_code},
        ip_address=request.client.host if request.client else None,
    )

    return OfficerResponse(
        id=doc["_id"],
        name=doc["name"],
        email=doc["email"],
        department_id=doc["department_id"],
        role=doc["role"],
        status=doc["status"],
    )


@router.patch(
    "/officers/{officer_id}/status",
    summary="Enable or disable an officer account (Admin only)",
)
async def update_officer_status(
    officer_id: str,
    req: UpdateOfficerStatusRequest,
    request: Request,
    current_admin: Dict[str, Any] = Depends(require_role("admin")),
    officer_repo: OfficerRepository = Depends(get_officer_repo),
    token_repo: TokenRepository = Depends(get_token_repo),
    audit_service: AuditService = Depends(get_audit_service),
) -> Dict[str, Any]:
    target = await officer_repo.get_by_id(officer_id)
    if not target:
        raise NotFoundException(code="OFFICER_NOT_FOUND", message="Officer account not found")

    # Guard: admin cannot disable themselves
    if str(target["_id"]) == str(current_admin["id"]) and req.status == "disabled":
        raise ForbiddenException(
            code="CANNOT_DISABLE_SELF",
            message="You cannot disable your own administrator account",
        )

    # Guard: cannot disable the last active administrator
    if target.get("role") == "admin" and req.status == "disabled":
        active_admins = await officer_repo.count_active_admins()
        if active_admins <= 1:
            raise ConflictException(
                code="LAST_ADMIN_CANNOT_BE_DISABLED",
                message="Cannot disable the last active administrator account",
            )

    success = await officer_repo.update_status(officer_id, req.status)
    if not success:
        raise AppException(code="UPDATE_FAILED", message="Failed to update officer status", status_code=500)

    # If disabling, immediately revoke all active refresh tokens
    if req.status == "disabled":
        await token_repo.revoke_all_user_tokens(officer_id)

    action_name = "OFFICER_DISABLED" if req.status == "disabled" else "OFFICER_ENABLED"
    await audit_service.record(
        actor_id=current_admin["id"],
        actor_role="admin",
        actor_email=current_admin.get("email"),
        action=action_name,
        target_type="officer",
        target_id=officer_id,
        details={"status": req.status, "email": target.get("email")},
        ip_address=request.client.host if request.client else None,
    )

    return {"message": f"Officer status updated to {req.status}", "status": req.status}


@router.patch(
    "/officers/{officer_id}/department",
    summary="Change officer department assignment (Admin only)",
)
async def update_officer_department(
    officer_id: str,
    req: UpdateOfficerDeptRequest,
    request: Request,
    current_admin: Dict[str, Any] = Depends(require_role("admin")),
    officer_repo: OfficerRepository = Depends(get_officer_repo),
    dept_repo: DepartmentRepository = Depends(get_department_repo),
    audit_service: AuditService = Depends(get_audit_service),
) -> Dict[str, Any]:
    target = await officer_repo.get_by_id(officer_id)
    if not target:
        raise NotFoundException(code="OFFICER_NOT_FOUND", message="Officer account not found")

    new_dept_code = req.department_id.strip().upper()
    dept = await dept_repo.get_by_code(new_dept_code)
    if not dept or not dept.get("active"):
        raise UnprocessableException(
            code="INVALID_DEPARTMENT",
            message=f"Department code '{new_dept_code}' is invalid or inactive",
        )

    old_dept = target.get("department_id", "")
    await officer_repo.update_department(officer_id, new_dept_code)

    await audit_service.record(
        actor_id=current_admin["id"],
        actor_role="admin",
        actor_email=current_admin.get("email"),
        action="OFFICER_DEPT_CHANGED",
        target_type="officer",
        target_id=officer_id,
        details={"old_dept": old_dept, "new_dept": new_dept_code},
        ip_address=request.client.host if request.client else None,
    )

    return {"message": f"Officer department updated to {new_dept_code}", "department_id": new_dept_code}


# --- 2. Departments Management ---


@router.get(
    "/departments",
    summary="List all departments (Admin only)",
)
async def list_departments(
    current_admin: Dict[str, Any] = Depends(require_role("admin")),
    dept_repo: DepartmentRepository = Depends(get_department_repo),
) -> Dict[str, Any]:
    depts = await dept_repo.list_all()
    # Strip internal mongo _id for response
    for d in depts:
        d.pop("_id", None)
    return {"items": depts, "total": len(depts)}


@router.patch(
    "/departments/{code}",
    summary="Update department details or active status (Admin only)",
)
async def update_department(
    code: str,
    req: UpdateDepartmentRequest,
    request: Request,
    current_admin: Dict[str, Any] = Depends(require_role("admin")),
    dept_repo: DepartmentRepository = Depends(get_department_repo),
    audit_service: AuditService = Depends(get_audit_service),
) -> Dict[str, Any]:
    dept_code = code.strip().upper()
    existing = await dept_repo.get_by_code(dept_code)
    if not existing:
        raise NotFoundException(code="DEPARTMENT_NOT_FOUND", message=f"Department '{dept_code}' not found")

    # Guard: fallback unassigned department cannot be deactivated
    if dept_code == "ADMIN_UNASSIGNED" and req.active is False:
        raise UnprocessableException(
            code="CANNOT_DEACTIVATE_FALLBACK_DEPARTMENT",
            message="The ADMIN_UNASSIGNED fallback department cannot be deactivated",
        )

    success = await dept_repo.update_department(
        code=dept_code,
        name=req.name,
        email=req.email,
        active=req.active,
    )
    if not success and (req.name or req.email or req.active is not None):
        pass  # Data was already matching

    await audit_service.record(
        actor_id=current_admin["id"],
        actor_role="admin",
        actor_email=current_admin.get("email"),
        action="DEPT_UPDATED",
        target_type="department",
        target_id=dept_code,
        details={"name": req.name, "email": req.email, "active": req.active},
        ip_address=request.client.host if request.client else None,
    )

    updated = await dept_repo.get_by_code(dept_code)
    if updated:
        updated.pop("_id", None)
    return {"message": f"Department '{dept_code}' updated successfully", "department": updated}


# --- 3. Complaints Across Departments & Reassignment ---


@router.get(
    "/complaints",
    response_model=OfficerComplaintListResponse,
    summary="List complaints across all departments with full filtering (Admin only)",
)
async def list_admin_complaints(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    department_code: Optional[str] = Query(None),
    unassigned_only: bool = Query(False),
    status_filter: Optional[str] = Query(None, alias="status"),
    severity: Optional[str] = Query(None),
    category_mismatch: Optional[bool] = Query(None),
    from_date: Optional[str] = Query(None),
    to_date: Optional[str] = Query(None),
    q: Optional[str] = Query(None),
    sort_by: Optional[str] = Query("newest"),
    current_admin: Dict[str, Any] = Depends(require_role("admin")),
    complaint_repo: ComplaintRepository = Depends(get_complaint_repo),
) -> OfficerComplaintListResponse:
    storage = get_storage_service()

    utc_from, utc_to = parse_ist_date_range(from_date, to_date)

    res = await complaint_repo.list_for_admin(
        department_code=department_code,
        unassigned_only=unassigned_only,
        status=status_filter,
        severity=severity,
        category_mismatch=category_mismatch,
        from_date=utc_from,
        to_date=utc_to,
        search=q,
        sort_by=sort_by,
        page=page,
        page_size=page_size,
    )

    items = []
    for doc in res["items"]:
        evidence_list = doc.get("evidence", [])
        first_ev = evidence_list[0] if evidence_list else {}
        public_key = first_ev.get("key_public")
        photo_url = storage.get_url(public_key) if public_key else None
        ai_status = (first_ev.get("ai") or {}).get("status")
        trust_info = extract_evidence_trust(first_ev)

        items.append(
            OfficerComplaintSummaryItem(
                tracking_id=doc["tracking_id"],
                category=doc["category"],
                department_code=doc.get("department_code", "ADMIN_UNASSIGNED"),
                locality=doc.get("locality"),
                pincode=doc.get("pincode"),
                status=doc["status"],
                severity=doc.get("severity", "pending"),
                severity_rank=doc.get("severity_rank", 0),
                category_mismatch=doc.get("category_mismatch", False),
                upvotes=doc.get("upvotes", 0),
                ai_status=ai_status,
                trust_score=trust_info["score"],
                trust_band=trust_info["band"],
                flags=trust_info["flags"],
                public_photo_url=photo_url,
                created_at=doc["created_at"],
                updated_at=doc["updated_at"],
            )
        )

    return OfficerComplaintListResponse(
        items=items,
        page=page,
        page_size=page_size,
        total=res["total"],
    )


@router.patch(
    "/complaints/{tracking_id}/reassign",
    summary="Reassign complaint to a different department (Admin only)",
)
async def reassign_complaint(
    tracking_id: str,
    req: ReassignComplaintRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    current_admin: Dict[str, Any] = Depends(require_role("admin")),
    complaint_repo: ComplaintRepository = Depends(get_complaint_repo),
    dept_repo: DepartmentRepository = Depends(get_department_repo),
    citizen_repo: CitizenRepository = Depends(get_citizen_repo),
    audit_service: AuditService = Depends(get_audit_service),
    email_service: EmailService = Depends(get_email_service),
) -> Dict[str, Any]:
    new_dept_code = req.new_department_code.strip().upper()
    target_dept = await dept_repo.get_by_code(new_dept_code)
    if not target_dept or not target_dept.get("active"):
        raise UnprocessableException(
            code="INVALID_DEPARTMENT",
            message=f"Department code '{new_dept_code}' is invalid or inactive",
        )

    existing = await complaint_repo.get_by_tracking_id_unscoped(tracking_id)
    if not existing:
        raise NotFoundException(code="COMPLAINT_NOT_FOUND", message=f"Complaint '{tracking_id}' not found")

    old_dept = existing.get("department_code", "ADMIN_UNASSIGNED")
    if old_dept == new_dept_code:
        raise ConflictException(
            code="ALREADY_ASSIGNED",
            message=f"Complaint is already assigned to {new_dept_code}",
        )

    updated = await complaint_repo.reassign_complaint_atomic(
        tracking_id=tracking_id,
        new_department_code=new_dept_code,
        note=req.note,
        admin_id=current_admin["id"],
        expected_updated_at=existing.get("updated_at"),
    )
    if not updated:
        raise ConflictException(
            code="CONCURRENT_UPDATE_CONFLICT",
            message="Complaint was modified concurrently by another user. Please reload.",
        )

    # Record audit log
    await audit_service.record(
        actor_id=current_admin["id"],
        actor_role="admin",
        actor_email=current_admin.get("email"),
        action="COMPLAINT_REASSIGNED",
        target_type="complaint",
        target_id=tracking_id,
        details={"from_dept": old_dept, "to_dept": new_dept_code, "note": req.note},
        ip_address=request.client.host if request.client else None,
    )

    # Notify new department and citizen via email
    if target_dept.get("email"):
        background_tasks.add_task(
            email_service.send_email,
            to_email=target_dept["email"],
            subject=f"[Go-24] Complaint Reassigned to {new_dept_code}: {tracking_id}",
            html_content=f"<p>Complaint <strong>{tracking_id}</strong> was reassigned to your department by Admin.</p><p>Reason: {req.note}</p>",
        )

    citizen = await citizen_repo.get_by_id(existing["citizen_id"])
    if citizen and citizen.get("email"):
        background_tasks.add_task(
            email_service.send_email,
            to_email=citizen["email"],
            subject=f"[Go-24] Complaint Department Update: {tracking_id}",
            html_content=f"<p>Your complaint <strong>{tracking_id}</strong> has been transferred to <strong>{target_dept.get('name', new_dept_code)}</strong> for action.</p>",
        )

    return {
        "message": f"Complaint reassigned to {new_dept_code} successfully",
        "tracking_id": tracking_id,
        "department_code": new_dept_code,
    }


# --- 4. Audit Logs & System KPIs ---


@router.get(
    "/audit-logs",
    summary="List immutable system audit logs (Admin only)",
)
async def list_audit_logs(
    actor_id: Optional[str] = Query(None),
    action: Optional[str] = Query(None),
    target_id: Optional[str] = Query(None),
    from_date: Optional[str] = Query(None),
    to_date: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    current_admin: Dict[str, Any] = Depends(require_role("admin")),
    audit_repo: AuditRepository = Depends(lambda: AuditRepository()),
) -> Dict[str, Any]:
    utc_from, utc_to = parse_ist_date_range(from_date, to_date)

    return await audit_repo.list_events(
        actor_id=actor_id,
        action=action,
        target_id=target_id,
        date_from=utc_from,
        date_to=utc_to,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/stats",
    response_model=AdminStatsResponse,
    summary="Retrieve system-wide operational KPIs and turnaround metrics (Admin only)",
)
async def get_admin_stats(
    current_admin: Dict[str, Any] = Depends(require_role("admin")),
    complaint_repo: ComplaintRepository = Depends(get_complaint_repo),
    officer_repo: OfficerRepository = Depends(get_officer_repo),
) -> AdminStatsResponse:
    stats = await complaint_repo.get_admin_stats()
    active_officers = await officer_repo.col.count_documents({"status": "active"})

    return AdminStatsResponse(
        total_complaints=stats["total_complaints"],
        unassigned_complaints=stats["unassigned_complaints"],
        status_counts=stats["status_counts"],
        department_counts=stats["department_counts"],
        active_officers=active_officers,
        avg_resolution_hours=stats["avg_resolution_hours"],
        avg_first_action_hours=stats["avg_first_action_hours"],
    )
