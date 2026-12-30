from typing import Any, Dict, Optional

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Query,
    UploadFile,
    status,
)

from app.core.errors import ForbiddenException, RateLimitException, UnprocessableException
from app.core.rate_limit import SlidingWindowRateLimiter
from app.dependencies import require_role
from app.models.officer import (
    OfficerAfterPhotoResponse,
    OfficerAIFeedbackRequest,
    OfficerAIFeedbackResponse,
    OfficerComplaintDetailResponse,
    OfficerComplaintListResponse,
    OfficerEvidenceReviewRequest,
    OfficerMessageCreateRequest,
    OfficerStatusUpdateRequest,
)
from app.repositories.officer_repository import OfficerRepository
from app.services.ai.routing_recommender import recommend_routing
from app.services.officer_service import OfficerService

router = APIRouter(prefix="/api/v1/officer/complaints", tags=["Officer Portal"])
ai_feedback_rate_limiter = SlidingWindowRateLimiter(max_requests=60, window_seconds=60)


def get_officer_service() -> OfficerService:
    return OfficerService()


def get_officer_dept(officer: Dict[str, Any] = Depends(require_role("officer", "admin"))) -> str:
    """Extracts the department code strictly from the officer's verified token claims."""
    dept = officer.get("department_id")
    if not dept:
        raise ForbiddenException(
            code="FORBIDDEN",
            message="Officer account is not assigned to any municipal department",
        )
    return str(dept).upper()


def _clean_opt_str(val: Optional[str]) -> Optional[str]:
    if val is None:
        return None
    stripped = val.strip()
    return stripped or None


def _parse_opt_bool(val: Optional[str]) -> Optional[bool]:
    cleaned = _clean_opt_str(val)
    if cleaned is None:
        return None
    lower = cleaned.lower()
    if lower in {"true", "1", "yes"}:
        return True
    if lower in {"false", "0", "no"}:
        return False
    raise UnprocessableException(
        code="INVALID_FILTER",
        message="category_mismatch must be true or false",
    )


@router.get(
    "",
    response_model=OfficerComplaintListResponse,
    summary="List department complaints with filters, search, and sorting",
)
async def list_department_complaints(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    status: Optional[str] = Query(None),
    severity: Optional[str] = Query(None),
    category_mismatch: Optional[str] = Query(None),
    trust_band: Optional[str] = Query(None),
    pincode: Optional[str] = Query(None),
    from_date: Optional[str] = Query(None, description="Start date (YYYY-MM-DD in IST)"),
    to_date: Optional[str] = Query(None, description="End date (YYYY-MM-DD in IST)"),
    q: Optional[str] = Query(None, description="Search tracking ID prefix or description keywords"),
    sort_by: str = Query("newest", pattern="^(newest|oldest|trust_desc|trust_asc|severity|upvotes)$"),
    officer_dept: str = Depends(get_officer_dept),
    officer_service: OfficerService = Depends(get_officer_service),
):
    """Retrieves paginated complaints strictly scoped to the calling officer's assigned department."""
    return await officer_service.list_complaints(
        officer_dept=officer_dept,
        page=page,
        page_size=page_size,
        status=_clean_opt_str(status),
        severity=_clean_opt_str(severity),
        category_mismatch=_parse_opt_bool(category_mismatch),
        trust_band=_clean_opt_str(trust_band),
        pincode=_clean_opt_str(pincode),
        from_date=_clean_opt_str(from_date),
        to_date=_clean_opt_str(to_date),
        q=_clean_opt_str(q),
        sort_by=sort_by,
    )


@router.get(
    "/{tracking_id}",
    response_model=OfficerComplaintDetailResponse,
    summary="Get detailed complaint record with evidence checks and minimal citizen info",
)
async def get_department_complaint_detail(
    tracking_id: str,
    officer_dept: str = Depends(get_officer_dept),
    officer_service: OfficerService = Depends(get_officer_service),
):
    """Retrieves full complaint details. Cross-department access returns 404 (preventing IDOR)."""
    return await officer_service.get_complaint_detail(
        tracking_id=tracking_id,
        officer_dept=officer_dept,
    )


@router.patch(
    "/{tracking_id}/status",
    response_model=OfficerComplaintDetailResponse,
    summary="Update complaint status with optimistic concurrency control and transition rules",
)
async def update_complaint_status(
    tracking_id: str,
    req: OfficerStatusUpdateRequest,
    background_tasks: BackgroundTasks,
    officer: Dict[str, Any] = Depends(require_role("officer", "admin")),
    officer_dept: str = Depends(get_officer_dept),
    officer_service: OfficerService = Depends(get_officer_service),
):
    """Transitions complaint status atomically with transition table enforcement.

    - Rejection requires an explanatory note.
    - Resolution requires an after-photo.
    - Conflicting concurrent updates return 409.
    """
    return await officer_service.update_status(
        tracking_id=tracking_id,
        officer_dept=officer_dept,
        officer_user=officer,
        req=req,
        background_tasks=background_tasks,
    )


@router.post(
    "/{tracking_id}/messages",
    status_code=status.HTTP_201_CREATED,
    summary="Send message to citizen regarding the complaint",
)
async def post_officer_message(
    tracking_id: str,
    req: OfficerMessageCreateRequest,
    background_tasks: BackgroundTasks,
    officer: Dict[str, Any] = Depends(require_role("officer", "admin")),
    officer_dept: str = Depends(get_officer_dept),
    officer_service: OfficerService = Depends(get_officer_service),
):
    """Appends an officer message to the thread and queues an email notification to the citizen."""
    return await officer_service.add_message(
        tracking_id=tracking_id,
        officer_dept=officer_dept,
        officer_user=officer,
        text=req.text,
        background_tasks=background_tasks,
    )


@router.post(
    "/{tracking_id}/after-photo",
    response_model=OfficerAfterPhotoResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload resolution proof after-photo",
)
async def upload_resolution_photo(
    tracking_id: str,
    photo: UploadFile = File(...),
    officer_dept: str = Depends(get_officer_dept),
    officer_service: OfficerService = Depends(get_officer_service),
):
    """Sanitizes and stores after-resolution evidence photo."""
    photo_bytes = await photo.read()
    filename = photo.filename or "after_photo.jpg"
    return await officer_service.upload_after_photo(
        tracking_id=tracking_id,
        officer_dept=officer_dept,
        photo_bytes=photo_bytes,
        filename=filename,
    )


@router.post(
    "/{tracking_id}/ai-feedback",
    response_model=OfficerAIFeedbackResponse,
    status_code=status.HTTP_200_OK,
    summary="Submit officer verification feedback for AI category prediction",
)
async def submit_ai_feedback(
    tracking_id: str,
    req: OfficerAIFeedbackRequest,
    officer: Dict[str, Any] = Depends(require_role("officer", "admin")),
    officer_dept: str = Depends(get_officer_dept),
    officer_service: OfficerService = Depends(get_officer_service),
):
    """Records whether the AI category prediction was right and stores corrections without citizen PII."""
    actor_key = str(officer.get("_id") or officer.get("user_id") or officer.get("sub") or "officer")
    if not ai_feedback_rate_limiter.is_allowed(actor_key):
        raise RateLimitException(
            retry_after=60,
            code="RATE_LIMIT_EXCEEDED",
            message="Too many AI feedback submissions. Please try again shortly.",
        )

    return await officer_service.submit_ai_feedback(
        tracking_id=tracking_id,
        officer_dept=officer_dept,
        officer_user=officer,
        req=req,
    )


@router.get(
    "/{tracking_id}/routing-recommendation",
    status_code=status.HTTP_200_OK,
    summary="Recommend department and officer routing for a complaint",
)
async def get_routing_recommendation(
    tracking_id: str,
    officer_dept: str = Depends(get_officer_dept),
    officer_service: OfficerService = Depends(get_officer_service),
) -> Dict[str, Any]:
    """Computes department & officer routing recommendation from AI triage and active MongoDB officers."""
    detail = await officer_service.get_complaint_detail(tracking_id, officer_dept)
    detail_dict = detail.model_dump() if hasattr(detail, "model_dump") else dict(detail)
    ev0 = (detail_dict.get("evidence") or [{}])[0]
    ai_block = ev0.get("ai") or {}
    issue_cat = ai_block.get("fine_category") or detail_dict.get("category") or "other"
    loc = detail_dict.get("location") or {}
    officers_page = await OfficerRepository().list_officers(
        status="active", role="officer", page=1, page_size=50
    )
    return recommend_routing(
        issue_category=issue_cat,
        zone=loc.get("locality") or "Central Zone",
        latitude=loc.get("lat"),
        longitude=loc.get("lng"),
        officers=officers_page.get("items", []),
    )


@router.get(
    "/{tracking_id}/evidence-integrity",
    status_code=status.HTTP_200_OK,
    summary="Run live 6-component Evidence Integrity verification incl. SHA-256 tamper check",
)
async def get_evidence_integrity(
    tracking_id: str,
    officer_dept: str = Depends(get_officer_dept),
    officer_service: OfficerService = Depends(get_officer_service),
) -> Dict[str, Any]:
    return await officer_service.verify_evidence_integrity(
        tracking_id=tracking_id,
        officer_dept=officer_dept,
    )


@router.post(
    "/{tracking_id}/evidence-review",
    status_code=status.HTTP_200_OK,
    summary="Record audited manual officer evidence verification review",
)
async def submit_evidence_review(
    tracking_id: str,
    req: OfficerEvidenceReviewRequest,
    officer: Dict[str, Any] = Depends(require_role("officer", "admin")),
    officer_dept: str = Depends(get_officer_dept),
    officer_service: OfficerService = Depends(get_officer_service),
) -> Dict[str, Any]:
    return await officer_service.submit_evidence_review(
        tracking_id=tracking_id,
        officer_dept=officer_dept,
        officer_user=officer,
        decision=req.decision,
        note=req.note,
    )


@router.get(
    "/{tracking_id}/unified-assessment",
    status_code=status.HTTP_200_OK,
    summary="Get Go-24 Unified AI Complaint Decision Engine assessment",
)
async def get_unified_assessment(
    tracking_id: str,
    officer_dept: str = Depends(get_officer_dept),
    officer_service: OfficerService = Depends(get_officer_service),
) -> Dict[str, Any]:
    """Returns the consolidated 4-module assessment (Vision + Evidence + Duplicate + Priority)."""
    return await officer_service.get_or_compute_unified_assessment(
        tracking_id=tracking_id,
        officer_dept=officer_dept,
        force_recompute=False,
    )


@router.post(
    "/{tracking_id}/unified-assessment/recompute",
    status_code=status.HTTP_200_OK,
    summary="Recompute versioned Unified AI Complaint Assessment from latest 4 modules",
)
async def recompute_unified_assessment(
    tracking_id: str,
    officer_dept: str = Depends(get_officer_dept),
    officer_service: OfficerService = Depends(get_officer_service),
) -> Dict[str, Any]:
    """Forces deterministic reassessment and archives previous version as superseded."""
    return await officer_service.get_or_compute_unified_assessment(
        tracking_id=tracking_id,
        officer_dept=officer_dept,
        force_recompute=True,
    )
