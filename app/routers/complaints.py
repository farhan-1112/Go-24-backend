from typing import Any, Dict, Optional

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    Header,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import Response

from app.core.config import settings
from app.core.errors import (
    ForbiddenException,
    NotFoundException,
    PayloadTooLargeException,
    UnauthorizedException,
    UnprocessableException,
)
from app.core.utils import parse_ist_date_range
from app.dependencies import get_current_user, get_optional_current_user, require_role
from app.models.complaint import (
    CaptureSessionCreateRequest,
    CaptureSessionResponse,
    ComplaintCreateForm,
    ComplaintCreateResponse,
    ComplaintDetailResponse,
    ComplaintListResponse,
    FeedbackCreateRequest,
    FeedbackResponse,
    NearbyComplaintsResponse,
    ReopenCreateRequest,
    ReopenResponse,
    UpvoteResponse,
)
from app.services.ai.base import AISkippedError
from app.services.ai.factory import get_ai_provider
from app.services.complaint_service import ComplaintService
from app.services.storage.signing import normalize_media_key, verify_media_signature

router = APIRouter(prefix="/api/v1/complaints", tags=["Complaints"])


def get_complaint_service() -> ComplaintService:
    return ComplaintService()


@router.post(
    "/ai-analyze",
    status_code=status.HTTP_200_OK,
    summary="Analyze a complaint photo with AI before submission",
)
async def analyze_complaint_photo(
    photo: UploadFile = File(...),
    citizen: Dict[str, Any] = Depends(require_role("citizen")),
) -> Dict[str, Any]:
    """Runs the configured local AI vision provider to suggest category, severity, and relevance."""
    raw_bytes = await photo.read()
    if not raw_bytes:
        raise UnprocessableException(
            code="EMPTY_FILE",
            message="Empty photo file received.",
        )
    max_bytes = int(settings.MAX_UPLOAD_MB) * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise PayloadTooLargeException(
            code="FILE_TOO_LARGE",
            message=f"File size exceeds maximum allowed ({settings.MAX_UPLOAD_MB} MB).",
        )

    provider = get_ai_provider()
    if not provider:
        return {
            "status": "skipped",
            "category": None,
            "suggested_form_category": None,
            "fine_category": None,
            "category_confidence": 0.0,
            "is_civic_issue": None,
            "relevance_reason": "AI analysis is currently disabled or unconfigured.",
            "severity": "pending",
            "recommended_department": None,
            "scene_description": None,
            "visual_quality": None,
            "model_version": "disabled",
        }

    try:
        res = await provider.analyse(raw_bytes, claimed_category="other")
    except AISkippedError as exc:
        return {
            "status": "skipped",
            "category": None,
            "suggested_form_category": None,
            "fine_category": None,
            "category_confidence": 0.0,
            "is_civic_issue": None,
            "relevance_reason": exc.reason,
            "severity": "pending",
            "recommended_department": None,
            "scene_description": None,
            "visual_quality": None,
            "model_version": exc.model_version,
        }
    except Exception as exc:
        raise UnprocessableException(
            code="INVALID_IMAGE",
            message="Unable to decode image for AI analysis.",
            details={"reason": str(exc)[:200]},
        ) from exc

    suggested_form_category = res.category if res.category in ("pothole", "garbage") else None
    return {
        "status": "completed",
        "category": res.category,
        "suggested_form_category": suggested_form_category,
        "fine_category": res.fine_category,
        "category_confidence": res.category_confidence,
        "top_predictions": res.top_predictions,
        "is_civic_issue": res.is_civic_issue,
        "relevance_reason": res.relevance_reason,
        "severity": res.severity,
        "severity_confidence": res.severity_confidence,
        "severity_source": res.severity_source,
        "severity_evidence": res.severity_evidence,
        "defect_presence_status": res.defect_presence_status,
        "defect_presence_confidence": res.defect_presence_confidence,
        "uncertainty_status": res.uncertainty_status,
        "recommended_department": res.recommended_department,
        "scene_description": res.scene_description,
        "visual_quality": res.visual_quality,
        "model_version": res.model_version,
    }


@router.post(
    "/capture-sessions",
    response_model=CaptureSessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Issue a short-lived single-use capture proof session",
)
async def create_capture_session(
    req: CaptureSessionCreateRequest,
    citizen: Dict[str, Any] = Depends(require_role("citizen")),
    complaint_service: ComplaintService = Depends(get_complaint_service),
):
    return await complaint_service.create_capture_session(citizen=citizen, req=req)


@router.post(
    "",
    response_model=ComplaintCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new complaint with photo evidence",
)
async def create_complaint(
    background_tasks: BackgroundTasks,
    category: str = Form(...),
    description: Optional[str] = Form(""),
    lat: float = Form(...),
    lng: float = Form(...),
    locality: Optional[str] = Form(None),
    pincode: Optional[str] = Form(None),
    browser_lat: Optional[float] = Form(None),
    browser_lng: Optional[float] = Form(None),
    browser_accuracy: Optional[float] = Form(None),
    capture_method: str = Form("native_camera"),
    capture_session_id: Optional[str] = Form(None),
    possible_duplicate_of: Optional[str] = Form(None),
    photo: UploadFile = File(...),
    idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key"),
    citizen: Dict[str, Any] = Depends(require_role("citizen")),
    complaint_service: ComplaintService = Depends(get_complaint_service),
):
    """Submits a civic complaint with photo evidence, runs the evidence pipeline,

    evaluates the Mysuru geofence, routes to department, and queues notifications.
    """
    form = ComplaintCreateForm(
        category=category,
        description=description,
        lat=lat,
        lng=lng,
        locality=locality,
        pincode=pincode,
        browser_lat=browser_lat,
        browser_lng=browser_lng,
        browser_accuracy=browser_accuracy,
        capture_method=capture_method,
        capture_session_id=capture_session_id,
        possible_duplicate_of=possible_duplicate_of,
    )

    photo_bytes = await photo.read()
    filename = photo.filename or "upload.jpg"

    return await complaint_service.create_complaint(
        form=form,
        photo_bytes=photo_bytes,
        filename=filename,
        citizen=citizen,
        background_tasks=background_tasks,
        idempotency_key=idempotency_key,
    )


@router.get(
    "/mine",
    response_model=ComplaintListResponse,
    summary="List complaints filed by the authenticated citizen",
)
async def list_my_complaints(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    status: Optional[str] = Query(None),
    from_date: Optional[str] = Query(None),
    to_date: Optional[str] = Query(None),
    citizen: Dict[str, Any] = Depends(require_role("citizen")),
    complaint_service: ComplaintService = Depends(get_complaint_service),
):
    """Retrieves paginated complaints filed strictly by the calling citizen."""
    parsed_from, parsed_to = parse_ist_date_range(from_date, to_date)

    return await complaint_service.list_citizen_complaints(
        citizen_id=citizen["id"],
        page=page,
        page_size=page_size,
        status=status,
        from_date=parsed_from,
        to_date=parsed_to,
    )


@router.get(
    "/nearby",
    response_model=NearbyComplaintsResponse,
    summary="Find nearby open complaints within 50m for duplicate prevention",
)
async def get_nearby_complaints(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lng: float = Query(..., ge=-180.0, le=180.0),
    category: str = Query(...),
    citizen: Dict[str, Any] = Depends(require_role("citizen")),
    complaint_service: ComplaintService = Depends(get_complaint_service),
):
    """Finds open complaints within 50m of the given coordinates.

    Returns privacy-preserving opaque projections with distance buckets and no private data.
    """
    return await complaint_service.find_nearby_duplicates(
        lat=lat,
        lng=lng,
        category=category,
        citizen_id=citizen["id"],
    )


@router.post(
    "/nearby/{opaque_id}/upvote",
    response_model=UpvoteResponse,
    summary="Upvote an open nearby complaint using its opaque token",
)
async def upvote_nearby_complaint(
    opaque_id: str,
    citizen: Dict[str, Any] = Depends(require_role("citizen")),
    complaint_service: ComplaintService = Depends(get_complaint_service),
):
    """Records a citizen upvote on a nearby open complaint referenced by opaque_id."""
    return await complaint_service.upvote_nearby_complaint(
        opaque_id=opaque_id,
        citizen_id=citizen["id"],
    )


@router.get(
    "/{tracking_id}",
    response_model=ComplaintDetailResponse,
    summary="Get complaint details by tracking ID",
)
async def get_complaint_detail(
    tracking_id: str,
    user: Dict[str, Any] = Depends(get_current_user),
    complaint_service: ComplaintService = Depends(get_complaint_service),
):
    """Returns complaint details.

    For citizens: Access is strictly scoped to the owner. Non-owners receive 404 (preventing IDOR).
    For officers/admins: Extensible access for upcoming tasks.
    """
    user_role = user["role"]
    user_id = user["id"]

    if user_role == "citizen":
        complaint = await complaint_service.get_citizen_complaint(tracking_id, user_id)
        if not complaint:
            raise NotFoundException(
                code="NOT_FOUND",
                message=f"Complaint with tracking ID '{tracking_id}' was not found",
            )
        return complaint

    # Placeholder for officers and admins (extensible access structure)
    doc = await complaint_service.complaint_repo.get_by_tracking_id_unscoped(tracking_id)
    if not doc:
        raise NotFoundException(
            code="NOT_FOUND",
            message=f"Complaint with tracking ID '{tracking_id}' was not found",
        )

    # In next task, officer department matching check will be applied here
    return await complaint_service.get_citizen_complaint(tracking_id, doc["citizen_id"])


@router.post(
    "/{tracking_id}/feedback",
    response_model=FeedbackResponse,
    summary="Submit citizen rating and feedback for a resolved complaint",
)
async def submit_feedback(
    tracking_id: str,
    req: FeedbackCreateRequest,
    citizen: Dict[str, Any] = Depends(require_role("citizen")),
    complaint_service: ComplaintService = Depends(get_complaint_service),
):
    """Allows the citizen owner to submit 1-5 star feedback on a resolved complaint, transitioning it to closed."""
    return await complaint_service.submit_feedback(
        tracking_id=tracking_id,
        citizen_id=citizen["id"],
        req=req,
    )


@router.post(
    "/{tracking_id}/reopen",
    response_model=ReopenResponse,
    summary="Reopen an unresolved complaint",
)
async def reopen_complaint(
    tracking_id: str,
    req: ReopenCreateRequest,
    background_tasks: BackgroundTasks,
    citizen: Dict[str, Any] = Depends(require_role("citizen")),
    complaint_service: ComplaintService = Depends(get_complaint_service),
):
    """Allows the citizen owner to reopen an unresolved grievance with an explanatory reason."""
    return await complaint_service.reopen_complaint(
        tracking_id=tracking_id,
        citizen_id=citizen["id"],
        req=req,
        background_tasks=background_tasks,
    )


@router.get(
    "/media/{file_path:path}",
    summary="Media delivery endpoint for sanitized public evidence images",
)
async def get_media_file(
    file_path: str,
    exp: Optional[int] = Query(None),
    sig: Optional[str] = Query(None),
    user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
    complaint_service: ComplaintService = Depends(get_complaint_service),
):
    """Delivers public sanitized evidence images stored in MongoDB or configured storage.

    Requires either a valid HMAC media signature (for <img> rendering) or an
    authenticated Bearer JWT. Never allows access to private original photos.
    """
    clean_path = normalize_media_key(file_path)
    if clean_path.startswith("private/") or not clean_path.startswith("public/"):
        raise ForbiddenException(
            code="FORBIDDEN",
            message="Access to private or raw evidence files is strictly restricted",
        )

    if not verify_media_signature(clean_path, exp, sig) and user is None:
        raise UnauthorizedException(
            code="UNAUTHORIZED",
            message="Authentication credentials were not provided or invalid",
        )

    try:
        media_bytes = await complaint_service.storage.get_file(clean_path)
    except FileNotFoundError:
        raise NotFoundException(code="NOT_FOUND", message="Requested media file does not exist")
    except ValueError:
        raise ForbiddenException(code="FORBIDDEN", message="Invalid storage path")

    ext = clean_path.rsplit(".", 1)[-1].lower() if "." in clean_path else "jpg"
    media_type = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "webp": "image/webp",
    }.get(ext, "image/jpeg")

    return Response(
        content=media_bytes,
        media_type=media_type,
        headers={
            "Cache-Control": "private, max-age=3600",
            "X-Content-Type-Options": "nosniff",
        },
    )
