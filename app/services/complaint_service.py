import asyncio
import hashlib
import logging
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import imagehash

from app.core.config import settings
from app.core.errors import (
    AppException,
    NotFoundException,
    RateLimitException,
    UnprocessableException,
)
from app.core.utils import create_opaque_id, resolve_opaque_id
from app.models.complaint import (
    CaptureSessionCreateRequest,
    CaptureSessionResponse,
    ComplaintCreateForm,
    ComplaintCreateResponse,
    ComplaintDetailResponse,
    ComplaintListItem,
    ComplaintListResponse,
    FeedbackCreateRequest,
    FeedbackResponse,
    NearbyComplaintItem,
    NearbyComplaintsResponse,
    ReopenCreateRequest,
    ReopenResponse,
    UpvoteResponse,
)
from app.models.evidence import BrowserLocation
from app.repositories.complaint_repository import ComplaintRepository
from app.repositories.service_area_repository import ServiceAreaRepository
from app.services.ai_pipeline_service import AIPipelineService
from app.services.email_service import EmailService
from app.services.evidence_service import EvidenceService, extract_evidence_trust
from app.services.geofence_service import GeofenceService, get_geofence_service
from app.services.place_service import PlaceService
from app.services.routing_service import RoutingService
from app.services.storage.base import StorageService

logger = logging.getLogger("go24.complaint_service")


class ComplaintService:
    """Service orchestrating complaint filing, evidence processing, quotas, and reads."""

    def __init__(
        self,
        complaint_repo: Optional[ComplaintRepository] = None,
        geofence_service: Optional[GeofenceService] = None,
        routing_service: Optional[RoutingService] = None,
        place_service: Optional[PlaceService] = None,
        service_area_repo: Optional[ServiceAreaRepository] = None,
        evidence_service: Optional[EvidenceService] = None,
        email_service: Optional[EmailService] = None,
        storage_service: Optional[StorageService] = None,
        ai_pipeline_service: Optional[AIPipelineService] = None,
    ):
        self.complaint_repo = complaint_repo or ComplaintRepository()
        self.geofence = geofence_service or get_geofence_service()
        self.routing = routing_service or RoutingService()
        self.geocoder = place_service or PlaceService(geofence_service=self.geofence)
        self.service_area_repo = service_area_repo or ServiceAreaRepository()
        self.email_service = email_service or EmailService()

        if evidence_service:
            self.evidence_service = evidence_service
        else:
            from app.services.storage import get_storage_service

            storage = storage_service or get_storage_service()
            self.evidence_service = EvidenceService(storage, self.geofence)

        self.storage = self.evidence_service.storage
        self.ai_pipeline = ai_pipeline_service or AIPipelineService(
            complaint_repo=self.complaint_repo,
            storage_service=self.storage,
        )

    async def create_capture_session(
        self,
        citizen: Dict[str, Any],
        req: CaptureSessionCreateRequest,
    ) -> CaptureSessionResponse:
        """Issues a short-lived single-use capture token bound to a Mysuru complaint pin."""
        citizen_id = citizen["id"]
        if not await self.geofence.is_inside_mysuru(req.pin_lat, req.pin_lng):
            raise UnprocessableException(
                code="OUTSIDE_SERVICE_AREA",
                message="Go-24 currently serves Mysuru only",
                details={"lat": req.pin_lat, "lng": req.pin_lng},
            )

        recent_sessions = await self.complaint_repo.count_recent_capture_sessions(citizen_id, hours=1)
        if recent_sessions >= 30:
            raise RateLimitException(
                retry_after=3600,
                code="CAPTURE_SESSION_RATE_LIMITED",
                message="Too many camera capture sessions created. Please try again later.",
            )

        now = datetime.now(timezone.utc)
        ttl_minutes = settings.EVIDENCE_CAPTURE_SESSION_TTL_MINUTES
        expires_at = now + timedelta(minutes=ttl_minutes)
        session_id = f"cap_{secrets.token_urlsafe(24)}"
        await self.complaint_repo.create_capture_session(
            {
                "session_id": session_id,
                "citizen_id": citizen_id,
                "pin_lat": req.pin_lat,
                "pin_lng": req.pin_lng,
                "created_at": now,
                "expires_at": expires_at,
                "used": False,
                "used_at": None,
            }
        )
        return CaptureSessionResponse(
            session_id=session_id,
            expires_at=expires_at,
            max_age_seconds=ttl_minutes * 60,
        )

    async def _log_evidence_rejection(
        self,
        *,
        citizen_id: str,
        reason_code: str,
        reason_message: str,
        sha256: str,
        form: ComplaintCreateForm,
        phash: Optional[str] = None,
        exif_make: Optional[str] = None,
        exif_model: Optional[str] = None,
        exif_software: Optional[str] = None,
        rules_version: str = "1.0.0",
        signals: Optional[list] = None,
        checks: Optional[Dict[str, str]] = None,
    ) -> None:
        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(days=settings.EVIDENCE_REJECTION_RETENTION_DAYS)
        await self.complaint_repo.record_evidence_rejection(
            {
                "citizen_id": citizen_id,
                "reason_code": reason_code,
                "reason_message": reason_message,
                "sha256": sha256,
                "phash": phash,
                "exif_make": exif_make,
                "exif_model": exif_model,
                "exif_software": exif_software,
                "pin_lat": form.lat,
                "pin_lng": form.lng,
                "browser_lat": form.browser_lat,
                "browser_lng": form.browser_lng,
                "rules_version": rules_version,
                "signals": signals or [],
                "checks": checks or {},
                "created_at": now,
                "expires_at": expires_at,
            }
        )

    async def create_complaint(
        self,
        form: ComplaintCreateForm,
        photo_bytes: bytes,
        filename: str,
        citizen: Dict[str, Any],
        background_tasks: Optional[Any] = None,
        idempotency_key: Optional[str] = None,
    ) -> ComplaintCreateResponse:
        citizen_id = citizen["id"]

        # 0. Check Idempotency Key (prevents duplicate submissions on network retries)
        if idempotency_key:
            clean_key = idempotency_key.strip()
            existing = await self.complaint_repo.find_by_idempotency_key(citizen_id, clean_key)
            if existing:
                logger.info(
                    "Idempotency match found for key %s; returning existing complaint %s",
                    clean_key,
                    existing["tracking_id"],
                )
                dept = await self.routing.get_department_by_code(existing["department_code"])
                dept_name = dept.get("name", existing["department_code"]) if dept else existing["department_code"]
                trust_band = "high"
                if existing.get("evidence"):
                    trust_band = extract_evidence_trust(existing["evidence"][0])["band"] or "high"
                return ComplaintCreateResponse(
                    tracking_id=existing["tracking_id"],
                    status=existing["status"],
                    department=dept_name,
                    trust_band=trust_band,
                    created_at=existing["created_at"],
                )

        # 1. Enforce Daily Quota (10 complaints per day)
        today_count = await self.complaint_repo.count_today_by_citizen(citizen_id)
        if today_count >= settings.DAILY_COMPLAINT_LIMIT:
            raise RateLimitException(
                retry_after=86400,
                code="DAILY_LIMIT_REACHED",
                message=f"Daily limit reached. You can submit up to {settings.DAILY_COMPLAINT_LIMIT} complaints per day.",
                details={"daily_limit": settings.DAILY_COMPLAINT_LIMIT, "count": today_count},
            )

        # 2. Enforce Map Pin Inside Mysuru Geofence
        is_in_mysuru = await self.geofence.is_inside_mysuru(form.lat, form.lng)
        if not is_in_mysuru:
            raise UnprocessableException(
                code="OUTSIDE_SERVICE_AREA",
                message="Go-24 currently serves Mysuru only",
                details={"lat": form.lat, "lng": form.lng},
            )

        # 3. SHA-256 checks & pre-create evidence rejection cap
        sha256 = hashlib.sha256(photo_bytes).hexdigest()
        if await self.complaint_repo.has_identical_sha256_by_citizen(citizen_id, sha256):
            raise UnprocessableException(
                code="DUPLICATE_IMAGE",
                message="You have already submitted this identical image",
            )

        recent_rejections = await self.complaint_repo.count_recent_rejections(citizen_id, hours=24)
        if recent_rejections >= settings.EVIDENCE_DAILY_REJECTION_LIMIT:
            raise RateLimitException(
                retry_after=86400,
                code="EVIDENCE_REJECTION_LIMIT",
                message="Too many rejected photo attempts today. Please wait before trying again with a live camera photo.",
                details={
                    "daily_limit": settings.EVIDENCE_DAILY_REJECTION_LIMIT,
                    "count": recent_rejections,
                },
            )

        repeat_reason_filter = (
            ["AI_GENERATED_IMAGE"] if settings.EVIDENCE_ALLOW_SOCIAL_OR_DOWNLOADED else None
        )
        if await self.complaint_repo.has_rejected_sha256_by_citizen(
            citizen_id, sha256, hours=24, reason_codes=repeat_reason_filter
        ):
            raise UnprocessableException(
                code="PREVIOUSLY_REJECTED_IMAGE",
                message="AI-generated images are not accepted. Please retry and use another image.",
            )

        # 4. Validate optional live capture session before inspecting image
        live_session_valid = False
        if form.capture_session_id:
            session_doc = await self.complaint_repo.get_capture_session(form.capture_session_id)
            if not session_doc or session_doc.get("citizen_id") != citizen_id:
                raise UnprocessableException(
                    code="INVALID_CAPTURE_SESSION",
                    message="Capture session is invalid. Please reload the camera step and take a fresh photo.",
                )
            if session_doc.get("used"):
                raise UnprocessableException(
                    code="CAPTURE_SESSION_USED",
                    message="This camera capture session was already used. Please capture a fresh photo.",
                )
            exp = session_doc.get("expires_at")
            if isinstance(exp, datetime):
                if exp.tzinfo is None:
                    exp = exp.replace(tzinfo=timezone.utc)
                if exp <= datetime.now(timezone.utc):
                    raise UnprocessableException(
                        code="CAPTURE_SESSION_EXPIRED",
                        message="Camera capture session expired. Tap 'Take photo now' to capture a fresh photo.",
                    )
            live_session_valid = True

        # 5. Pre-create evidence gate & CPU image processing (no image bytes saved yet)
        browser_loc = None
        if form.browser_lat is not None and form.browser_lng is not None:
            browser_loc = BrowserLocation(
                lat=form.browser_lat,
                lng=form.browser_lng,
                accuracy_m=form.browser_accuracy,
            )

        try:
            prepared = await self.evidence_service.prepare_for_submission(
                raw_bytes=photo_bytes,
                original_filename=filename,
                map_pin=(form.lat, form.lng),
                browser_location=browser_loc,
                capture_method=form.capture_method,
                capture_session_id=form.capture_session_id,
                live_session_valid=live_session_valid,
            )
        except AppException as exc:
            await self._log_evidence_rejection(
                citizen_id=citizen_id,
                reason_code=exc.code,
                reason_message=exc.message,
                sha256=sha256,
                form=form,
            )
            raise

        if settings.EVIDENCE_POLICY_STRICT and not prepared.outcome.accepted:
            reason_code = prepared.outcome.rejection_code or "EVIDENCE_REJECTED"
            reason_msg = (
                prepared.outcome.rejection_reason
                or "This photo does not meet Go-24 evidence verification rules."
            )
            await self._log_evidence_rejection(
                citizen_id=citizen_id,
                reason_code=reason_code,
                reason_message=reason_msg,
                sha256=sha256,
                phash=prepared.phash,
                exif_make=prepared.exif.make,
                exif_model=prepared.exif.model,
                exif_software=prepared.exif.software,
                rules_version=prepared.outcome.rules_version,
                signals=prepared.outcome.signals,
                checks=prepared.outcome.checks,
                form=form,
            )
            raise UnprocessableException(
                code=reason_code,
                message=reason_msg,
                details={
                    "checks": prepared.outcome.checks,
                    "rules_version": prepared.outcome.rules_version,
                },
            )

        # Pre-create AI civic-issue gate (only for calibrated v06 model with normal-road class):
        # Refuse to create a complaint if the uploaded photo shows NO road damage / garbage / civic issue.
        if (settings.AI_PROVIDER or "").strip().lower() in ("v06", "v06_road_defect") and settings.AI_ENABLED:
            try:
                from app.services.ai.base import AISkippedError
                from app.services.ai.factory import get_ai_provider

                ai_provider = get_ai_provider()
                if ai_provider is not None:
                    ai_check = await ai_provider.analyse(photo_bytes, claimed_category=form.category)
                    if ai_check.is_civic_issue is False:
                        no_issue_msg = (
                            "No civic issue detected in this photo. Please upload a clear photo "
                            "showing actual road damage (pothole/crack) or garbage, or proceed with another complaint."
                        )
                        await self._log_evidence_rejection(
                            citizen_id=citizen_id,
                            reason_code="NO_CIVIC_ISSUE_DETECTED",
                            reason_message=no_issue_msg,
                            sha256=sha256,
                            phash=prepared.phash,
                            form=form,
                        )
                        raise UnprocessableException(
                            code="NO_CIVIC_ISSUE_DETECTED",
                            message=no_issue_msg,
                            details={
                                "fine_category": ai_check.fine_category,
                                "defect_presence_status": ai_check.defect_presence_status,
                                "relevance_reason": ai_check.relevance_reason,
                                "model_version": ai_check.model_version,
                            },
                        )
            except UnprocessableException:
                raise
            except AISkippedError:
                pass
            except Exception as exc:
                logger.warning("Pre-create AI issue gate skipped due to error: %s", exc)

        # Reject near-identical non-camera re-uploads of recently rejected images
        if prepared.outcome.capture_path != "camera_original":
            rejected_phashes = await self.complaint_repo.list_recent_rejected_phashes_by_citizen(
                citizen_id,
                hours=24,
                reason_codes=(
                    ["AI_GENERATED_IMAGE"] if settings.EVIDENCE_ALLOW_SOCIAL_OR_DOWNLOADED else None
                ),
            )
            try:
                cur_ph = imagehash.hex_to_hash(prepared.phash)
                for r_hex in rejected_phashes:
                    try:
                        if (cur_ph - imagehash.hex_to_hash(r_hex)) <= settings.EVIDENCE_REPEAT_REJECTION_PHASH_DISTANCE:
                            msg = (
                                "AI-generated images are not accepted. Please retry and use another image."
                                if settings.EVIDENCE_ALLOW_SOCIAL_OR_DOWNLOADED
                                else "This image matches a recently rejected upload. Please take a fresh photo of the issue."
                            )
                            await self._log_evidence_rejection(
                                citizen_id=citizen_id,
                                reason_code="PREVIOUSLY_REJECTED_IMAGE",
                                reason_message=msg,
                                sha256=sha256,
                                phash=prepared.phash,
                                form=form,
                            )
                            raise UnprocessableException(
                                code="PREVIOUSLY_REJECTED_IMAGE",
                                message=msg,
                            )
                    except UnprocessableException:
                        raise
                    except Exception:
                        continue
            except UnprocessableException:
                raise
            except Exception:
                pass

        # Atomically consume capture session BEFORE persisting bytes or complaint
        if live_session_valid and form.capture_session_id:
            consumed = await self.complaint_repo.consume_capture_session(
                form.capture_session_id, citizen_id
            )
            if not consumed:
                raise UnprocessableException(
                    code="INVALID_CAPTURE_SESSION",
                    message="Capture session expired or was already used. Please capture a fresh photo.",
                )

        is_duplicate_hash = await self.complaint_repo.has_identical_sha256_by_others(citizen_id, sha256)

        # 6. Near-duplicate pHash check against existing accepted complaints (200m / 30 days)
        is_duplicate_phash = False
        try:
            current_phash = imagehash.hex_to_hash(prepared.phash)
            nearby_phashes = await self.complaint_repo.find_recent_nearby_phash(
                form.lat, form.lng, radius_meters=200.0, days=30
            )
            for existing_hex in nearby_phashes:
                try:
                    existing_hash = imagehash.hex_to_hash(existing_hex)
                    if (current_phash - existing_hash) <= 6:
                        is_duplicate_phash = True
                        break
                except Exception:
                    continue
        except Exception as exc:
            logger.debug("Could not run pHash near-duplicate check: %s", exc)

        # 7. Department Routing & Reverse Geocoding
        dept = await self.routing.route_complaint(form.category)
        try:
            geo = await self.geocoder.reverse_geocode(form.lat, form.lng)
        except Exception as exc:
            logger.warning("Geocoding failed; continuing with fallback: %s", exc)
            geo = {"locality": "", "city": "Mysuru", "pincode": ""}

        # Locality resolution: prefer server place lookup, fallback to client hint
        resolved_locality = geo.get("locality") or (form.locality.strip() if form.locality else "")

        # Pincode resolution: prefer server lookup, fallback to client pincode only if allow-listed
        resolved_pincode = geo.get("pincode") or ""
        if not resolved_pincode and form.pincode:
            candidate_pincode = form.pincode.strip()
            if await self.service_area_repo.is_pincode_allowed(candidate_pincode):
                resolved_pincode = candidate_pincode

        department_code = dept["code"]
        department_name = dept.get("name", department_code)
        department_email = dept.get("email")

        # 8. Store approved image bytes
        evidence_item = await self.evidence_service.finalize_prepared_evidence(
            prepared,
            is_duplicate_hash=is_duplicate_hash,
            is_duplicate_phash=is_duplicate_phash,
        )

        now = datetime.now(timezone.utc)

        # 7. Construct Document
        complaint_doc: Dict[str, Any] = {
            "citizen_id": citizen_id,
            "category": form.category,
            "department_code": department_code,
            "ward_id": None,
            "jurisdiction": None,
            "description": form.description or "",
            "location": {
                "type": "Point",
                "coordinates": [form.lng, form.lat],  # GeoJSON standard [lng, lat]
            },
            "locality": resolved_locality,
            "pincode": resolved_pincode,
            "status": "submitted",
            "priority": "normal",
            "severity": "pending",
            "severity_rank": 0,
            "category_mismatch": False,
            "duplicate_of": None,
            "possible_duplicate_of": getattr(form, "possible_duplicate_of", None),
            "upvotes": 0,
            "evidence": [evidence_item.model_dump()],
            "after_evidence": [],
            "status_history": [
                {
                    "from": None,
                    "to": "submitted",
                    "by": citizen_id,
                    "role": "citizen",
                    "note": "Complaint filed by citizen",
                    "at": now,
                }
            ],
            "messages": [],
            "feedback": None,
            "privacy_policy_version": citizen.get("policy_version", settings.POLICY_VERSION),
            "idempotency_key": idempotency_key.strip() if idempotency_key else None,
            "citizen_last_viewed_at": now,
            "created_at": now,
            "updated_at": now,
        }

        # 8. Save with collision retry
        saved = await self.complaint_repo.create_complaint(complaint_doc)
        tracking_id = saved["tracking_id"]
        public_url = self.storage.get_url(evidence_item.key_public)

        # 9. Queue Background Emails
        if background_tasks:
            if department_email:
                background_tasks.add_task(
                    self.email_service.send_complaint_filed_department_email,
                    to_email=department_email,
                    tracking_id=tracking_id,
                    category=form.category,
                    locality=geo.get("locality", "Mysuru"),
                    lat=form.lat,
                    lng=form.lng,
                    photo_url=public_url,
                    trust_band=evidence_item.trust.band,
                    flags=evidence_item.trust.flags,
                )
            if citizen.get("email"):
                background_tasks.add_task(
                    self.email_service.send_complaint_filed_citizen_email,
                    to_email=citizen["email"],
                    tracking_id=tracking_id,
                    language=citizen.get("language", "en"),
                )

        # 10. Queue Background AI Vision Analysis, Duplicate Clustering & Priority Scoring
        from app.services.clustering.master_complaint_service import (
            safe_process_complaint_clustering,
        )
        from app.services.priority.priority_service import safe_calculate_complaint_priority

        if background_tasks:
            background_tasks.add_task(self.ai_pipeline.run_ai_analysis_task, tracking_id)
            background_tasks.add_task(safe_process_complaint_clustering, tracking_id)
            background_tasks.add_task(safe_calculate_complaint_priority, tracking_id)
        else:
            asyncio.create_task(self.ai_pipeline.run_ai_analysis_task(tracking_id))
            asyncio.create_task(safe_process_complaint_clustering(tracking_id))
            asyncio.create_task(safe_calculate_complaint_priority(tracking_id))

        return ComplaintCreateResponse(
            tracking_id=tracking_id,
            status=saved["status"],
            department=department_name,
            trust_band=evidence_item.trust.band,
            created_at=saved["created_at"],
        )

    async def list_citizen_complaints(
        self,
        citizen_id: str,
        page: int = 1,
        page_size: int = 20,
        status: Optional[str] = None,
        from_date: Optional[datetime] = None,
        to_date: Optional[datetime] = None,
    ) -> ComplaintListResponse:
        skip = (page - 1) * page_size
        items, total = await self.complaint_repo.list_for_citizen(
            citizen_id=citizen_id,
            status=status,
            from_date=from_date,
            to_date=to_date,
            skip=skip,
            limit=page_size,
        )

        result_items = []
        for it in items:
            updated_at = it.get("updated_at")
            last_viewed = it.get("citizen_last_viewed_at")
            has_unread = False
            if updated_at and last_viewed:
                if updated_at > last_viewed:
                    # Mark unread if the latest action was by an officer
                    history = it.get("status_history", [])
                    messages = it.get("messages", [])
                    last_hist_role = history[-1].get("role") if history else None
                    last_msg_role = messages[-1].get("from_role") if messages else None
                    if last_hist_role != "citizen" or last_msg_role == "officer":
                        has_unread = True
            elif updated_at and not last_viewed:
                has_unread = True

            result_items.append(
                ComplaintListItem(
                    tracking_id=it["tracking_id"],
                    category=it["category"],
                    department_code=it["department_code"],
                    locality=it.get("locality"),
                    pincode=it.get("pincode"),
                    status=it["status"],
                    has_unread_update=has_unread,
                    created_at=it["created_at"],
                    updated_at=it.get("updated_at"),
                )
            )

        return ComplaintListResponse(
            items=result_items,
            page=page,
            page_size=page_size,
            total=total,
        )

    async def get_citizen_complaint(
        self, tracking_id: str, citizen_id: str
    ) -> Optional[ComplaintDetailResponse]:
        """Returns complaint details strictly scoped to owner. Returns None if not found or unauthorized."""
        doc = await self.complaint_repo.get_by_tracking_id_for_citizen(tracking_id, citizen_id)
        if not doc:
            return None

        # Mark citizen updates as seen upon opening the details view
        await self.complaint_repo.touch_citizen_viewed(tracking_id, citizen_id)

        # Build public photo URL (never leak original raw photo or private key)
        public_url = ""
        evidence_list = doc.get("evidence", [])
        if evidence_list:
            key_public = evidence_list[0].get("key_public")
            if key_public:
                public_url = self.storage.get_url(key_public)

        after_url = None
        after_list = doc.get("after_evidence", [])
        if after_list and after_list[0].get("key_public"):
            after_url = self.storage.get_url(after_list[0]["key_public"])

        return ComplaintDetailResponse(
            tracking_id=doc["tracking_id"],
            category=doc["category"],
            department_code=doc["department_code"],
            description=doc.get("description", ""),
            location=doc.get("location", {}),
            locality=doc.get("locality"),
            pincode=doc.get("pincode"),
            status=doc["status"],
            public_photo_url=public_url,
            status_history=doc.get("status_history", []),
            messages=doc.get("messages", []),
            after_photo_url=after_url,
            feedback=doc.get("feedback"),
            has_unread_update=False,
            created_at=doc["created_at"],
            updated_at=doc["updated_at"],
        )

    async def submit_feedback(
        self,
        tracking_id: str,
        citizen_id: str,
        req: FeedbackCreateRequest,
    ) -> FeedbackResponse:
        """Submits citizen feedback for a resolved complaint and closes it."""
        doc = await self.complaint_repo.get_by_tracking_id_for_citizen(tracking_id, citizen_id)
        if not doc:
            raise NotFoundException(
                code="NOT_FOUND",
                message=f"Complaint with tracking ID '{tracking_id}' was not found",
            )

        if doc.get("status") != "resolved":
            raise AppException(
                code="INVALID_TRANSITION",
                message=f"Feedback can only be submitted for resolved complaints (current status: '{doc.get('status')}')",
                status_code=409,
            )

        if doc.get("feedback"):
            raise AppException(
                code="FEEDBACK_ALREADY_SUBMITTED",
                message="Feedback has already been recorded for this complaint",
                status_code=409,
            )

        updated = await self.complaint_repo.submit_feedback(
            tracking_id=tracking_id,
            citizen_id=citizen_id,
            rating=req.rating,
            comment=(req.comment or "").strip(),
        )
        if not updated:
            current = await self.complaint_repo.get_by_tracking_id_for_citizen(tracking_id, citizen_id)
            raise AppException(
                code="INVALID_TRANSITION",
                message=f"Cannot submit feedback: complaint status is now '{current.get('status') if current else 'unknown'}'",
                status_code=409,
            )

        return FeedbackResponse(
            tracking_id=tracking_id,
            status="closed",
            feedback=updated["feedback"],
        )

    async def reopen_complaint(
        self,
        tracking_id: str,
        citizen_id: str,
        req: ReopenCreateRequest,
        background_tasks: Optional[Any] = None,
    ) -> ReopenResponse:
        """Reopens a resolved complaint with an explanatory reason and notifies department."""
        doc = await self.complaint_repo.get_by_tracking_id_for_citizen(tracking_id, citizen_id)
        if not doc:
            raise NotFoundException(
                code="NOT_FOUND",
                message=f"Complaint with tracking ID '{tracking_id}' was not found",
            )

        if doc.get("status") != "resolved":
            raise AppException(
                code="INVALID_TRANSITION",
                message=f"Only resolved complaints can be reopened (current status: '{doc.get('status')}')",
                status_code=409,
            )

        clean_reason = req.reason.strip()
        updated = await self.complaint_repo.reopen_complaint(
            tracking_id=tracking_id,
            citizen_id=citizen_id,
            reason=clean_reason,
        )
        if not updated:
            current = await self.complaint_repo.get_by_tracking_id_for_citizen(tracking_id, citizen_id)
            raise AppException(
                code="INVALID_TRANSITION",
                message=f"Cannot reopen complaint: status is now '{current.get('status') if current else 'unknown'}'",
                status_code=409,
            )

        # Notify the department via background email
        if background_tasks:
            dept = await self.routing.get_department_by_code(updated.get("department_code", ""))
            dept_email = dept.get("email") if dept else None
            if dept_email:
                background_tasks.add_task(
                    self.email_service.send_complaint_reopened_email,
                    to_email=dept_email,
                    tracking_id=tracking_id,
                    category=updated.get("category", "civic issue"),
                    reason=clean_reason,
                )

        return ReopenResponse(
            tracking_id=tracking_id,
            status="reopened",
            note=clean_reason,
        )

    async def find_nearby_duplicates(
        self,
        lat: float,
        lng: float,
        category: str,
        citizen_id: Optional[str] = None,
    ) -> NearbyComplaintsResponse:
        """Finds open complaints within 50m and returns privacy-preserving opaque projections."""
        nearby_pairs = await self.complaint_repo.find_nearby_open_complaints(
            lat=lat,
            lng=lng,
            category=category,
            exclude_citizen_id=citizen_id,
            radius_meters=settings.UPVOTE_RADIUS_METERS,
        )

        items = []
        for doc, dist in nearby_pairs:
            opaque_id = create_opaque_id(doc["tracking_id"])
            bucket = "under_25m" if dist <= 25.0 else "25m_to_50m"
            ev_list = doc.get("evidence", [])
            pub_key = ev_list[0].get("key_public") if ev_list else None
            photo_url = self.storage.get_url(pub_key) if pub_key else None

            items.append(
                NearbyComplaintItem(
                    opaque_id=opaque_id,
                    category=doc["category"],
                    status=doc["status"],
                    distance_bucket=bucket,
                    upvotes=doc.get("upvotes", 0),
                    public_photo_url=photo_url,
                    created_at=doc["created_at"],
                )
            )

        return NearbyComplaintsResponse(items=items, count=len(items))

    async def upvote_nearby_complaint(
        self, opaque_id: str, citizen_id: str
    ) -> UpvoteResponse:
        """Resolves opaque_id to tracking_id and records the citizen upvote."""
        tracking_id = resolve_opaque_id(opaque_id)
        if not tracking_id:
            raise UnprocessableException(
                code="INVALID_OPAQUE_ID",
                message="The nearby complaint reference is invalid or has expired",
            )

        updated = await self.complaint_repo.upvote_complaint(
            tracking_id=tracking_id,
            citizen_id=citizen_id,
        )
        return UpvoteResponse(
            opaque_id=opaque_id,
            upvotes=updated.get("upvotes", 0),
            message="Upvote recorded successfully",
        )
