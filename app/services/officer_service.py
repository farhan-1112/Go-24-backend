import hashlib
import io
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import magic
from PIL import Image

from app.core.errors import AppException, NotFoundException
from app.core.utils import haversine_distance_meters, parse_ist_date_range
from app.db.mongo import get_auth_db
from app.models.officer import (
    OfficerAfterPhotoResponse,
    OfficerCitizenInfo,
    OfficerComplaintDetailResponse,
    OfficerComplaintListResponse,
    OfficerComplaintSummaryItem,
    OfficerEvidenceDetail,
    OfficerStatusUpdateRequest,
)
from app.repositories.complaint_repository import ComplaintRepository
from app.services.email_service import EmailService
from app.services.evidence_integrity import (
    assess_image_quality,
    calculate_evidence_integrity_score,
    screen_manipulation,
    verify_duplicate_evidence,
    verify_gps_location,
    verify_metadata_originality,
    verify_stored_bytes_sha256,
)
from app.services.evidence_service import extract_evidence_trust
from app.services.geofence_service import get_geofence_service
from app.services.storage import StorageService, get_storage_service

logger = logging.getLogger("go24.officer_service")

# India Standard Time is UTC +05:30
IST_OFFSET = timezone(timedelta(hours=5, minutes=30))

# Valid status transitions per PRD Section 11.8
VALID_TRANSITIONS: Dict[str, List[str]] = {
    "submitted": ["under_review", "rejected"],
    "under_review": ["in_progress", "rejected", "forwarded"],
    "in_progress": ["resolved", "reopened", "rejected", "forwarded"],
    "resolved": ["closed", "reopened"],
    "reopened": ["under_review", "in_progress", "rejected"],
    "closed": ["reopened"],
    "rejected": ["reopened"],
}


# Re-export canonical IST parser from core.utils for backwards compatibility with callers/tests.


class OfficerService:
    """Business logic for municipal department officer operations."""

    def __init__(
        self,
        complaint_repo: Optional[ComplaintRepository] = None,
        storage: Optional[StorageService] = None,
        email_service: Optional[EmailService] = None,
    ):
        self.complaint_repo = complaint_repo or ComplaintRepository()
        self.storage = storage or get_storage_service()
        self.email_service = email_service or EmailService()

    async def list_complaints(
        self,
        officer_dept: str,
        page: int = 1,
        page_size: int = 20,
        status: Optional[str] = None,
        severity: Optional[str] = None,
        category_mismatch: Optional[bool] = None,
        trust_band: Optional[str] = None,
        pincode: Optional[str] = None,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
        q: Optional[str] = None,
        sort_by: str = "newest",
    ) -> OfficerComplaintListResponse:
        """Retrieves paginated, filtered complaints strictly scoped to officer's department."""
        utc_from, utc_to = parse_ist_date_range(from_date, to_date)
        skip = (page - 1) * page_size

        docs, total = await self.complaint_repo.list_for_department(
            department_code=officer_dept,
            status=status,
            severity=severity,
            category_mismatch=category_mismatch,
            trust_band=trust_band,
            pincode=pincode,
            from_date=utc_from,
            to_date=utc_to,
            search_query=q,
            sort_by=sort_by,
            skip=skip,
            limit=page_size,
        )

        items = []
        for doc in docs:
            # Extract first evidence preview if available
            evidence_list = doc.get("evidence", [])
            first_ev = evidence_list[0] if evidence_list else {}
            public_key = first_ev.get("key_public")
            photo_url = self.storage.get_url(public_key) if public_key else None
            ai_status = (first_ev.get("ai") or {}).get("status")
            trust_info = extract_evidence_trust(first_ev)

            items.append(
                OfficerComplaintSummaryItem(
                    tracking_id=doc["tracking_id"],
                    category=doc["category"],
                    department_code=doc["department_code"],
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
            total=total,
        )

    async def get_complaint_detail(
        self, tracking_id: str, officer_dept: str
    ) -> OfficerComplaintDetailResponse:
        """Retrieves a single complaint with full evidence breakdown and minimal citizen exposure."""
        doc = await self.complaint_repo.get_by_tracking_id_for_department(
            tracking_id=tracking_id,
            department_code=officer_dept,
        )
        if not doc:
            raise NotFoundException(
                code="NOT_FOUND",
                message=f"Complaint with tracking ID '{tracking_id}' was not found",
            )

        # Resolve citizen info from auth database (Display name and language only per user decision)
        auth_db = get_auth_db()
        citizen_id = doc.get("citizen_id")
        citizen_info = OfficerCitizenInfo(name="Citizen", language="en")
        try:
            from bson import ObjectId

            cit_doc = await auth_db.citizens.find_one({"_id": ObjectId(citizen_id)})
            if cit_doc:
                citizen_info = OfficerCitizenInfo(
                    name=cit_doc.get("full_name", "Citizen"),
                    language=cit_doc.get("language", "en"),
                )
        except Exception as exc:
            logger.debug("Could not load citizen details for %s: %s", citizen_id, exc)

        # Primary evidence mapping
        evidence_detail = None
        evidence_list = doc.get("evidence", [])
        first_ev = evidence_list[0] if evidence_list else {}
        if evidence_list:
            ev = evidence_list[0]
            public_key = ev.get("key_public")
            trust_info = extract_evidence_trust(ev)
            policy_doc = ev.get("policy") if isinstance(ev.get("policy"), dict) else None
            exif_doc = ev.get("exif") if isinstance(ev.get("exif"), dict) else {}
            browser_doc = (
                ev.get("browser_location")
                if isinstance(ev.get("browser_location"), dict)
                else {}
            )

            coords = (doc.get("location") or {}).get("coordinates") or []
            pin_lat = coords[1] if len(coords) >= 2 else None
            pin_lng = coords[0] if len(coords) >= 2 else None

            gps_dist = policy_doc.get("gps_distance_m") if policy_doc else None
            if (
                gps_dist is None
                and pin_lat is not None
                and pin_lng is not None
                and isinstance(exif_doc.get("gps"), list)
                and len(exif_doc["gps"]) >= 2
            ):
                gps_dist = haversine_distance_meters(
                    (pin_lat, pin_lng),
                    (exif_doc["gps"][0], exif_doc["gps"][1]),
                )

            browser_dist = policy_doc.get("browser_distance_m") if policy_doc else None
            if (
                browser_dist is None
                and pin_lat is not None
                and pin_lng is not None
                and browser_doc.get("lat") is not None
                and browser_doc.get("lng") is not None
            ):
                browser_dist = haversine_distance_meters(
                    (pin_lat, pin_lng),
                    (browser_doc["lat"], browser_doc["lng"]),
                )

            policy_checks = (
                policy_doc.get("checks")
                if policy_doc and isinstance(policy_doc.get("checks"), dict)
                else None
            )
            sanitized_exif = (
                {
                    "make": exif_doc.get("make"),
                    "model": exif_doc.get("model"),
                    "captured_at": exif_doc.get("captured_at"),
                    "offset_source": exif_doc.get("offset_source"),
                    "software": exif_doc.get("software"),
                    "has_gps": bool(exif_doc.get("gps")),
                }
                if exif_doc
                else None
            )

            evidence_detail = OfficerEvidenceDetail(
                public_url=self.storage.get_url(public_key) if public_key else None,
                trust_score=trust_info["score"],
                trust_band=trust_info["band"],
                flags=trust_info["flags"],
                breakdown=trust_info["breakdown"],
                checks=policy_checks or trust_info["checks"],
                policy=policy_doc,
                capture_method=ev.get("capture_method"),
                received_at=ev.get("received_at") or doc.get("created_at"),
                exif=sanitized_exif,
                gps_distance_m=round(gps_dist, 1) if gps_dist is not None else None,
                browser_distance_m=round(browser_dist, 1) if browser_dist is not None else None,
                sha256=ev.get("sha256"),
                integrity_report=ev.get("integrity_report"),
                manual_review=ev.get("manual_review"),
            )

        # After-photo mapping
        after_photo_url = None
        after_list = doc.get("after_evidence", [])
        if after_list:
            last_after = after_list[-1]
            after_key = last_after.get("key_public")
            if after_key:
                after_photo_url = self.storage.get_url(after_key)

        try:
            ai_feedback_doc = await self.complaint_repo.get_latest_ai_feedback(tracking_id)
        except Exception:
            ai_feedback_doc = None

        return OfficerComplaintDetailResponse(
            tracking_id=doc["tracking_id"],
            category=doc["category"],
            department_code=doc["department_code"],
            description=doc.get("description", ""),
            location=doc.get("location", {"type": "Point", "coordinates": [0.0, 0.0]}),
            locality=doc.get("locality"),
            pincode=doc.get("pincode"),
            status=doc["status"],
            severity=doc.get("severity", "pending"),
            severity_rank=doc.get("severity_rank", 0),
            category_mismatch=doc.get("category_mismatch", False),
            upvotes=doc.get("upvotes", 0),
            possible_duplicate_of=doc.get("possible_duplicate_of"),
            master_complaint_id=doc.get("master_complaint_id"),
            ai=first_ev.get("ai") if first_ev else None,
            ai_feedback=ai_feedback_doc,
            citizen=citizen_info,
            evidence=evidence_detail,
            after_photo_url=after_photo_url,
            status_history=doc.get("status_history", []),
            messages=doc.get("messages", []),
            created_at=doc["created_at"],
            updated_at=doc["updated_at"],
        )

    async def update_status(
        self,
        tracking_id: str,
        officer_dept: str,
        officer_user: Dict[str, Any],
        req: OfficerStatusUpdateRequest,
        background_tasks: Any = None,
    ) -> OfficerComplaintDetailResponse:
        """Transitions complaint status atomically with transition table validation and concurrency lock."""
        doc = await self.complaint_repo.get_by_tracking_id_for_department(
            tracking_id=tracking_id,
            department_code=officer_dept,
        )
        if not doc:
            raise NotFoundException(
                code="NOT_FOUND",
                message=f"Complaint with tracking ID '{tracking_id}' was not found",
            )

        current_status = doc.get("status", "submitted")

        # 1. Validate transition table
        allowed = VALID_TRANSITIONS.get(current_status, [])
        if req.to_status not in allowed:
            raise AppException(
                code="INVALID_TRANSITION",
                message=f"Cannot transition complaint status from '{current_status}' to '{req.to_status}'",
                status_code=409,
            )

        # 2. Rejection requires a mandatory explanation note
        note_text = (req.note or "").strip()
        if req.to_status == "rejected" and not note_text:
            raise AppException(
                code="NOTE_REQUIRED",
                message="A justification note is strictly required when rejecting a complaint",
                status_code=422,
            )

        # 3. Resolution requires an after-photo proof (P1 requirement)
        if req.to_status == "resolved" and not doc.get("after_evidence"):
            raise AppException(
                code="AFTER_PHOTO_REQUIRED",
                message="An after-photo is required before resolving a complaint",
                status_code=422,
            )

        # 3b. Forwarded requires target agency name and note (P1 requirement)
        jurisdiction_val = None
        if req.to_status == "forwarded":
            agency = (req.agency_name or "").strip()
            if not agency:
                raise AppException(
                    code="AGENCY_REQUIRED",
                    message="An agency name is strictly required when forwarding a complaint to another agency",
                    status_code=422,
                )
            if not note_text:
                raise AppException(
                    code="NOTE_REQUIRED",
                    message="A justification note is strictly required when forwarding a complaint",
                    status_code=422,
                )
            jurisdiction_val = agency
            note_text = f"Forwarded to {agency}: {note_text}"

        # 4. Create history entry
        now = datetime.now(timezone.utc)
        officer_name = officer_user.get("name") or officer_user.get("full_name") or "Department Officer"
        history_entry = {
            "from": current_status,
            "to": req.to_status,
            "by": f"{officer_name} ({officer_dept})",
            "role": "officer",
            "note": note_text,
            "at": now,
        }

        # 5. Atomic conditional update (optimistic concurrency)
        expected_status = req.from_status or current_status
        updated_doc = await self.complaint_repo.update_status_atomic(
            tracking_id=tracking_id,
            department_code=officer_dept,
            new_status=req.to_status,
            history_entry=history_entry,
            expected_status=expected_status,
            jurisdiction=jurisdiction_val,
        )
        if not updated_doc:
            raise AppException(
                code="CONCURRENT_UPDATE_CONFLICT",
                message="Complaint status was modified by another officer. Please refresh.",
                status_code=409,
            )

        # 6. Queue citizen notification email
        if background_tasks:
            try:
                auth_db = get_auth_db()
                from bson import ObjectId

                cit = await auth_db.citizens.find_one({"_id": ObjectId(doc["citizen_id"])})
                if cit and cit.get("email"):
                    background_tasks.add_task(
                        self.email_service.send_status_update_email,
                        to_email=cit["email"],
                        tracking_id=tracking_id,
                        new_status=req.to_status,
                        note=note_text,
                        language=cit.get("language", "en"),
                    )
            except Exception as exc:
                logger.warning("Could not queue status email to citizen: %s", exc)

        return await self.get_complaint_detail(tracking_id, officer_dept)

    async def add_message(
        self,
        tracking_id: str,
        officer_dept: str,
        officer_user: Dict[str, Any],
        text: str,
        background_tasks: Any = None,
    ) -> Dict[str, Any]:
        """Appends a message from the officer and notifies the citizen."""
        doc = await self.complaint_repo.get_by_tracking_id_for_department(
            tracking_id=tracking_id,
            department_code=officer_dept,
        )
        if not doc:
            raise NotFoundException(
                code="NOT_FOUND",
                message=f"Complaint with tracking ID '{tracking_id}' was not found",
            )

        now = datetime.now(timezone.utc)
        officer_name = officer_user.get("name") or "Department Officer"
        message_entry = {
            "from_role": "officer",
            "from": f"{officer_name} ({officer_dept})",
            "text": text.strip(),
            "at": now,
        }

        await self.complaint_repo.add_message(
            tracking_id=tracking_id,
            department_code=officer_dept,
            message_entry=message_entry,
        )

        # Queue citizen email notification
        if background_tasks:
            try:
                auth_db = get_auth_db()
                from bson import ObjectId

                cit = await auth_db.citizens.find_one({"_id": ObjectId(doc["citizen_id"])})
                if cit and cit.get("email"):
                    background_tasks.add_task(
                        self.email_service.send_officer_message_email,
                        to_email=cit["email"],
                        tracking_id=tracking_id,
                        message_text=text.strip(),
                        language=cit.get("language", "en"),
                    )
            except Exception as exc:
                logger.warning("Could not queue officer message email: %s", exc)

        return message_entry

    async def upload_after_photo(
        self,
        tracking_id: str,
        officer_dept: str,
        photo_bytes: bytes,
        filename: str,
    ) -> OfficerAfterPhotoResponse:
        """Sanitizes and stores after-resolution evidence photo."""
        doc = await self.complaint_repo.get_by_tracking_id_for_department(
            tracking_id=tracking_id,
            department_code=officer_dept,
        )
        if not doc:
            raise NotFoundException(
                code="NOT_FOUND",
                message=f"Complaint with tracking ID '{tracking_id}' was not found",
            )

        # 1. Size check (max 10MB)
        if len(photo_bytes) > 10 * 1024 * 1024:
            raise AppException(
                code="FILE_TOO_LARGE",
                message="After-photo exceeds maximum allowed size of 10MB",
                status_code=413,
            )

        # 2. Magic signature check
        mime = magic.from_buffer(photo_bytes, mime=True)
        if mime not in {"image/jpeg", "image/png", "image/webp"}:
            raise AppException(
                code="UNSUPPORTED_FILE",
                message="After-photo must be a valid JPEG, PNG, or WebP image",
                status_code=415,
            )

        # 3. Pillow decode, strip metadata, resize
        try:
            with Image.open(io.BytesIO(photo_bytes)) as img:
                img.verify()

            with Image.open(io.BytesIO(photo_bytes)) as img:
                if img.mode not in ("RGB", "L"):
                    img = img.convert("RGB")
                elif img.mode == "L":
                    img = img.convert("RGB")

                # Downscale to max 1600px width/height
                img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                width, height = img.size

                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=80, optimize=True)
                clean_bytes = buf.getvalue()
        except Exception as exc:
            raise AppException(
                code="UNSUPPORTED_FILE",
                message=f"Could not safely process after-photo image: {exc}",
                status_code=415,
            )

        # 4. Save to public storage area
        now = datetime.now(timezone.utc)
        sha256_hash = hashlib.sha256(clean_bytes).hexdigest()
        key_public = await self.storage.save_file(clean_bytes, "public", "jpg")

        after_item = {
            "key_public": key_public,
            "sha256": sha256_hash,
            "mime_type": "image/jpeg",
            "file_size": len(clean_bytes),
            "width": width,
            "height": height,
            "created_at": now,
        }

        await self.complaint_repo.add_after_photo(
            tracking_id=tracking_id,
            department_code=officer_dept,
            after_evidence_item=after_item,
        )

        public_url = self.storage.get_url(key_public)
        return OfficerAfterPhotoResponse(
            after_photo_url=public_url,
            tracking_id=tracking_id,
        )

    async def submit_ai_feedback(
        self,
        *,
        tracking_id: str,
        officer_dept: str,
        officer_user: Dict[str, Any],
        req: Any,
    ):
        """Stores officer verification of AI category prediction without citizen identity."""
        from app.models.officer import OfficerAIFeedbackResponse
        from app.repositories.audit_repository import AuditRepository

        doc = await self.complaint_repo.get_by_tracking_id_for_department(
            tracking_id=tracking_id,
            department_code=officer_dept,
        )
        if not doc:
            raise NotFoundException(
                code="NOT_FOUND",
                message=f"Complaint with tracking ID '{tracking_id}' was not found",
            )

        evidence_list = doc.get("evidence") or []
        first_ev = evidence_list[0] if evidence_list else {}
        ai_block = first_ev.get("ai") or {}
        predicted_category = ai_block.get("category")
        predicted_confidence = ai_block.get("category_confidence")

        corrected_category = req.corrected_category
        if not corrected_category:
            if req.is_correct and predicted_category:
                corrected_category = predicted_category
            else:
                raise AppException(
                    code="AI_PREDICTION_MISSING",
                    message="No completed AI category prediction to confirm; provide corrected_category",
                    status_code=422,
                )

        officer_id = str(
            officer_user.get("_id")
            or officer_user.get("user_id")
            or officer_user.get("sub")
            or "officer"
        )
        now = datetime.now(timezone.utc)
        from app.services.ai.self_learning_service import SUPPORTED_COARSE_MAP, SelfLearningService

        coarse_cat = SUPPORTED_COARSE_MAP.get(corrected_category, "other")
        saved = await self.complaint_repo.upsert_ai_feedback(
            tracking_id=doc["tracking_id"],
            officer_id=officer_id,
            payload={
                "evidence_public_key": first_ev.get("key_public"),
                "claimed_category": doc.get("category"),
                "predicted_category": predicted_category,
                "predicted_confidence": predicted_confidence,
                "model_version": ai_block.get("model_version"),
                "dataset_hash": ai_block.get("dataset_hash"),
                "is_correct": req.is_correct,
                "corrected_category": coarse_cat,
                "corrected_severity": req.corrected_severity,
                "privacy_policy_version": doc.get("privacy_policy_version"),
                "updated_at": now,
            },
        )

        # Append-only trusted feedback record with duplicate & conflict checks
        sl_doc: Dict[str, Any] = {}
        try:
            sl_doc = await SelfLearningService().record_officer_feedback(
                tracking_id=doc["tracking_id"],
                complaint_id=str(doc.get("_id") or doc["tracking_id"]),
                officer_id=officer_id,
                original_image_reference=first_ev.get("key_public"),
                original_ai_category=predicted_category,
                original_ai_severity=ai_block.get("severity"),
                original_confidence=predicted_confidence,
                model_version=ai_block.get("model_version"),
                dataset_hash=ai_block.get("dataset_hash"),
                is_correct=req.is_correct,
                feedback_type=getattr(req, "feedback_type", None),
                corrected_category=corrected_category,
                corrected_severity=req.corrected_severity,
                officer_notes=getattr(req, "officer_notes", None),
            )
        except Exception as exc:
            logger.warning("Failed to record self-learning officer_ai_feedback for %s: %s", tracking_id, exc)

        try:
            await AuditRepository().log_event(
                actor_id=officer_id,
                actor_role=str(officer_user.get("role") or "officer"),
                actor_email=officer_user.get("email"),
                action="officer.ai_feedback_submitted",
                target_type="complaint",
                target_id=doc["tracking_id"],
                details={
                    "is_correct": req.is_correct,
                    "predicted_category": predicted_category,
                    "corrected_category": corrected_category,
                    "corrected_severity": req.corrected_severity,
                    "verification_status": sl_doc.get("verification_status"),
                    "model_version": ai_block.get("model_version"),
                },
            )
        except Exception as exc:
            logger.warning("Failed to write AI feedback audit log for %s: %s", tracking_id, exc)

        return OfficerAIFeedbackResponse(
            tracking_id=saved["tracking_id"],
            feedback_id=sl_doc.get("feedback_id"),
            is_correct=saved["is_correct"],
            feedback_type=sl_doc.get("feedback_type") or getattr(req, "feedback_type", None),
            corrected_category=corrected_category,
            corrected_severity=saved.get("corrected_severity"),
            officer_notes=sl_doc.get("officer_notes"),
            verification_status=sl_doc.get("verification_status"),
            training_status=sl_doc.get("training_status"),
            predicted_category=saved.get("predicted_category"),
            predicted_confidence=saved.get("predicted_confidence"),
            model_version=saved.get("model_version"),
            dataset_hash=saved.get("dataset_hash"),
            evidence_public_key=saved.get("evidence_public_key"),
            updated_at=saved["updated_at"],
        )

    async def verify_evidence_integrity(
        self,
        *,
        tracking_id: str,
        officer_dept: str,
    ) -> Dict[str, Any]:
        """Runs live 6-component verification INCLUDING retrieval-time SHA-256 tamper check."""
        doc = await self.complaint_repo.get_by_tracking_id_for_department(
            tracking_id=tracking_id,
            department_code=officer_dept,
        )
        if not doc:
            raise NotFoundException(
                code="NOT_FOUND",
                message=f"Complaint with tracking ID '{tracking_id}' was not found",
            )
        evidence_list = doc.get("evidence") or []
        if not evidence_list:
            raise NotFoundException(code="NO_EVIDENCE", message="No evidence file attached to this complaint.")

        ev = evidence_list[0]
        original_key = ev.get("key_original")
        original_hash = ev.get("sha256")
        retrieved_bytes: Optional[bytes] = None
        retrieval_err: Optional[str] = None
        if original_key:
            try:
                retrieved_bytes = await self.storage.get_file(original_key)
            except Exception as exc:
                retrieval_err = type(exc).__name__
        else:
            retrieval_err = "missing_storage_key"

        crypto_res = verify_stored_bytes_sha256(
            original_hash=original_hash,
            retrieved_bytes=retrieved_bytes,
            error=retrieval_err,
        )

        # Evaluate quality, manipulation, metadata, GPS, and duplicate check on retrieved bytes
        import asyncio

        if retrieved_bytes is not None:
            quality_res = await asyncio.to_thread(assess_image_quality, retrieved_bytes)
            manip_res = await asyncio.to_thread(
                screen_manipulation, retrieved_bytes, mime=str(ev.get("mime") or "image/jpeg")
            )
        else:
            quality_res = {
                "status": "NOT AVAILABLE",
                "score": None,
                "quality_warnings": [],
                "explanation": "Original image unavailable for quality assessment.",
            }
            manip_res = {
                "status": "NOT AVAILABLE",
                "score": None,
                "manipulation_screening_completed": False,
                "suspicious_editing_indicators": [],
                "forensic_risk_level": "unknown",
                "screening_explanation": "Original image unavailable for manipulation screening.",
            }

        exif_doc = ev.get("exif") if isinstance(ev.get("exif"), dict) else {}
        policy_doc = ev.get("policy") if isinstance(ev.get("policy"), dict) else {}
        browser_doc = ev.get("browser_location") if isinstance(ev.get("browser_location"), dict) else {}
        coords = (doc.get("location") or {}).get("coordinates") or []
        pin_lat = coords[1] if len(coords) >= 2 else None
        pin_lng = coords[0] if len(coords) >= 2 else None
        exif_gps = exif_doc.get("gps") if isinstance(exif_doc.get("gps"), list) else []
        img_lat = exif_gps[0] if len(exif_gps) >= 2 else None
        img_lng = exif_gps[1] if len(exif_gps) >= 2 else None

        meta_res = verify_metadata_originality(
            exif_make=exif_doc.get("make"),
            exif_model=exif_doc.get("model"),
            exif_software=exif_doc.get("software"),
            captured_at=exif_doc.get("captured_at"),
            offset_source=exif_doc.get("offset_source"),
            has_gps=img_lat is not None and img_lng is not None,
            width=quality_res.get("width") or None,
            height=quality_res.get("height") or None,
            declared_capture_source=str(ev.get("capture_method") or "unknown"),
            verified_capture_path=policy_doc.get("capture_path"),
        )

        geofence = get_geofence_service()
        check_lat = img_lat if img_lat is not None else browser_doc.get("lat")
        check_lng = img_lng if img_lng is not None else browser_doc.get("lng")
        inside_boundary: Optional[bool] = None
        if check_lat is not None and check_lng is not None:
            try:
                inside_boundary = await geofence.is_inside_mysuru(float(check_lat), float(check_lng))
            except Exception:
                inside_boundary = None

        gps_res = verify_gps_location(
            image_lat=img_lat,
            image_lng=img_lng,
            complaint_lat=pin_lat,
            complaint_lng=pin_lng,
            browser_lat=browser_doc.get("lat"),
            browser_lng=browser_doc.get("lng"),
            browser_accuracy_m=browser_doc.get("accuracy_m"),
            inside_service_boundary=inside_boundary,
            boundary_source_available=inside_boundary is not None,
        )

        # Cross-complaint SHA-256 & pHash check (excludes this complaint, zero citizen PII)
        exact_match_ref: Optional[str] = None
        candidates: List[Dict[str, Any]] = []
        try:
            col = self.complaint_repo.col
            if original_hash:
                dup_doc = await col.find_one(
                    {"tracking_id": {"$ne": tracking_id}, "evidence.sha256": original_hash},
                    {"_id": 0, "tracking_id": 1},
                )
                if dup_doc:
                    exact_match_ref = dup_doc.get("tracking_id")
            if not exact_match_ref and ev.get("phash"):
                rows = (
                    await col.find(
                        {"tracking_id": {"$ne": tracking_id}, "evidence.phash": {"$type": "string"}},
                        {"_id": 0, "tracking_id": 1, "evidence.phash": 1},
                    )
                    .limit(200)
                    .to_list(length=200)
                )
                for r in rows:
                    r_ev = (r.get("evidence") or [{}])[0]
                    if r_ev.get("phash"):
                        candidates.append({"tracking_id": r.get("tracking_id"), "phash": r_ev["phash"]})
        except Exception as exc:
            logger.debug("Duplicate candidate lookup degraded: %s", type(exc).__name__)

        dup_res = verify_duplicate_evidence(
            sha256=original_hash or "",
            phash_hex=ev.get("phash"),
            exact_match_ref=exact_match_ref,
            candidate_phashes=candidates,
        )

        report = calculate_evidence_integrity_score(
            metadata_verification=meta_res,
            gps_verification=gps_res,
            duplicate_verification=dup_res,
            manipulation_screening=manip_res,
            quality_assessment=quality_res,
            cryptographic_integrity=crypto_res,
        )

        await self.complaint_repo.col.update_one(
            {"tracking_id": tracking_id},
            {"$set": {"evidence.0.integrity_report": report}},
        )

        return {
            "tracking_id": tracking_id,
            "integrity_report": report,
            "manual_review": ev.get("manual_review"),
        }

    async def submit_evidence_review(
        self,
        *,
        tracking_id: str,
        officer_dept: str,
        officer_user: Dict[str, Any],
        decision: str,
        note: str,
    ) -> Dict[str, Any]:
        """Records an audited officer manual evidence verification review."""
        from app.repositories.audit_repository import AuditRepository

        doc = await self.complaint_repo.get_by_tracking_id_for_department(
            tracking_id=tracking_id,
            department_code=officer_dept,
        )
        if not doc:
            raise NotFoundException(
                code="NOT_FOUND",
                message=f"Complaint with tracking ID '{tracking_id}' was not found",
            )

        now = datetime.now(timezone.utc)
        officer_id = str(officer_user.get("id") or officer_user.get("_id") or officer_user.get("sub") or "officer")
        review_doc = {
            "decision": decision,
            "note": note.strip()[:500],
            "officer_id": officer_id,
            "officer_name": officer_user.get("name") or "Officer",
            "reviewed_at": now.isoformat(),
        }

        await self.complaint_repo.col.update_one(
            {"tracking_id": tracking_id},
            {"$set": {"evidence.0.manual_review": review_doc, "updated_at": now}},
        )

        try:
            await AuditRepository().log_event(
                actor_id=officer_id,
                actor_role=str(officer_user.get("role") or "officer"),
                actor_email=officer_user.get("email"),
                action="officer.evidence_manual_review",
                target_type="complaint",
                target_id=tracking_id,
                details={"decision": decision},
            )
        except Exception as exc:
            logger.warning("Failed to audit evidence review for %s: %s", tracking_id, exc)

        return {"tracking_id": tracking_id, "manual_review": review_doc}

    async def get_or_compute_unified_assessment(
        self,
        *,
        tracking_id: str,
        officer_dept: str,
        force_recompute: bool = False,
    ) -> Dict[str, Any]:
        """Consolidates all 4 existing module outputs into a single deterministic assessment.

        Strictly preserves original module outputs (`evidence.0.ai`, `evidence.0.integrity_report`,
        `master_complaints`, `priority`). Versioned reassessment stores prior versions in
        `unified_assessment_history` and guards against stale concurrent overwrites.
        """
        from app.services.unified_decision_engine import UnifiedComplaintDecisionEngine

        doc = await self.complaint_repo.get_by_tracking_id_for_department(
            tracking_id=tracking_id,
            department_code=officer_dept,
        )
        if not doc:
            raise NotFoundException(
                code="NOT_FOUND",
                message=f"Complaint with tracking ID '{tracking_id}' was not found",
            )

        existing = doc.get("unified_complaint_assessment")
        if isinstance(existing, dict) and not force_recompute:
            return {
                "tracking_id": tracking_id,
                "unified_complaint_assessment": existing,
                "history_count": len(doc.get("unified_assessment_history") or []),
            }

        ev0 = (doc.get("evidence") or [{}])[0] if doc.get("evidence") else {}
        ai_block = ev0.get("ai") if isinstance(ev0.get("ai"), dict) else None
        integrity_block = (
            ev0.get("integrity_report") if isinstance(ev0.get("integrity_report"), dict) else None
        )
        priority_block = doc.get("priority") if isinstance(doc.get("priority"), dict) else None

        # Lookup duplicate cluster / master complaint context cleanly (non-PII counts only)
        dup_block: Optional[Dict[str, Any]] = None
        master_id = doc.get("master_complaint_id")
        if master_id:
            try:
                from app.db.mongodb import get_complaints_db

                mc_col = get_complaints_db().master_complaints
                mc = await mc_col.find_one({"master_complaint_id": master_id})
                if mc:
                    dup_block = {
                        "master_complaint_id": master_id,
                        "total_report_count": mc.get("total_report_count", 1),
                        "unique_reporting_citizen_count": mc.get("unique_reporting_citizen_count"),
                        "current_status": mc.get("current_status"),
                        "duplicate_status": (
                            "confirmed_multi_report"
                            if int(mc.get("total_report_count") or 1) >= 2
                            else "unique"
                        ),
                        "model_version": "clustering-v1",
                        "updated_at": (
                            mc.get("updated_at").isoformat()
                            if hasattr(mc.get("updated_at"), "isoformat")
                            else mc.get("updated_at")
                        ),
                    }
                else:
                    dup_block = {
                        "master_complaint_id": master_id,
                        "total_report_count": 1,
                        "duplicate_status": "unique",
                        "model_version": "clustering-v1",
                    }
            except Exception as exc:
                logger.debug("Master complaint lookup failed for %s: %s", master_id, exc)
                dup_block = None
        elif isinstance(doc.get("duplicate_detection"), dict):
            dup_block = doc["duplicate_detection"]
        else:
            dup_block = {
                "master_complaint_id": None,
                "total_report_count": 1,
                "unique_reporting_citizen_count": 1,
                "duplicate_status": "unique",
                "model_version": "clustering-v1",
            }

        prev_version = int(existing.get("assessment_version") or 0) if isinstance(existing, dict) else 0
        next_version = prev_version + 1
        now = datetime.now(timezone.utc)

        engine = UnifiedComplaintDecisionEngine()
        assessment = engine.evaluate(
            complaint_id=tracking_id,
            complaint_category=doc.get("category"),
            vision_result=ai_block,
            evidence_integrity=integrity_block,
            duplicate_result=dup_block,
            priority_result=priority_block,
            assessment_version=next_version,
            generated_at=now,
        )

        # Optimistic concurrency guard: only persist if no newer version raced ahead
        update_filter: Dict[str, Any] = {"tracking_id": tracking_id}
        if prev_version > 0:
            update_filter["unified_complaint_assessment.assessment_version"] = prev_version
        else:
            update_filter["unified_complaint_assessment"] = {"$exists": False}

        update_ops: Dict[str, Any] = {
            "$set": {
                "unified_complaint_assessment": assessment,
                "updated_at": now,
            }
        }
        if isinstance(existing, dict):
            superseded = {
                "final_assessment_id": existing.get("final_assessment_id"),
                "assessment_version": prev_version,
                "final_assessment_status": existing.get("final_assessment_status"),
                "recommendation_code": existing.get("recommendation_code"),
                "generated_at": existing.get("generated_at"),
                "superseded_at": now.isoformat(),
            }
            update_ops["$push"] = {
                "unified_assessment_history": {
                    "$each": [superseded],
                    "$slice": -20,
                }
            }

        res = await self.complaint_repo.col.update_one(update_filter, update_ops)
        if res.matched_count == 0:
            # Another concurrent reassessment won; return the latest stored assessment
            latest = await self.complaint_repo.get_by_tracking_id_for_department(
                tracking_id=tracking_id,
                department_code=officer_dept,
            )
            if latest and isinstance(latest.get("unified_complaint_assessment"), dict):
                return {
                    "tracking_id": tracking_id,
                    "unified_complaint_assessment": latest["unified_complaint_assessment"],
                    "history_count": len(latest.get("unified_assessment_history") or []),
                }

        history_count = (len(doc.get("unified_assessment_history") or []) + (1 if isinstance(existing, dict) else 0))
        return {
            "tracking_id": tracking_id,
            "unified_complaint_assessment": assessment,
            "history_count": min(history_count, 20),
        }
