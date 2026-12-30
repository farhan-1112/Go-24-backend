import logging
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import pymongo
from pymongo.errors import DuplicateKeyError

from app.core.config import settings
from app.core.errors import (
    ConflictException,
    NotFoundException,
    RateLimitException,
    UnprocessableException,
)
from app.core.utils import haversine_distance_meters
from app.db.mongo import get_complaints_db

logger = logging.getLogger("go24.complaint_repo")

# 32-character unambiguous alphabet (excludes 0, O, 1, I)
TRACKING_ID_ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"


def generate_tracking_id() -> str:
    """Generates a random, unguessable tracking ID: GO24-MYS-XXXXXX"""
    random_suffix = "".join(secrets.choice(TRACKING_ID_ALPHABET) for _ in range(6))
    return f"GO24-MYS-{random_suffix}"


class ComplaintRepository:
    """Repository handling all MongoDB operations for the complaints collection."""

    def __init__(self, db=None):
        self._db = db

    @property
    def col(self):
        db = self._db if self._db is not None else get_complaints_db()
        return db.complaints

    @property
    def upvotes_col(self):
        db = self._db if self._db is not None else get_complaints_db()
        return db.complaint_upvotes

    @property
    def ai_feedback_col(self):
        db = self._db if self._db is not None else get_complaints_db()
        return db.ai_feedback

    @property
    def capture_sessions_col(self):
        db = self._db if self._db is not None else get_complaints_db()
        return db.capture_sessions

    @property
    def evidence_rejections_col(self):
        db = self._db if self._db is not None else get_complaints_db()
        return db.evidence_rejections

    async def create_capture_session(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        await self.capture_sessions_col.insert_one(doc)
        return doc

    async def count_recent_capture_sessions(self, citizen_id: str, hours: int = 1) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        return await self.capture_sessions_col.count_documents(
            {"citizen_id": citizen_id, "created_at": {"$gte": cutoff}}
        )

    async def get_capture_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        return await self.capture_sessions_col.find_one({"session_id": session_id})

    async def consume_capture_session(
        self, session_id: str, citizen_id: str, now: Optional[datetime] = None
    ) -> Optional[Dict[str, Any]]:
        """Atomically consumes a single-use unexpired capture session for the given citizen."""
        ts = now or datetime.now(timezone.utc)
        return await self.capture_sessions_col.find_one_and_update(
            {
                "session_id": session_id,
                "citizen_id": citizen_id,
                "used": False,
                "expires_at": {"$gt": ts},
            },
            {"$set": {"used": True, "used_at": ts}},
            return_document=pymongo.ReturnDocument.BEFORE,
        )

    async def record_evidence_rejection(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        await self.evidence_rejections_col.insert_one(doc)
        return doc

    async def count_recent_rejections(self, citizen_id: str, hours: int = 24) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        return await self.evidence_rejections_col.count_documents(
            {"citizen_id": citizen_id, "created_at": {"$gte": cutoff}}
        )

    async def has_rejected_sha256_by_citizen(
        self,
        citizen_id: str,
        sha256: str,
        hours: int = 24,
        reason_codes: Optional[List[str]] = None,
    ) -> bool:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        query: Dict[str, Any] = {
            "citizen_id": citizen_id,
            "sha256": sha256,
            "created_at": {"$gte": cutoff},
        }
        if reason_codes:
            query["reason_code"] = {"$in": reason_codes}
        doc = await self.evidence_rejections_col.find_one(query, {"_id": 1})
        return doc is not None

    async def list_recent_rejected_phashes_by_citizen(
        self,
        citizen_id: str,
        hours: int = 24,
        reason_codes: Optional[List[str]] = None,
    ) -> List[str]:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        query: Dict[str, Any] = {
            "citizen_id": citizen_id,
            "created_at": {"$gte": cutoff},
            "phash": {"$type": "string"},
        }
        if reason_codes:
            query["reason_code"] = {"$in": reason_codes}
        cursor = self.evidence_rejections_col.find(query, {"phash": 1})
        hashes: List[str] = []
        async for doc in cursor:
            if doc.get("phash"):
                hashes.append(doc["phash"])
        return hashes

    async def create_complaint(self, doc: Dict[str, Any], max_retries: int = 5) -> Dict[str, Any]:
        """Inserts a new complaint with automatic collision retry on tracking_id."""
        for attempt in range(1, max_retries + 1):
            if "tracking_id" not in doc or attempt > 1:
                doc["tracking_id"] = generate_tracking_id()

            now = datetime.now(timezone.utc)
            doc["created_at"] = doc.get("created_at") or now
            doc["updated_at"] = doc.get("updated_at") or now

            try:
                await self.col.insert_one(doc)
                return doc
            except DuplicateKeyError as exc:
                if "tracking_id" in str(exc) and attempt < max_retries:
                    logger.warning("Tracking ID collision on %s; retrying...", doc["tracking_id"])
                    continue
                raise

        raise RuntimeError("Failed to generate unique tracking ID after retries")

    async def count_today_by_citizen(self, citizen_id: str) -> int:
        """Counts complaints submitted by a citizen within the rolling 24-hour window."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
        return await self.col.count_documents(
            {
                "citizen_id": citizen_id,
                "created_at": {"$gte": cutoff},
            }
        )

    async def has_identical_sha256_by_citizen(self, citizen_id: str, sha256: str) -> bool:
        """Checks if this specific citizen has already submitted an identical image."""
        doc = await self.col.find_one(
            {
                "citizen_id": citizen_id,
                "evidence.sha256": sha256,
            }
        )
        return doc is not None

    async def has_identical_sha256_by_others(self, citizen_id: str, sha256: str) -> bool:
        """Checks if any other citizen has submitted an identical image."""
        doc = await self.col.find_one(
            {
                "citizen_id": {"$ne": citizen_id},
                "evidence.sha256": sha256,
            }
        )
        return doc is not None

    async def find_recent_nearby_phash(
        self, lat: float, lng: float, radius_meters: float = 200.0, days: int = 30
    ) -> List[str]:
        """Finds perceptual hashes of complaints filed within radius_meters over the past N days."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        # Earth radius in meters
        earth_radius = 6378100.0
        max_radians = radius_meters / earth_radius

        query: Dict[str, Any] = {
            "created_at": {"$gte": cutoff},
            "location": {
                "$geoWithin": {
                    "$centerSphere": [[lng, lat], max_radians],
                }
            },
        }

        phashes = []
        try:
            cursor = self.col.find(query, {"evidence.phash": 1})
            async for doc in cursor:
                for ev in doc.get("evidence", []):
                    h = ev.get("phash")
                    if h:
                        phashes.append(h)
        except Exception as exc:
            logger.debug("Geo query error or not supported by mock: %s", exc)

        return phashes

    async def list_for_citizen(
        self,
        citizen_id: str,
        status: Optional[str] = None,
        from_date: Optional[datetime] = None,
        to_date: Optional[datetime] = None,
        skip: int = 0,
        limit: int = 20,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Retrieves paginated complaints strictly scoped to citizen_id."""
        query: Dict[str, Any] = {"citizen_id": citizen_id}
        if status:
            query["status"] = status

        if from_date or to_date:
            date_filter: Dict[str, Any] = {}
            if from_date:
                date_filter["$gte"] = from_date
            if to_date:
                date_filter["$lte"] = to_date
            query["created_at"] = date_filter

        total = await self.col.count_documents(query)
        cursor = self.col.find(query).sort("created_at", pymongo.DESCENDING).skip(skip).limit(limit)
        items = await cursor.to_list(length=limit)
        return items, total

    async def get_by_tracking_id_for_citizen(
        self, tracking_id: str, citizen_id: str
    ) -> Optional[Dict[str, Any]]:
        """Finds a single complaint by tracking_id strictly scoped to citizen_id (prevents IDOR)."""
        return await self.col.find_one(
            {
                "tracking_id": tracking_id.upper().strip(),
                "citizen_id": citizen_id,
            }
        )

    async def get_by_tracking_id_unscoped(self, tracking_id: str) -> Optional[Dict[str, Any]]:
        """Unscoped lookup for department officers and administrators."""
        return await self.col.find_one({"tracking_id": tracking_id.upper().strip()})

    async def list_for_department(
        self,
        department_code: str,
        status: Optional[str] = None,
        severity: Optional[str] = None,
        category_mismatch: Optional[bool] = None,
        trust_band: Optional[str] = None,
        pincode: Optional[str] = None,
        from_date: Optional[datetime] = None,
        to_date: Optional[datetime] = None,
        search_query: Optional[str] = None,
        sort_by: str = "newest",
        skip: int = 0,
        limit: int = 20,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Retrieves paginated complaints strictly scoped to officer's department."""
        query: Dict[str, Any] = {"department_code": department_code.upper()}

        if status:
            query["status"] = status
        if severity:
            query["severity"] = severity
        if category_mismatch is not None:
            query["category_mismatch"] = category_mismatch
        if trust_band:
            query.setdefault("$and", []).append(
                {
                    "$or": [
                        {"evidence.trust.band": trust_band},
                        {"evidence.trust_band": trust_band},
                    ]
                }
            )
        if pincode:
            query["pincode"] = pincode

        if from_date or to_date:
            date_filter: Dict[str, Any] = {}
            if from_date:
                date_filter["$gte"] = from_date
            if to_date:
                date_filter["$lte"] = to_date
            query["created_at"] = date_filter

        if search_query:
            import re

            clean_q = search_query.strip()
            safe_q = re.escape(clean_q)
            if clean_q.upper().startswith("GO24-"):
                query["tracking_id"] = {"$regex": f"^{re.escape(clean_q.upper())}", "$options": "i"}
            else:
                query.setdefault("$and", []).append(
                    {
                        "$or": [
                            {"tracking_id": {"$regex": safe_q, "$options": "i"}},
                            {"description": {"$regex": safe_q, "$options": "i"}},
                            {"locality": {"$regex": safe_q, "$options": "i"}},
                            {"pincode": {"$regex": safe_q, "$options": "i"}},
                        ]
                    }
                )

        sort_criteria = [("created_at", pymongo.DESCENDING)]
        if sort_by == "oldest":
            sort_criteria = [("created_at", pymongo.ASCENDING)]
        elif sort_by == "trust_desc":
            sort_criteria = [
                ("evidence.0.trust.score", pymongo.DESCENDING),
                ("evidence.0.trust_score", pymongo.DESCENDING),
                ("created_at", pymongo.DESCENDING),
            ]
        elif sort_by == "trust_asc":
            sort_criteria = [
                ("evidence.0.trust.score", pymongo.ASCENDING),
                ("evidence.0.trust_score", pymongo.ASCENDING),
                ("created_at", pymongo.DESCENDING),
            ]
        elif sort_by == "severity":
            sort_criteria = [("severity_rank", pymongo.DESCENDING), ("created_at", pymongo.DESCENDING)]
        elif sort_by == "upvotes":
            sort_criteria = [("upvotes", pymongo.DESCENDING), ("created_at", pymongo.DESCENDING)]

        total = await self.col.count_documents(query)
        cursor = self.col.find(query).sort(sort_criteria).skip(skip).limit(limit)
        items = await cursor.to_list(length=limit)
        return items, total

    async def get_by_tracking_id_for_department(
        self, tracking_id: str, department_code: str
    ) -> Optional[Dict[str, Any]]:
        """Finds a complaint strictly scoped to the officer's department."""
        return await self.col.find_one(
            {
                "tracking_id": tracking_id.upper().strip(),
                "department_code": department_code.upper(),
            }
        )

    async def update_status_atomic(
        self,
        tracking_id: str,
        department_code: Optional[str],
        new_status: str,
        history_entry: Dict[str, Any],
        expected_status: Optional[str] = None,
        after_evidence_item: Optional[Dict[str, Any]] = None,
        jurisdiction: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Atomically transitions status with optimistic concurrency control.

        Returns the updated document, or None if the expected status does not match.
        """
        now = datetime.now(timezone.utc)
        filter_query: Dict[str, Any] = {
            "tracking_id": tracking_id.upper().strip(),
        }
        if department_code:
            filter_query["department_code"] = department_code.upper()
        if expected_status:
            filter_query["status"] = expected_status

        update_ops: Dict[str, Any] = {
            "$set": {
                "status": new_status,
                "updated_at": now,
            },
            "$push": {
                "status_history": history_entry,
            },
        }
        if jurisdiction is not None:
            update_ops["$set"]["jurisdiction"] = jurisdiction
        if after_evidence_item:
            update_ops["$push"]["after_evidence"] = after_evidence_item

        return await self.col.find_one_and_update(
            filter_query,
            update_ops,
            return_document=pymongo.ReturnDocument.AFTER,
        )

    async def add_message(
        self,
        tracking_id: str,
        department_code: str,
        message_entry: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Appends a message to the complaint thread."""
        now = datetime.now(timezone.utc)
        return await self.col.find_one_and_update(
            {
                "tracking_id": tracking_id.upper().strip(),
                "department_code": department_code.upper(),
            },
            {
                "$push": {"messages": message_entry},
                "$set": {"updated_at": now},
            },
            return_document=pymongo.ReturnDocument.AFTER,
        )

    async def add_after_photo(
        self,
        tracking_id: str,
        department_code: str,
        after_evidence_item: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Appends an after-resolution photo to the complaint."""
        now = datetime.now(timezone.utc)
        return await self.col.find_one_and_update(
            {
                "tracking_id": tracking_id.upper().strip(),
                "department_code": department_code.upper(),
            },
            {
                "$push": {"after_evidence": after_evidence_item},
                "$set": {"updated_at": now},
            },
            return_document=pymongo.ReturnDocument.AFTER,
        )

    async def find_by_idempotency_key(
        self, citizen_id: str, idempotency_key: str
    ) -> Optional[Dict[str, Any]]:
        """Finds existing complaint submitted by citizen with the same idempotency key."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
        return await self.col.find_one(
            {
                "citizen_id": citizen_id,
                "idempotency_key": idempotency_key.strip(),
                "created_at": {"$gte": cutoff},
            }
        )

    async def submit_feedback(
        self, tracking_id: str, citizen_id: str, rating: int, comment: str
    ) -> Optional[Dict[str, Any]]:
        """Atomically closes a resolved complaint and records citizen feedback.

        Ensures atomic conditional match on status == 'resolved' and feedback not existing.
        """
        now = datetime.now(timezone.utc)
        feedback_doc = {
            "rating": rating,
            "comment": comment,
            "submitted_at": now,
        }
        history_entry = {
            "from": "resolved",
            "to": "closed",
            "by": citizen_id,
            "role": "citizen",
            "note": f"Feedback submitted: {rating} stars" + (f" - {comment}" if comment else ""),
            "at": now,
        }
        return await self.col.find_one_and_update(
            {
                "tracking_id": tracking_id.upper().strip(),
                "citizen_id": citizen_id,
                "status": "resolved",
                "feedback": None,
            },
            {
                "$set": {
                    "status": "closed",
                    "feedback": feedback_doc,
                    "updated_at": now,
                    "citizen_last_viewed_at": now,
                },
                "$push": {
                    "status_history": history_entry,
                },
            },
            return_document=pymongo.ReturnDocument.AFTER,
        )

    async def reopen_complaint(
        self, tracking_id: str, citizen_id: str, reason: str
    ) -> Optional[Dict[str, Any]]:
        """Atomically moves a resolved complaint back to reopened with citizen reason note."""
        now = datetime.now(timezone.utc)
        history_entry = {
            "from": "resolved",
            "to": "reopened",
            "by": citizen_id,
            "role": "citizen",
            "note": reason,
            "at": now,
        }
        return await self.col.find_one_and_update(
            {
                "tracking_id": tracking_id.upper().strip(),
                "citizen_id": citizen_id,
                "status": "resolved",
            },
            {
                "$set": {
                    "status": "reopened",
                    "updated_at": now,
                    "citizen_last_viewed_at": now,
                },
                "$push": {
                    "status_history": history_entry,
                },
            },
            return_document=pymongo.ReturnDocument.AFTER,
        )

    async def touch_citizen_viewed(self, tracking_id: str, citizen_id: str) -> None:
        """Updates citizen_last_viewed_at timestamp to mark unread updates as seen."""
        now = datetime.now(timezone.utc)
        await self.col.update_one(
            {
                "tracking_id": tracking_id.upper().strip(),
                "citizen_id": citizen_id,
            },
            {"$set": {"citizen_last_viewed_at": now}},
        )

    async def update_ai_analysis_result(
        self,
        tracking_id: str,
        ai_block: Dict[str, Any],
        severity: str,
        severity_rank: int,
        category_mismatch: bool,
        trust_score_doc: Optional[Dict[str, Any]] = None,
        audit_entry: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Atomically updates AI analysis fields on a complaint.

        Uses targeted atomic operations on 'evidence.0.ai', 'severity', 'severity_rank',
        'category_mismatch', and optionally 'evidence.0.trust'. Never replaces the whole document,
        preventing any race condition if an officer concurrently modified status or assignments.
        """
        now = datetime.now(timezone.utc)
        set_ops: Dict[str, Any] = {
            "evidence.0.ai": ai_block,
            "severity": severity,
            "severity_rank": severity_rank,
            "category_mismatch": category_mismatch,
            "updated_at": now,
        }
        if trust_score_doc:
            set_ops["evidence.0.trust"] = trust_score_doc

        update_ops: Dict[str, Any] = {"$set": set_ops}
        if audit_entry:
            update_ops["$push"] = {"audit_log": audit_entry}

        return await self.col.find_one_and_update(
            {"tracking_id": tracking_id.upper().strip()},
            update_ops,
            return_document=pymongo.ReturnDocument.AFTER,
        )

    async def find_nearby_open_complaints(
        self,
        lat: float,
        lng: float,
        category: str,
        exclude_citizen_id: Optional[str] = None,
        radius_meters: float = 50.0,
        limit: int = 5,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Finds open complaints within radius_meters for duplicate check & upvoting."""
        earth_radius = 6378100.0
        max_radians = radius_meters / earth_radius

        open_statuses = ["submitted", "under_review", "in_progress", "reopened"]
        query: Dict[str, Any] = {
            "status": {"$in": open_statuses},
            "category": category,
            "location": {
                "$geoWithin": {
                    "$centerSphere": [[lng, lat], max_radians],
                }
            },
        }
        if exclude_citizen_id:
            query["citizen_id"] = {"$ne": exclude_citizen_id}

        try:
            cursor = self.col.find(query).limit(limit * 2)
            docs = await cursor.to_list(length=limit * 2)
        except (NotImplementedError, Exception) as exc:
            logger.debug("Geo query fallback triggered: %s", exc)
            fallback_query: Dict[str, Any] = {
                "status": {"$in": open_statuses},
                "category": category,
            }
            if exclude_citizen_id:
                fallback_query["citizen_id"] = {"$ne": exclude_citizen_id}
            cursor = self.col.find(fallback_query).limit(50)
            docs = await cursor.to_list(length=50)

        results = []
        for doc in docs:
            coords = doc.get("location", {}).get("coordinates", [lng, lat])
            doc_lng, doc_lat = coords[0], coords[1]
            dist = haversine_distance_meters((lat, lng), (doc_lat, doc_lng))
            if dist <= radius_meters:
                results.append((doc, dist))

        results.sort(key=lambda x: x[1])
        return results[:limit]

    async def upvote_complaint(
        self, tracking_id: str, citizen_id: str
    ) -> Dict[str, Any]:
        """Atomically records a citizen upvote and increments complaint upvotes counter."""
        clean_id = tracking_id.upper().strip()
        doc = await self.col.find_one({"tracking_id": clean_id})
        if not doc:
            raise NotFoundException(
                code="NOT_FOUND",
                message=f"Complaint with tracking ID '{clean_id}' was not found",
            )

        # 1. Citizen cannot upvote their own complaint
        if str(doc.get("citizen_id")) == str(citizen_id):
            raise UnprocessableException(
                code="CANNOT_UPVOTE_OWN_COMPLAINT",
                message="Citizens cannot upvote their own complaints",
            )

        # 2. Only active open complaints can be upvoted
        open_statuses = {"submitted", "under_review", "in_progress", "reopened"}
        if doc.get("status") not in open_statuses:
            raise UnprocessableException(
                code="COMPLAINT_NOT_OPEN",
                message="Upvoting is only allowed on active, open complaints",
            )

        # 3. Check daily upvote limit per citizen (rolling 24h)
        cutoff_24h = datetime.now(timezone.utc) - timedelta(hours=24)
        daily_count = await self.upvotes_col.count_documents(
            {"citizen_id": citizen_id, "created_at": {"$gte": cutoff_24h}}
        )
        if daily_count >= settings.UPVOTE_DAILY_LIMIT:
            raise RateLimitException(
                retry_after=86400,
                code="UPVOTE_DAILY_LIMIT_EXCEEDED",
                message=f"Daily upvote limit reached ({settings.UPVOTE_DAILY_LIMIT} per day)",
            )

        # 4. Check if already upvoted by this citizen
        existing_vote = await self.upvotes_col.find_one(
            {"complaint_id": clean_id, "citizen_id": citizen_id}
        )
        if existing_vote:
            raise ConflictException(
                code="ALREADY_UPVOTED",
                message="You have already upvoted this complaint",
            )

        # 5. Atomic insert into complaint_upvotes collection
        now = datetime.now(timezone.utc)
        try:
            await self.upvotes_col.insert_one(
                {
                    "complaint_id": clean_id,
                    "citizen_id": citizen_id,
                    "created_at": now,
                }
            )
        except DuplicateKeyError:
            raise ConflictException(
                code="ALREADY_UPVOTED",
                message="You have already upvoted this complaint",
            )

        # 6. Atomically increment counter on complaint document
        updated = await self.col.find_one_and_update(
            {"tracking_id": clean_id},
            {
                "$inc": {"upvotes": 1},
                "$set": {"updated_at": now},
            },
            return_document=pymongo.ReturnDocument.AFTER,
        )
        return updated

    async def list_for_admin(
        self,
        department_code: Optional[str] = None,
        unassigned_only: bool = False,
        status: Optional[str] = None,
        severity: Optional[str] = None,
        category_mismatch: Optional[bool] = None,
        from_date: Optional[datetime] = None,
        to_date: Optional[datetime] = None,
        search: Optional[str] = None,
        sort_by: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> Dict[str, Any]:
        """Lists complaints across all departments with full administrative filtering."""
        query: Dict[str, Any] = {}

        if unassigned_only:
            query["department_code"] = "ADMIN_UNASSIGNED"
        elif department_code:
            query["department_code"] = department_code.upper()

        if status:
            query["status"] = status
        if severity:
            query["severity"] = severity
        if category_mismatch is not None:
            query["category_mismatch"] = category_mismatch

        if from_date or to_date:
            time_filter: Dict[str, Any] = {}
            if from_date:
                time_filter["$gte"] = from_date
            if to_date:
                time_filter["$lte"] = to_date
            query["created_at"] = time_filter

        if search:
            query["tracking_id"] = {"$regex": search.strip(), "$options": "i"}

        total = await self.col.count_documents(query)
        skip = (max(1, page) - 1) * page_size

        sort_field = "created_at"
        sort_dir = pymongo.DESCENDING

        if sort_by == "severity":
            sort_field = "severity_rank"
            sort_dir = pymongo.DESCENDING
        elif sort_by == "upvotes":
            sort_field = "upvotes"
            sort_dir = pymongo.DESCENDING
        elif sort_by == "oldest":
            sort_field = "created_at"
            sort_dir = pymongo.ASCENDING

        cursor = (
            self.col.find(query)
            .sort([(sort_field, sort_dir), ("created_at", pymongo.DESCENDING)])
            .skip(skip)
            .limit(page_size)
        )
        items = []
        async for doc in cursor:
            doc["id"] = str(doc["_id"])
            items.append(doc)

        return {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
        }

    async def reassign_complaint_atomic(
        self,
        tracking_id: str,
        new_department_code: str,
        note: str,
        admin_id: str,
        expected_updated_at: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        """Atomically reassigns a complaint to a new department with status_history audit."""
        clean_id = tracking_id.upper().strip()
        existing = await self.get_by_tracking_id_unscoped(clean_id)
        if not existing:
            return None

        now = datetime.now(timezone.utc)
        filter_query: Dict[str, Any] = {"tracking_id": clean_id}
        if expected_updated_at:
            filter_query["updated_at"] = expected_updated_at

        old_dept = existing.get("department_code", "ADMIN_UNASSIGNED")
        history_entry = {
            "from": old_dept,
            "to": new_department_code.upper(),
            "by": str(admin_id),
            "role": "admin",
            "note": f"Reassigned from {old_dept} to {new_department_code.upper()}: {note.strip()}",
            "at": now,
        }

        update_ops = {
            "$set": {
                "department_code": new_department_code.upper(),
                "updated_at": now,
            },
            "$push": {
                "status_history": history_entry,
            },
        }

        return await self.col.find_one_and_update(
            filter_query,
            update_ops,
            return_document=pymongo.ReturnDocument.AFTER,
        )

    async def get_admin_stats(self) -> Dict[str, Any]:
        """Computes system-wide operational KPIs and turnaround times."""
        total = await self.col.count_documents({})
        unassigned = await self.col.count_documents({"department_code": "ADMIN_UNASSIGNED"})

        status_counts: Dict[str, int] = {}
        department_counts: Dict[str, int] = {}
        all_complaints = await self.col.find({}).to_list(length=1000)

        total_res_hours = 0.0
        resolved_count = 0
        total_first_action_hours = 0.0
        first_action_count = 0

        for c in all_complaints:
            st = c.get("status", "submitted")
            status_counts[st] = status_counts.get(st, 0) + 1

            dept = c.get("department_code", "ADMIN_UNASSIGNED")
            department_counts[dept] = department_counts.get(dept, 0) + 1

            created_at = c.get("created_at")
            if created_at and st in ("resolved", "closed"):
                for h in c.get("status_history", []):
                    if h.get("to") in ("resolved", "closed") and h.get("at"):
                        res_at = h.get("at")
                        diff_sec = (res_at - created_at).total_seconds()
                        if diff_sec > 0:
                            total_res_hours += diff_sec / 3600.0
                            resolved_count += 1
                        break

            if created_at and len(c.get("status_history", [])) > 1:
                first_action = c["status_history"][1]
                fa_at = first_action.get("at")
                if fa_at:
                    diff_sec = (fa_at - created_at).total_seconds()
                    if diff_sec > 0:
                        total_first_action_hours += diff_sec / 3600.0
                        first_action_count += 1

        avg_resolution_hours = round(total_res_hours / resolved_count, 1) if resolved_count > 0 else 0.0
        avg_first_action_hours = (
            round(total_first_action_hours / first_action_count, 1) if first_action_count > 0 else 0.0
        )

        return {
            "total_complaints": total,
            "unassigned_complaints": unassigned,
            "status_counts": status_counts,
            "department_counts": department_counts,
            "avg_resolution_hours": avg_resolution_hours,
            "avg_first_action_hours": avg_first_action_hours,
        }

    async def get_latest_ai_feedback(
        self, tracking_id: str, officer_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Fetches latest AI verification feedback for a complaint without citizen PII."""
        clean_id = tracking_id.upper().strip()
        if officer_id:
            doc = await self.ai_feedback_col.find_one(
                {"tracking_id": clean_id, "officer_id": str(officer_id)},
                {"_id": 0, "officer_id": 0},
            )
            if doc:
                return doc
        return await self.ai_feedback_col.find_one(
            {"tracking_id": clean_id},
            {"_id": 0, "officer_id": 0},
            sort=[("updated_at", pymongo.DESCENDING)],
        )

    async def upsert_ai_feedback(
        self,
        *,
        tracking_id: str,
        officer_id: str,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Idempotently stores officer AI feedback per (tracking_id, officer_id)."""
        clean_id = tracking_id.upper().strip()
        now = payload.get("updated_at") or datetime.now(timezone.utc)
        set_doc = {
            "tracking_id": clean_id,
            "officer_id": str(officer_id),
            "evidence_public_key": payload.get("evidence_public_key"),
            "claimed_category": payload.get("claimed_category"),
            "predicted_category": payload.get("predicted_category"),
            "predicted_confidence": payload.get("predicted_confidence"),
            "model_version": payload.get("model_version"),
            "dataset_hash": payload.get("dataset_hash"),
            "is_correct": bool(payload["is_correct"]),
            "corrected_category": payload["corrected_category"],
            "corrected_severity": payload.get("corrected_severity"),
            "privacy_policy_version": payload.get("privacy_policy_version"),
            "updated_at": now,
        }
        updated = await self.ai_feedback_col.find_one_and_update(
            {"tracking_id": clean_id, "officer_id": str(officer_id)},
            {"$set": set_doc, "$setOnInsert": {"created_at": now}},
            upsert=True,
            return_document=pymongo.ReturnDocument.AFTER,
        )
        if updated and "_id" in updated:
            updated = {k: v for k, v in updated.items() if k not in ("_id", "officer_id")}
            return updated
        return {k: v for k, v in set_doc.items() if k != "officer_id"}
