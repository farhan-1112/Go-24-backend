"""Master Complaint Management, Idempotent Clustering, Review Actions & Citizen Impact Analytics."""

from __future__ import annotations

import logging
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.core.errors import AppException, NotFoundException
from app.db.mongo import get_complaints_db
from app.services.clustering.embeddings import (
    PREPROCESS_VERSION,
    CivicTextSimilarityEngine,
    MobileNetV2ImageEmbedder,
    get_image_embedder,
    get_text_engine,
)
from app.services.clustering.similarity import DuplicateScoringConfig, compute_pair_similarity
from app.services.storage import get_storage_service

logger = logging.getLogger("go24.clustering.master")


def _as_utc(dt: Any, fallback: datetime) -> datetime:
    if isinstance(dt, datetime):
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    return fallback


def _extract_lat_lng(doc: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    loc = doc.get("location") or {}
    if loc.get("lat") is not None and loc.get("lng") is not None:
        return float(loc["lat"]), float(loc["lng"])
    coords = loc.get("coordinates")
    if isinstance(coords, (list, tuple)) and len(coords) >= 2:
        return float(coords[1]), float(coords[0])
    return None, None


class MasterComplaintService:
    """Orchestrates embedding caching, geo-candidate search, master grouping & impact analytics."""

    def __init__(
        self,
        db: Any = None,
        storage: Any = None,
        image_embedder: Optional[MobileNetV2ImageEmbedder] = None,
        text_engine: Optional[CivicTextSimilarityEngine] = None,
        config: Optional[DuplicateScoringConfig] = None,
    ) -> None:
        self._db_override = db
        self._storage_override = storage
        self._image_embedder = image_embedder
        self._text_engine = text_engine
        self.config = config or DuplicateScoringConfig()

    @property
    def image_embedder(self) -> MobileNetV2ImageEmbedder:
        if self._image_embedder is None:
            self._image_embedder = get_image_embedder()
        return self._image_embedder

    @property
    def text_engine(self) -> CivicTextSimilarityEngine:
        if self._text_engine is None:
            self._text_engine = get_text_engine()
        return self._text_engine

    @property
    def db(self):
        return self._db_override if self._db_override is not None else get_complaints_db()

    @property
    def storage(self):
        return self._storage_override if self._storage_override is not None else get_storage_service()

    async def _next_master_id(self) -> str:
        counters = self.db["counters"]
        doc = await counters.find_one_and_update(
            {"_id": "master_complaint_seq"},
            {"$inc": {"seq": 1}},
            upsert=True,
            return_document=True,
        )
        seq = int(doc["seq"]) if doc and "seq" in doc else 1
        return f"GO24-MASTER-{seq:04d}"

    async def _get_or_create_embeddings(self, complaint: Dict[str, Any]) -> Dict[str, Any]:
        """Caches MobileNetV2-12 image & text embeddings in `complaint_embeddings`."""
        tid = complaint["tracking_id"]
        emb_col = self.db["complaint_embeddings"]
        existing = await emb_col.find_one({"tracking_id": tid})
        if existing:
            return existing

        img_embs: List[List[float]] = []
        img_refs: List[str] = []
        for ev in (complaint.get("evidence") or [])[:3]:
            key = ev.get("key_public")
            if not key:
                continue
            img_refs.append(key)
            try:
                raw_bytes = await self.storage.get_file(key)
                vec = self.image_embedder.embed_bytes(raw_bytes)
                if vec:
                    img_embs.append(vec)
            except Exception as exc:
                logger.warning("Failed to embed image %s for %s: %s", key, tid, exc)

        desc = complaint.get("description") or ""
        text_emb = self.text_engine.embed_text(desc)
        now = datetime.now(timezone.utc)
        rec = {
            "tracking_id": tid,
            "image_references": img_refs,
            "image_embeddings": img_embs,
            "image_model_version": self.image_embedder.model_version,
            "image_embedding_dim": self.image_embedder.dim if img_embs else 0,
            "preprocessing_version": PREPROCESS_VERSION,
            "text_embedding": text_emb,
            "text_model_version": self.text_engine.model_version,
            "created_at": now,
        }
        await emb_col.update_one({"tracking_id": tid}, {"$setOnInsert": rec}, upsert=True)
        return rec

    async def _log_history(self, action: str, actor_id: str, details: Dict[str, Any], master_id: Optional[str] = None, tracking_id: Optional[str] = None) -> None:
        await self.db["duplicate_review_history"].insert_one({
            "history_id": f"DRH-{uuid.uuid4().hex[:8].upper()}",
            "action": action,
            "actor_id": actor_id,
            "master_complaint_id": master_id,
            "tracking_id": tracking_id,
            "details": details,
            "created_at": datetime.now(timezone.utc),
        })

    async def process_complaint(self, tracking_id: str) -> Dict[str, Any]:
        """Idempotently checks a complaint against existing active/recent master complaints."""
        comp_col = self.db["complaints"]
        det_col = self.db["duplicate_detection_results"]
        master_col = self.db["master_complaints"]

        # Idempotency guard: if already processed, return saved result!
        prev_det = await det_col.find_one({"tracking_id": tracking_id})
        if prev_det:
            prev_det.pop("_id", None)
            return prev_det

        complaint = await comp_col.find_one({"tracking_id": tracking_id})
        if not complaint:
            raise NotFoundException(code="NOT_FOUND", message=f"Complaint '{tracking_id}' not found.")

        emb = await self._get_or_create_embeddings(complaint)
        lat, lng = _extract_lat_lng(complaint)
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(days=90)

        # Geo-candidate retrieval (never compares against entire history!)
        candidates: List[Dict[str, Any]] = []
        if lat is not None and lng is not None:
            geo_q = {
                "representative_location": {
                    "$nearSphere": {
                        "$geometry": {"type": "Point", "coordinates": [lng, lat]},
                        "$maxDistance": int(self.config.max_radius_meters * 2.5),
                    }
                },
                "last_reported_at": {"$gte": cutoff},
            }
            try:
                candidates = await master_col.find(geo_q).limit(25).to_list(length=25)
            except Exception:
                # Fallback if running against an in-memory test DB without $nearSphere
                all_recent = await master_col.find({}).limit(200).to_list(length=200)
                candidates = all_recent

        comp_view = {
            "tracking_id": tracking_id,
            "category": complaint.get("category"),
            "description": complaint.get("description") or "",
            "location": complaint.get("location") or {},
            "image_embeddings": emb.get("image_embeddings") or [],
            "text_embedding": emb.get("text_embedding"),
        }

        best_master: Optional[Dict[str, Any]] = None
        best_score_doc: Optional[Dict[str, Any]] = None

        for m in candidates:
            rep_tid = (m.get("associated_complaint_ids") or [None])[0]
            rep_emb = await self.db["complaint_embeddings"].find_one({"tracking_id": rep_tid}) if rep_tid else None
            m_view = {
                "tracking_id": m["master_complaint_id"],
                "category": m.get("primary_category"),
                "description": m.get("representative_description") or "",
                "location": m.get("representative_location") or {},
                "image_embeddings": (rep_emb or {}).get("image_embeddings") or [],
                "text_embedding": (rep_emb or {}).get("text_embedding"),
            }
            res = compute_pair_similarity(
                complaint_a=comp_view,
                complaint_b=m_view,
                text_engine=self.text_engine,
                config=self.config,
            )
            if res["decision"] != "different_issue":
                if best_score_doc is None or res["combined_score"] > best_score_doc["combined_score"]:
                    best_master = m
                    best_score_doc = res

        # Apply one of the 3 safe outcomes
        citizen_id = str(complaint.get("citizen_id") or "")
        ev0_key = ((complaint.get("evidence") or [{}])[0]).get("key_public")

        if best_master and best_score_doc and best_score_doc["decision"] == "high_confidence_match":
            mid = best_master["master_complaint_id"]
            assoc = list(best_master.get("associated_complaint_ids") or [])
            if tracking_id not in assoc:
                assoc.append(tracking_id)
            citizens = list(set(best_master.get("unique_citizen_ids") or []) | ({citizen_id} if citizen_id else set()))
            img_refs = list(best_master.get("representative_image_references") or [])
            if ev0_key and ev0_key not in img_refs and len(img_refs) < 10:
                img_refs.append(ev0_key)

            await master_col.update_one(
                {"master_complaint_id": mid},
                {
                    "$set": {
                        "associated_complaint_ids": assoc,
                        "unique_citizen_ids": citizens,
                        "total_report_count": len(assoc),
                        "unique_reporting_citizen_count": len(citizens),
                        "representative_image_references": img_refs,
                        "last_reported_at": now,
                        "matching_confidence": max(float(best_master.get("matching_confidence") or 0), best_score_doc["combined_score"]),
                        "high_attention_alert": len(assoc) >= 3,
                        "alert_level": "critical" if len(assoc) >= 5 else ("high" if len(assoc) >= 3 else "normal"),
                        "updated_at": now,
                    }
                },
            )
            await comp_col.update_one({"tracking_id": tracking_id}, {"$set": {"master_complaint_id": mid}})
            try:
                from app.services.priority.priority_service import safe_calculate_complaint_priority

                await safe_calculate_complaint_priority(tracking_id)
                for member_tid in assoc[:20]:
                    if member_tid != tracking_id:
                        await safe_calculate_complaint_priority(member_tid)
            except Exception:
                pass

            # Trigger Officer Repeat-Issue Alert/Notice when 3+ complaints refer to the same physical issue!
            if len(assoc) >= 3:
                alert_col = self.db["officer_notifications"]
                alert_key = f"REPEAT-{mid}-{len(assoc) if len(assoc) == 3 else 'UPDATE'}"
                await alert_col.update_one(
                    {"alert_key": alert_key},
                    {
                        "$set": {
                            "alert_key": alert_key,
                            "type": "repeat_civic_issue",
                            "master_complaint_id": mid,
                            "department_code": best_master.get("responsible_department") or "ROADS",
                            "category": best_master.get("primary_category"),
                            "locality": best_master.get("locality") or "Mysuru",
                            "total_report_count": len(assoc),
                            "unique_reporting_citizen_count": len(citizens),
                            "severity_notice": "critical" if len(assoc) >= 5 else "high",
                            "message": (
                                f"ALERT: {len(assoc)} citizen reports ({len(citizens)} unique citizens) "
                                f"grouped under {mid} ({best_master.get('primary_category')} in "
                                f"{best_master.get('locality') or 'Mysuru'}). Priority inspection recommended."
                            ),
                            "acknowledged": False,
                            "updated_at": now,
                        },
                        "$setOnInsert": {"created_at": now},
                    },
                    upsert=True,
                )
                await self._log_history(
                    action="officer_repeat_issue_alert",
                    actor_id="system",
                    master_id=mid,
                    tracking_id=tracking_id,
                    details={"total_report_count": len(assoc), "unique_reporting_citizen_count": len(citizens)},
                )
            outcome = "high_confidence_match"
            review_status = "auto_grouped"
            master_id_assigned = mid
            suggested_master_id = mid
        elif best_master and best_score_doc and best_score_doc["decision"] == "possible_match":
            # Do NOT auto-merge uncertain duplicates! Create pending suggestion + own master until confirmed
            new_mid = await self._create_new_master(complaint, citizen_id, ev0_key, lat, lng, now)
            outcome = "possible_match"
            review_status = "pending_review"
            master_id_assigned = new_mid
            suggested_master_id = best_master["master_complaint_id"]
        else:
            new_mid = await self._create_new_master(complaint, citizen_id, ev0_key, lat, lng, now)
            outcome = "new_issue"
            review_status = "no_action_needed"
            master_id_assigned = new_mid
            suggested_master_id = None

        det_doc = {
            "tracking_id": tracking_id,
            "outcome": outcome,
            "master_complaint_id": master_id_assigned,
            "suggested_master_id": suggested_master_id,
            "review_status": review_status,
            "scores": best_score_doc or {
                "combined_score": 0.0,
                "decision": "different_issue",
                "reason": "no_nearby_matching_master",
                "distance_m": None,
                "gps_score": 0.0,
                "image_similarity": 0.0,
                "text_similarity": 0.0,
                "category_compatibility": 0.0,
            },
            "image_model_version": self.image_embedder.model_version,
            "text_model_version": self.text_engine.model_version,
            "created_at": now,
            "updated_at": now,
        }
        await det_col.update_one({"tracking_id": tracking_id}, {"$setOnInsert": det_doc}, upsert=True)
        await self._log_history(
            action=f"auto_{outcome}",
            actor_id="system",
            master_id=master_id_assigned,
            tracking_id=tracking_id,
            details={"suggested_master_id": suggested_master_id, "scores": det_doc["scores"]},
        )
        det_doc.pop("_id", None)
        return det_doc

    async def _create_new_master(
        self,
        complaint: Dict[str, Any],
        citizen_id: str,
        ev0_key: Optional[str],
        lat: Optional[float],
        lng: Optional[float],
        now: datetime,
    ) -> str:
        mid = await self._next_master_id()
        loc = complaint.get("location") or {}
        geo_loc = (
            {"type": "Point", "coordinates": [lng, lat]}
            if lat is not None and lng is not None
            else {"type": "Point", "coordinates": [0.0, 0.0]}
        )
        doc = {
            "master_complaint_id": mid,
            "primary_category": complaint.get("category") or "other",
            "issue_subcategory": ((complaint.get("evidence") or [{}])[0].get("ai") or {}).get("fine_category"),
            "representative_location": geo_loc,
            "locality": loc.get("locality") or "Mysuru",
            "pincode": loc.get("pincode"),
            "representative_description": complaint.get("description") or "",
            "representative_image_references": [ev0_key] if ev0_key else [],
            "associated_complaint_ids": [complaint["tracking_id"]],
            "unique_citizen_ids": [citizen_id] if citizen_id else [],
            "total_report_count": 1,
            "unique_reporting_citizen_count": 1 if citizen_id else 0,
            "estimated_affected_note": "Unique reporting citizens counts authenticated submitters only, not total affected population.",
            "matching_confidence": 1.0,
            "verification_status": "verified",
            "responsible_department": complaint.get("department_code") or "ROADS",
            "current_status": complaint.get("status") or "submitted",
            "created_at": now,
            "last_reported_at": now,
            "resolved_at": None,
            "updated_at": now,
        }
        await self.db["master_complaints"].insert_one(doc)
        await self.db["complaints"].update_one(
            {"tracking_id": complaint["tracking_id"]},
            {"$set": {"master_complaint_id": mid}},
        )
        return mid

    # ------------------------------------------------------------------ #
    # Officer Review Actions (Confirm, Reject, Merge, Separate, Status)
    # ------------------------------------------------------------------ #
    async def review_suggestion(self, tracking_id: str, action: str, actor_id: str, note: Optional[str] = None) -> Dict[str, Any]:
        if action not in ("confirm", "reject"):
            raise AppException(code="INVALID_ACTION", message="Action must be 'confirm' or 'reject'.", status_code=422)
        det = await self.db["duplicate_detection_results"].find_one({"tracking_id": tracking_id})
        if not det:
            raise NotFoundException(code="SUGGESTION_NOT_FOUND", message=f"No duplicate suggestion for '{tracking_id}'.")
        now = datetime.now(timezone.utc)
        if action == "reject":
            await self.db["duplicate_detection_results"].update_one(
                {"tracking_id": tracking_id},
                {"$set": {"review_status": "rejected", "reviewed_by": actor_id, "updated_at": now}},
            )
            await self._log_history("reject_duplicate", actor_id, {"note": note}, det.get("suggested_master_id"), tracking_id)
            return {"tracking_id": tracking_id, "review_status": "rejected"}

        # Confirm -> merge complaint's temporary master into suggested_master_id
        target_mid = det.get("suggested_master_id")
        source_mid = det.get("master_complaint_id")
        if not target_mid:
            raise AppException(code="NO_TARGET_MASTER", message="No target master to confirm.", status_code=422)
        if source_mid and source_mid != target_mid:
            res = await self.merge_masters(target_mid, source_mid, actor_id, note or "Officer confirmed duplicate suggestion")
        else:
            res = {"merged_into": target_mid}
        await self.db["duplicate_detection_results"].update_one(
            {"tracking_id": tracking_id},
            {"$set": {"review_status": "confirmed", "master_complaint_id": target_mid, "reviewed_by": actor_id, "updated_at": now}},
        )
        await self._log_history("confirm_duplicate", actor_id, {"target": target_mid, "note": note}, target_mid, tracking_id)
        return {"tracking_id": tracking_id, "review_status": "confirmed", **res}

    async def merge_masters(self, target_master_id: str, source_master_id: str, actor_id: str, reason: Optional[str] = None) -> Dict[str, Any]:
        target_master_id = (target_master_id or "").strip()
        source_master_id = (source_master_id or "").strip()
        if not target_master_id or not source_master_id:
            raise AppException(code="INVALID_MASTER_ID", message="Both target and source master complaint IDs are required.", status_code=422)
        if target_master_id == source_master_id:
            raise AppException(code="SAME_MASTER", message="Cannot merge a master complaint into itself.", status_code=422)
        mcol = self.db["master_complaints"]
        target = await mcol.find_one({"master_complaint_id": target_master_id})
        source = await mcol.find_one({"master_complaint_id": source_master_id})
        if not target or not source:
            raise NotFoundException(code="MASTER_NOT_FOUND", message="One or both master complaints not found.")
        if target.get("current_status") == "merged":
            raise AppException(
                code="TARGET_ALREADY_MERGED",
                message=f"Target '{target_master_id}' was already merged into '{target.get('merged_into')}'.",
                status_code=422,
            )
        if source.get("current_status") == "merged":
            raise AppException(
                code="SOURCE_ALREADY_MERGED",
                message=f"Source '{source_master_id}' was already merged into '{source.get('merged_into')}'.",
                status_code=422,
            )
        now = datetime.now(timezone.utc)
        assoc = list(
            dict.fromkeys(
                [tid for tid in (list(target.get("associated_complaint_ids") or []) + list(source.get("associated_complaint_ids") or [])) if tid]
            )
        )
        citizens = list(
            {
                str(cid)
                for cid in (list(target.get("unique_citizen_ids") or []) + list(source.get("unique_citizen_ids") or []))
                if cid
            }
        )
        imgs = list(
            dict.fromkeys(
                [ref for ref in (list(target.get("representative_image_references") or []) + list(source.get("representative_image_references") or [])) if ref]
            )
        )[:10]
        last_rep = max(_as_utc(target.get("last_reported_at"), now), _as_utc(source.get("last_reported_at"), now))
        alert_level = "critical" if len(assoc) >= 5 else ("high" if len(assoc) >= 3 else "normal")
        high_attention = len(assoc) >= 3

        await mcol.update_one(
            {"master_complaint_id": target_master_id},
            {
                "$set": {
                    "associated_complaint_ids": assoc,
                    "unique_citizen_ids": citizens,
                    "total_report_count": len(assoc),
                    "unique_reporting_citizen_count": len(citizens),
                    "representative_image_references": imgs,
                    "last_reported_at": last_rep,
                    "high_attention_alert": high_attention,
                    "alert_level": alert_level,
                    "updated_at": now,
                }
            },
        )
        source_tids = [tid for tid in (source.get("associated_complaint_ids") or []) if tid]
        if source_tids:
            await self.db["complaints"].update_many(
                {"tracking_id": {"$in": source_tids}},
                {"$set": {"master_complaint_id": target_master_id}},
            )
        await self.db["duplicate_detection_results"].update_many(
            {"suggested_master_id": source_master_id},
            {"$set": {"suggested_master_id": target_master_id, "updated_at": now}},
        )
        await self.db["duplicate_detection_results"].update_many(
            {"master_complaint_id": source_master_id},
            {"$set": {"master_complaint_id": target_master_id, "updated_at": now}},
        )
        await mcol.update_one(
            {"master_complaint_id": source_master_id},
            {"$set": {"current_status": "merged", "merged_into": target_master_id, "updated_at": now}},
        )

        # Trigger/update Officer Repeat-Issue Alert if merged cluster reaches 3+ reports
        if high_attention:
            alert_col = self.db["officer_notifications"]
            alert_key = f"REPEAT-{target_master_id}-{'UPDATE' if len(assoc) > 3 else '3'}"
            await alert_col.update_one(
                {"alert_key": alert_key},
                {
                    "$set": {
                        "alert_key": alert_key,
                        "type": "repeat_civic_issue",
                        "master_complaint_id": target_master_id,
                        "department_code": target.get("responsible_department") or "ROADS",
                        "category": target.get("primary_category"),
                        "locality": target.get("locality") or "Mysuru",
                        "total_report_count": len(assoc),
                        "unique_reporting_citizen_count": len(citizens),
                        "severity_notice": alert_level,
                        "message": (
                            f"ALERT: {len(assoc)} citizen reports ({len(citizens)} unique citizens) "
                            f"grouped under {target_master_id} ({target.get('primary_category')} in "
                            f"{target.get('locality') or 'Mysuru'}). Priority inspection recommended."
                        ),
                        "acknowledged": False,
                        "updated_at": now,
                    },
                    "$setOnInsert": {"created_at": now},
                },
                upsert=True,
            )

        await self._log_history(
            "merge_masters",
            actor_id,
            {"source": source_master_id, "target": target_master_id, "reason": reason, "total_report_count": len(assoc)},
            target_master_id,
        )
        return {
            "merged_into": target_master_id,
            "archived_source": source_master_id,
            "total_report_count": len(assoc),
            "unique_reporting_citizen_count": len(citizens),
            "high_attention_alert": high_attention,
        }

    async def separate_complaint(self, master_id: str, tracking_id: str, actor_id: str, reason: Optional[str] = None) -> Dict[str, Any]:
        mcol = self.db["master_complaints"]
        master = await mcol.find_one({"master_complaint_id": master_id})
        if not master:
            raise NotFoundException(code="MASTER_NOT_FOUND", message=f"Master '{master_id}' not found.")
        assoc = list(master.get("associated_complaint_ids") or [])
        if tracking_id not in assoc:
            raise NotFoundException(code="COMPLAINT_NOT_IN_MASTER", message=f"'{tracking_id}' is not in '{master_id}'.")
        if len(assoc) <= 1:
            raise AppException(code="SINGLE_MEMBER_MASTER", message="Cannot separate the only complaint from a master.", status_code=422)

        complaint = await self.db["complaints"].find_one({"tracking_id": tracking_id})
        if not complaint:
            raise NotFoundException(code="NOT_FOUND", message=f"Complaint '{tracking_id}' not found.")

        remaining = [t for t in assoc if t != tracking_id]
        rem_docs = await self.db["complaints"].find({"tracking_id": {"$in": remaining}}).to_list(length=500)
        rem_citizens = list({str(d.get("citizen_id")) for d in rem_docs if d.get("citizen_id")})
        now = datetime.now(timezone.utc)
        await mcol.update_one(
            {"master_complaint_id": master_id},
            {
                "$set": {
                    "associated_complaint_ids": remaining,
                    "unique_citizen_ids": rem_citizens,
                    "total_report_count": len(remaining),
                    "unique_reporting_citizen_count": len(rem_citizens),
                    "updated_at": now,
                }
            },
        )
        lat, lng = _extract_lat_lng(complaint)
        ev0_key = ((complaint.get("evidence") or [{}])[0]).get("key_public")
        new_mid = await self._create_new_master(complaint, str(complaint.get("citizen_id") or ""), ev0_key, lat, lng, now)
        await self._log_history("separate_complaint", actor_id, {"from_master": master_id, "new_master": new_mid, "reason": reason}, master_id, tracking_id)
        return {"separated_tracking_id": tracking_id, "old_master_id": master_id, "new_master_id": new_mid}

    async def update_master_status(self, master_id: str, new_status: str, actor_id: str, note: Optional[str] = None) -> Dict[str, Any]:
        mcol = self.db["master_complaints"]
        master = await mcol.find_one({"master_complaint_id": master_id})
        if not master:
            raise NotFoundException(code="MASTER_NOT_FOUND", message=f"Master '{master_id}' not found.")
        now = datetime.now(timezone.utc)
        updates: Dict[str, Any] = {"current_status": new_status, "updated_at": now}
        if new_status == "resolved":
            updates["resolved_at"] = now
        await mcol.update_one({"master_complaint_id": master_id}, {"$set": updates})
        await self._log_history("status_update", actor_id, {"from": master.get("current_status"), "to": new_status, "note": note}, master_id)
        doc = await mcol.find_one({"master_complaint_id": master_id})
        doc.pop("_id", None)
        return doc

    # ------------------------------------------------------------------ #
    # Citizen Impact & Municipality Analytics
    # ------------------------------------------------------------------ #
    async def get_analytics(
        self,
        *,
        category: Optional[str] = None,
        status_filter: Optional[str] = None,
        locality: Optional[str] = None,
        department: Optional[str] = None,
        min_citizens: int = 0,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        query: Dict[str, Any] = {"current_status": {"$ne": "merged"}}
        if category:
            query["primary_category"] = category
        if status_filter:
            query["current_status"] = status_filter
        if locality:
            query["locality"] = {"$regex": locality, "$options": "i"}
        if department:
            query["responsible_department"] = department
        if min_citizens > 0:
            query["unique_reporting_citizen_count"] = {"$gte": min_citizens}
        if from_date or to_date:
            from app.core.utils import parse_ist_date_range

            utc_from, utc_to = parse_ist_date_range(from_date, to_date)
            dt_q: Dict[str, Any] = {}
            if utc_from:
                dt_q["$gte"] = utc_from
            if utc_to:
                dt_q["$lte"] = utc_to
            if dt_q:
                query["last_reported_at"] = dt_q

        masters = await self.db["master_complaints"].find(query).sort("total_report_count", -1).limit(500).to_list(length=500)
        total_reports = sum(int(m.get("total_report_count") or 0) for m in masters)
        unique_issues = len(masters)
        dup_grouped = max(0, total_reports - unique_issues)
        all_citizens = set()
        by_cat = Counter()
        by_locality = Counter()
        pending = 0
        resolved = 0
        markers = []

        for m in masters:
            all_citizens.update(m.get("unique_citizen_ids") or [])
            by_cat[m.get("primary_category") or "other"] += 1
            by_locality[m.get("locality") or "Mysuru"] += 1
            if m.get("current_status") == "resolved":
                resolved += 1
            else:
                pending += 1
            coords = (m.get("representative_location") or {}).get("coordinates") or [0.0, 0.0]
            if len(coords) >= 2 and (coords[0] != 0.0 or coords[1] != 0.0):
                markers.append({
                    "master_complaint_id": m["master_complaint_id"],
                    "category": m.get("primary_category"),
                    "locality": m.get("locality"),
                    "status": m.get("current_status"),
                    "department": m.get("responsible_department"),
                    "total_report_count": int(m.get("total_report_count") or 1),
                    "unique_reporting_citizen_count": int(m.get("unique_reporting_citizen_count") or 0),
                    "lat": float(coords[1]),
                    "lng": float(coords[0]),
                })

        return {
            "total_complaint_reports": total_reports,
            "unique_physical_civic_problems": unique_issues,
            "duplicate_reports_grouped": dup_grouped,
            "unique_reporting_citizens": len(all_citizens),
            "pending_master_complaints": pending,
            "resolved_master_complaints": resolved,
            "avg_reports_per_physical_issue": round(total_reports / unique_issues, 2) if unique_issues else 0.0,
            "affected_population_note": "unique_reporting_citizens counts distinct authenticated submitters only, NOT total affected population.",
            "by_category": [{"category": k, "count": v} for k, v in by_cat.most_common()],
            "by_locality": [{"locality": k, "count": v} for k, v in by_locality.most_common(10)],
            "map_markers": markers,
        }


async def safe_process_complaint_clustering(tracking_id: str) -> None:
    """Non-blocking wrapper used as a FastAPI BackgroundTask (never crashes complaint submission)."""
    try:
        await MasterComplaintService().process_complaint(tracking_id)
    except Exception as exc:
        logger.warning("Async duplicate clustering deferred for %s: %s", tracking_id, exc)
