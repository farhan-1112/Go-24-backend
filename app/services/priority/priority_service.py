"""Priority Service integrating MongoDB, OSM `places`, `master_complaints`, and audit history."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.core.errors import AppException, NotFoundException
from app.db.mongo import get_complaints_db
from app.services.priority.config import ALGORITHM_VERSION, PRIORITY_COLORS, PROXIMITY_BANDS_METERS
from app.services.priority.duration_scorer import TERMINAL_STATUSES
from app.services.priority.location_scorer import find_nearby_sensitive_locations
from app.services.priority.scoring_engine import calculate_priority_score, score_to_level
from app.services.priority.validators import extract_geojson_point

logger = logging.getLogger("go24.priority")


def _clean_id(doc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if doc is None:
        return None
    doc.pop("_id", None)
    return doc


def _get_pr_dict(complaint: Dict[str, Any]) -> Dict[str, Any]:
    """Safely returns the structured priority dict (ignores legacy string `priority` fields)."""
    pa = complaint.get("priority_assessment")
    if isinstance(pa, dict):
        return pa
    pr = complaint.get("priority")
    return pr if isinstance(pr, dict) else {}


def _effective_priority(complaint: Dict[str, Any]) -> Dict[str, Any]:
    """Returns operational priority (officer override if applied, else AI score)."""
    pr = _get_pr_dict(complaint)
    ov = pr.get("officer_override") if isinstance(pr.get("officer_override"), dict) else {}
    if ov.get("applied") and ov.get("updated_score") is not None:
        return {
            "score": float(ov["updated_score"]),
            "level": ov.get("updated_level") or score_to_level(float(ov["updated_score"])),
            "override_applied": True,
            "original_ai_score": pr.get("score"),
            "original_ai_level": pr.get("level"),
        }
    return {
        "score": pr.get("score"),
        "level": pr.get("level"),
        "override_applied": False,
        "original_ai_score": pr.get("score"),
        "original_ai_level": pr.get("level"),
    }


class PriorityService:
    """Orchestrates priority scoring, geospatial OSM lookups, overrides & audit trails."""

    def __init__(self, db: Any = None) -> None:
        self._db_override = db

    @property
    def db(self):
        return self._db_override if self._db_override is not None else get_complaints_db()

    async def _log_history(
        self,
        *,
        tracking_id: str,
        event_type: str,
        actor_id: str,
        previous_score: Optional[float],
        previous_level: Optional[str],
        new_score: Optional[float],
        new_level: Optional[str],
        reason: Optional[str] = None,
        factors: Optional[Dict[str, Any]] = None,
        master_complaint_id: Optional[str] = None,
    ) -> None:
        await self.db["priority_history"].insert_one(
            {
                "history_id": f"PRH-{uuid.uuid4().hex[:10].upper()}",
                "tracking_id": tracking_id,
                "master_complaint_id": master_complaint_id,
                "event_type": event_type,
                "actor_id": actor_id,
                "previous_score": previous_score,
                "previous_level": previous_level,
                "new_score": new_score,
                "new_level": new_level,
                "reason": reason,
                "factors": factors,
                "algorithm_version": ALGORITHM_VERSION,
                "created_at": datetime.now(timezone.utc),
            }
        )

    async def calculate_and_save(
        self,
        tracking_id: str,
        *,
        actor_id: str = "system",
        reason: str = "automatic_recalculation",
        max_radius_m: int = 500,
    ) -> Dict[str, Any]:
        """Calculates priority for a real complaint, persists it, and records audit history."""
        comp = await self.db["complaints"].find_one({"tracking_id": tracking_id})
        if not comp:
            raise NotFoundException(code="NOT_FOUND", message=f"Complaint '{tracking_id}' not found.")

        prev_pr = _get_pr_dict(comp)
        prev_override = prev_pr.get("officer_override") if isinstance(prev_pr.get("officer_override"), dict) else {
            "applied": False,
            "original_score": None,
            "original_level": None,
            "updated_score": None,
            "updated_level": None,
            "reason": None,
            "officer_id": None,
            "updated_at": None,
        }

        lat, lng = extract_geojson_point(comp.get("location"))
        has_valid_gps = lat is not None and lng is not None
        nearby = (
            await find_nearby_sensitive_locations(self.db, lat, lng, max_radius_m=max_radius_m, limit=20)
            if has_valid_gps and lat is not None and lng is not None
            else []
        )

        # Pull verified duplicate counts from existing master_complaints collection
        mid = comp.get("master_complaint_id")
        master = None
        if mid:
            master = await self.db["master_complaints"].find_one({"master_complaint_id": mid})
        if master:
            verified_reports = int(master.get("total_report_count") or 1)
            unique_citizens = int(master.get("unique_reporting_citizen_count") or 1)
        else:
            verified_reports = 1
            unique_citizens = 1 if comp.get("citizen_id") else None

        ev0 = (comp.get("evidence") or [{}])[0] if isinstance(comp.get("evidence"), list) else {}
        ai_block = ev0.get("ai") or comp.get("ai") or {}
        severity = ai_block.get("severity") or comp.get("severity") or "pending"
        ai_conf = ai_block.get("category_confidence")
        unc_status = ai_block.get("uncertainty_status")

        status = str(comp.get("status") or "submitted").lower()
        resolved_at = comp.get("resolved_at")
        if resolved_at is None and status in TERMINAL_STATUSES:
            resolved_at = comp.get("updated_at")

        result = calculate_priority_score(
            severity=severity,
            ai_confidence=ai_conf,
            uncertainty_status=unc_status,
            category=comp.get("category"),
            description=comp.get("description") or "",
            status=status,
            created_at=comp.get("created_at"),
            resolved_at=resolved_at,
            nearby_places=nearby,
            has_valid_gps=has_valid_gps,
            unique_reporting_citizens=unique_citizens,
            verified_report_count=verified_reports,
            master_complaint_id=mid,
        )

        # Preserve any existing officer override while keeping fresh AI recommendation stored!
        priority_doc = {
            "score": result["score"],
            "level": result["level"],
            "color": result["color"],
            "factors": result["factors"],
            "weights": result["weights"],
            "contributions": result["contributions"],
            "evidence": result["evidence"],
            "key_reasons": result["key_reasons"],
            "missing_factors": result["missing_factors"],
            "provisional": result["provisional"],
            "review_required": result["review_required"],
            "assessment_confidence": result["assessment_confidence"],
            "assessment_confidence_band": result["assessment_confidence_band"],
            "escalating": result["escalating"],
            "days_unresolved": result["days_unresolved"],
            "road_classification": result["road_classification"],
            "traffic_exposure": result["traffic_exposure"],
            "residential_exposure": result["residential_exposure"],
            "corroboration": result["corroboration"],
            "nearby_sensitive_locations": result["nearby_sensitive_locations"][:12],
            "algorithm_version": result["algorithm_version"],
            "calculated_at": result["calculated_at"],
            "officer_override": prev_override,
        }

        await self.db["complaints"].update_one(
            {"tracking_id": tracking_id},
            {"$set": {"priority_assessment": priority_doc}},
        )

        # Mirror operational score onto master_complaint for instant map/dashboard deduplication
        if mid and master:
            op_score = float(prev_override["updated_score"]) if prev_override.get("applied") and prev_override.get("updated_score") is not None else result["score"]
            op_level = prev_override.get("updated_level") if prev_override.get("applied") and prev_override.get("updated_level") else result["level"]
            await self.db["master_complaints"].update_one(
                {"master_complaint_id": mid},
                {
                    "$set": {
                        "priority": {
                            "score": op_score,
                            "level": op_level,
                            "color": PRIORITY_COLORS.get(op_level, "#64748b"),
                            "ai_score": result["score"],
                            "ai_level": result["level"],
                            "override_applied": bool(prev_override.get("applied")),
                            "calculated_at": result["calculated_at"],
                        }
                    }
                },
            )

        # Idempotent audit history: only write when score/level changed or no history exists yet
        if prev_pr.get("score") != result["score"] or prev_pr.get("level") != result["level"] or not prev_pr:
            await self._log_history(
                tracking_id=tracking_id,
                master_complaint_id=mid,
                event_type="recalculation" if prev_pr else "initial_calculation",
                actor_id=actor_id,
                previous_score=prev_pr.get("score"),
                previous_level=prev_pr.get("level"),
                new_score=result["score"],
                new_level=result["level"],
                reason=reason,
                factors=result["factors"],
            )

        return {
            "tracking_id": tracking_id,
            "master_complaint_id": mid,
            "priority": priority_doc,
            "effective_priority": {
                "score": float(prev_override["updated_score"]) if prev_override.get("applied") and prev_override.get("updated_score") is not None else result["score"],
                "level": prev_override.get("updated_level") if prev_override.get("applied") and prev_override.get("updated_level") else result["level"],
                "override_applied": bool(prev_override.get("applied")),
            },
            "nearby_sensitive_locations": nearby,
        }

    async def override_priority(
        self,
        *,
        tracking_id: str,
        officer_id: str,
        action: str,
        updated_score: Optional[float] = None,
        reason: str,
    ) -> Dict[str, Any]:
        """Officer review action: accept, increase, or decrease priority with mandatory audit trail."""
        clean_reason = (reason or "").strip()
        if action not in ("accept", "increase", "decrease"):
            raise AppException(code="INVALID_ACTION", message="Action must be 'accept', 'increase', or 'decrease'.", status_code=422)
        if not clean_reason:
            raise AppException(code="REASON_REQUIRED", message="A reason is mandatory for every priority review or override.", status_code=422)

        comp = await self.db["complaints"].find_one({"tracking_id": tracking_id})
        if not comp:
            raise NotFoundException(code="NOT_FOUND", message=f"Complaint '{tracking_id}' not found.")

        if not isinstance(comp.get("priority_assessment"), dict):
            await self.calculate_and_save(tracking_id, actor_id=officer_id, reason="initial_before_override")
            comp = await self.db["complaints"].find_one({"tracking_id": tracking_id})

        pr = _get_pr_dict(comp)
        ai_score = float(pr.get("score") or 0.0)
        ai_level = pr.get("level") or score_to_level(ai_score)
        prev_eff = _effective_priority(comp)
        now = datetime.now(timezone.utc)

        if action == "accept":
            new_score = ai_score
            new_level = ai_level
            applied = False
        else:
            if updated_score is None:
                delta = 15.0 if action == "increase" else -15.0
                new_score = max(0.0, min(100.0, prev_eff["score"] + delta if prev_eff["score"] is not None else ai_score + delta))
            else:
                new_score = max(0.0, min(100.0, float(updated_score)))
            if action == "increase" and new_score <= ai_score:
                new_score = min(100.0, round(max(new_score, ai_score + 1.0), 2))
            if action == "decrease" and new_score >= ai_score:
                new_score = max(0.0, round(min(new_score, ai_score - 1.0), 2))
            new_score = round(new_score, 2)
            new_level = score_to_level(new_score)
            applied = True

        override_doc = {
            "applied": applied,
            "action": action,
            "original_score": ai_score,
            "original_level": ai_level,
            "updated_score": new_score if applied else None,
            "updated_level": new_level if applied else None,
            "reason": clean_reason,
            "officer_id": officer_id,
            "updated_at": now,
        }

        await self.db["complaints"].update_one(
            {"tracking_id": tracking_id},
            {"$set": {"priority_assessment.officer_override": override_doc, "priority_assessment.review_required": False}},
        )

        mid = comp.get("master_complaint_id")
        if mid:
            await self.db["master_complaints"].update_one(
                {"master_complaint_id": mid},
                {
                    "$set": {
                        "priority.score": new_score,
                        "priority.level": new_level,
                        "priority.color": PRIORITY_COLORS.get(new_level, "#64748b"),
                        "priority.override_applied": applied,
                        "priority.updated_at": now,
                    }
                },
            )

        await self._log_history(
            tracking_id=tracking_id,
            master_complaint_id=mid,
            event_type=f"officer_{action}",
            actor_id=officer_id,
            previous_score=prev_eff["score"],
            previous_level=prev_eff["level"],
            new_score=new_score,
            new_level=new_level,
            reason=clean_reason,
            factors=pr.get("factors"),
        )

        return {
            "tracking_id": tracking_id,
            "action": action,
            "original_ai_score": ai_score,
            "original_ai_level": ai_level,
            "effective_score": new_score,
            "effective_level": new_level,
            "override_applied": applied,
            "officer_override": override_doc,
        }

    async def get_priority_detail(self, tracking_id: str) -> Dict[str, Any]:
        comp = await self.db["complaints"].find_one({"tracking_id": tracking_id})
        if not comp:
            raise NotFoundException(code="NOT_FOUND", message=f"Complaint '{tracking_id}' not found.")
        if (
            not isinstance(comp.get("priority_assessment"), dict)
            or comp["priority_assessment"].get("algorithm_version") != ALGORITHM_VERSION
        ):
            return await self.calculate_and_save(tracking_id, reason="upgrade_to_v2_risk_engine")

        lat, lng = extract_geojson_point(comp.get("location"))
        nearby = (
            await find_nearby_sensitive_locations(self.db, lat, lng, max_radius_m=500, limit=20)
            if lat is not None and lng is not None
            else []
        )
        history = (
            await self.db["priority_history"]
            .find({"tracking_id": tracking_id})
            .sort("created_at", -1)
            .limit(25)
            .to_list(length=25)
        )
        for h in history:
            h.pop("_id", None)
        return {
            "tracking_id": tracking_id,
            "master_complaint_id": comp.get("master_complaint_id"),
            "priority": _get_pr_dict(comp),
            "effective_priority": _effective_priority(comp),
            "nearby_sensitive_locations": nearby,
            "history": history,
        }

    async def get_history(self, tracking_id: str) -> List[Dict[str, Any]]:
        items = (
            await self.db["priority_history"]
            .find({"tracking_id": tracking_id})
            .sort("created_at", -1)
            .limit(50)
            .to_list(length=50)
        )
        for it in items:
            it.pop("_id", None)
        return items

    async def recalculate_all_active(self, actor_id: str = "daily_scheduler") -> Dict[str, Any]:
        """Idempotent daily recalculation job: skips resolved/closed/rejected complaints."""
        cursor = self.db["complaints"].find(
            {"status": {"$nin": list(TERMINAL_STATUSES)}},
            {"tracking_id": 1},
        ).limit(500)
        docs = await cursor.to_list(length=500)
        updated = 0
        errors = 0
        for d in docs:
            try:
                await self.calculate_and_save(d["tracking_id"], actor_id=actor_id, reason="daily_duration_recalculation")
                updated += 1
            except Exception as exc:
                errors += 1
                logger.warning("Priority recalc failed for %s: %s", d.get("tracking_id"), exc)
        return {"scanned": len(docs), "updated": updated, "errors": errors, "ran_at": datetime.now(timezone.utc).isoformat()}

    async def get_dashboard_and_map(
        self,
        *,
        level: Optional[str] = None,
        category: Optional[str] = None,
        department: Optional[str] = None,
        status_filter: Optional[str] = None,
        resolved_state: Optional[str] = None,  # "resolved" | "unresolved" | None
        sort_by: str = "priority_desc",
        deduplicate_masters: bool = True,
        bbox: Optional[str] = None,  # "south,west,north,east"
        limit: int = 200,
    ) -> Dict[str, Any]:
        """Returns sorted dashboard rows + GeoJSON-validated Leaflet map markers & summary KPIs."""
        query: Dict[str, Any] = {}
        if category:
            query["category"] = category.lower()
        if department:
            query["department_code"] = department.upper()
        if status_filter:
            query["status"] = status_filter.lower()
        elif resolved_state == "resolved":
            query["status"] = {"$in": list(TERMINAL_STATUSES)}
        elif resolved_state == "unresolved":
            query["status"] = {"$nin": list(TERMINAL_STATUSES)}

        # Optional viewport bounding box filter
        if bbox:
            try:
                s, w, n, e = [float(x) for x in bbox.split(",")]
                query["location"] = {
                    "$geoWithin": {
                        "$box": [[w, s], [e, n]]
                    }
                }
            except Exception:
                pass

        docs = await self.db["complaints"].find(query).limit(min(500, limit)).to_list(length=min(500, limit))
        # Ensure every returned complaint has a real priority score computed
        masters_cache: Dict[str, Dict[str, Any]] = {}
        mids = list({d.get("master_complaint_id") for d in docs if d.get("master_complaint_id")})
        if mids:
            ms = await self.db["master_complaints"].find({"master_complaint_id": {"$in": mids}}).to_list(length=500)
            for m in ms:
                masters_cache[m["master_complaint_id"]] = m

        rows: List[Dict[str, Any]] = []
        seen_masters = set()
        counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "TOTAL": 0}
        missing_gps_count = 0

        for d in docs:
            tid = d["tracking_id"]
            existing_pa = d.get("priority_assessment")
            if not isinstance(existing_pa, dict) or existing_pa.get("algorithm_version") != ALGORITHM_VERSION:
                try:
                    calc = await self.calculate_and_save(tid, reason="dashboard_v2_upgrade")
                    d["priority_assessment"] = calc["priority"]
                except Exception as exc:
                    logger.warning("Failed backfill priority for %s: %s", tid, exc)
                    continue

            eff = _effective_priority(d)
            eff_level = eff["level"] or "LOW"
            if eff_level == "CRITICAL":
                eff_level = "HIGH"
            if level and eff_level.upper() != level.upper():
                continue

            mid = d.get("master_complaint_id")
            master = masters_cache.get(mid) if mid else None
            if deduplicate_masters and mid:
                if mid in seen_masters:
                    continue
                seen_masters.add(mid)

            lat, lng = extract_geojson_point(d.get("location"))
            if lat is None or lng is None:
                missing_gps_count += 1

            pr = _get_pr_dict(d)
            rep_count = int(master.get("total_report_count") or 1) if master else 1
            uniq_cit = int(master.get("unique_reporting_citizen_count") or 1) if master else 1
            assoc_ids = list(master.get("associated_complaint_ids") or [tid]) if master else [tid]
            ev0 = (d.get("evidence") or [{}])[0] if isinstance(d.get("evidence"), list) else {}
            ai_sev = (ev0.get("ai") or {}).get("severity") or d.get("severity") or "pending"

            counts[eff_level] = counts.get(eff_level, 0) + 1
            counts["TOTAL"] += 1

            rows.append(
                {
                    "tracking_id": tid,
                    "master_complaint_id": mid,
                    "associated_complaint_ids": assoc_ids,
                    "category": d.get("category"),
                    "department_code": d.get("department_code"),
                    "locality": (d.get("location") or {}).get("locality") or d.get("locality") or "Mysuru",
                    "description": (d.get("description") or "")[:180],
                    "status": d.get("status"),
                    "severity": ai_sev,
                    "lat": lat,
                    "lng": lng,
                    "has_valid_gps": lat is not None and lng is not None,
                    "priority_score": eff["score"] if eff["score"] is not None else 0.0,
                    "priority_level": eff_level,
                    "priority_color": PRIORITY_COLORS.get(eff_level, "#64748b"),
                    "override_applied": eff["override_applied"],
                    "original_ai_score": eff["original_ai_score"],
                    "original_ai_level": eff["original_ai_level"],
                    "factors": pr.get("factors") or {},
                    "contributions": pr.get("contributions") or {},
                    "evidence": pr.get("evidence") or {},
                    "key_reasons": pr.get("key_reasons") or [],
                    "road_classification": pr.get("road_classification") or {},
                    "traffic_exposure": pr.get("traffic_exposure") or {},
                    "residential_exposure": pr.get("residential_exposure") or {},
                    "corroboration": pr.get("corroboration") or {},
                    "nearby_sensitive_locations": pr.get("nearby_sensitive_locations") or [],
                    "missing_factors": pr.get("missing_factors") or [],
                    "assessment_confidence": pr.get("assessment_confidence"),
                    "assessment_confidence_band": pr.get("assessment_confidence_band"),
                    "algorithm_version": pr.get("algorithm_version") or ALGORITHM_VERSION,
                    "provisional": bool(pr.get("provisional")),
                    "review_required": bool(pr.get("review_required")),
                    "duplicate_report_count": rep_count,
                    "unique_reporting_citizens": uniq_cit,
                    "days_unresolved": pr.get("days_unresolved"),
                    "created_at": d.get("created_at").isoformat() if isinstance(d.get("created_at"), datetime) else d.get("created_at"),
                }
            )

        if sort_by == "priority_desc":
            rows.sort(key=lambda r: r["priority_score"], reverse=True)
        elif sort_by == "priority_asc":
            rows.sort(key=lambda r: r["priority_score"])
        elif sort_by == "longest_unresolved":
            rows.sort(key=lambda r: float(r.get("days_unresolved") or 0), reverse=True)
        elif sort_by == "newest":
            rows.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)
        elif sort_by == "category":
            rows.sort(key=lambda r: str(r.get("category") or ""))
        elif sort_by == "department":
            rows.sort(key=lambda r: str(r.get("department_code") or ""))

        return {
            "summary": {
                **counts,
                "missing_gps_count": missing_gps_count,
                "deduplicated_by_master": deduplicate_masters,
                "proximity_bands_m": PROXIMITY_BANDS_METERS,
            },
            "items": rows,
            "map_markers": [r for r in rows if r["has_valid_gps"]],
        }


async def safe_calculate_complaint_priority(tracking_id: str) -> None:
    """Non-blocking background wrapper called on complaint submission or duplicate link."""
    try:
        await PriorityService().calculate_and_save(tracking_id, actor_id="system", reason="background_auto_score")
    except Exception as exc:
        logger.warning("Async priority scoring deferred for %s: %s", tracking_id, exc)
