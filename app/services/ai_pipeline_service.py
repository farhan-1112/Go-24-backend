import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from app.core.config import settings
from app.db.mongo import get_complaints_db
from app.repositories.complaint_repository import ComplaintRepository
from app.services.ai.base import PROMPT_VERSION, AIProvider, AISkippedError, VisionResult
from app.services.ai.factory import get_ai_provider
from app.services.evidence_service import TrustScoreConfig, recompute_trust_score
from app.services.storage import get_storage_service
from app.services.storage.base import StorageService

logger = logging.getLogger("go24.ai.pipeline")


class AIPipelineService:
    """Orchestrates AI vision analysis on filed complaints."""

    def __init__(
        self,
        complaint_repo: Optional[ComplaintRepository] = None,
        storage_service: Optional[StorageService] = None,
        ai_provider: Optional[AIProvider] = None,
    ):
        self.complaint_repo = complaint_repo or ComplaintRepository()
        self.storage = storage_service or get_storage_service()
        self._provider_override = ai_provider

    async def check_and_increment_daily_limit(self) -> bool:
        """Enforces AI_DAILY_CALL_LIMIT for external paid APIs using a persistent daily counter.

        Returns True if within budget, False if daily limit is reached.
        """
        try:
            if settings.AI_DAILY_CALL_LIMIT <= 0:
                return False

            db = get_complaints_db()
            col = db["ai_daily_calls"]
            today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

            doc = await col.find_one({"_id": today_str})
            if doc and doc.get("count", 0) >= settings.AI_DAILY_CALL_LIMIT:
                return False

            now = datetime.now(timezone.utc)
            await col.update_one(
                {"_id": today_str},
                {
                    "$inc": {"count": 1},
                    "$setOnInsert": {"created_at": now},
                    "$set": {"updated_at": now},
                },
                upsert=True,
            )
            return True
        except Exception as exc:
            logger.warning(f"Failed to check/increment daily AI limit: {exc}")
            # If counter fails, default to allowing request to avoid blocking
            return True

    async def run_ai_analysis_task(self, tracking_id: str) -> Optional[Dict[str, Any]]:
        """Executes the AI vision check and updates the complaint atomically."""
        doc = await self.complaint_repo.get_by_tracking_id_unscoped(tracking_id)
        if not doc:
            logger.warning(f"Complaint {tracking_id} not found for AI analysis")
            return None

        evidence_list = doc.get("evidence", [])
        if not evidence_list:
            logger.warning(f"Complaint {tracking_id} has no evidence for AI analysis")
            return doc

        ev0 = evidence_list[0]
        # Skip if already completed or skipped
        if ev0.get("ai") and ev0["ai"].get("status") in ("completed", "skipped"):
            logger.debug(f"Complaint {tracking_id} AI analysis already finished.")
            return doc

        # 1. Resolve Provider
        provider = self._provider_override or get_ai_provider()
        if not provider:
            logger.info(f"AI provider disabled or unconfigured. Skipping AI for {tracking_id}")
            ai_block = {
                "status": "skipped",
                "model_version": "disabled",
                "prompt_version": PROMPT_VERSION,
                "checked_at": datetime.now(timezone.utc),
                "error": "AI provider disabled or unconfigured",
            }
            return await self.complaint_repo.update_ai_analysis_result(
                tracking_id,
                ai_block=ai_block,
                severity="pending",
                severity_rank=0,
                category_mismatch=False,
            )

        # 2. Check Daily Call Limit ONLY for external paid API providers
        if getattr(provider, "is_external", False):
            within_budget = await self.check_and_increment_daily_limit()
            if not within_budget:
                logger.warning(
                    f"AI daily call limit reached ({settings.AI_DAILY_CALL_LIMIT}). Skipping {tracking_id}"
                )
                ai_block = {
                    "status": "skipped",
                    "model_version": getattr(provider, "model_version", "gemini"),
                    "prompt_version": PROMPT_VERSION,
                    "checked_at": datetime.now(timezone.utc),
                    "error": "daily_call_limit_exceeded",
                }
                return await self.complaint_repo.update_ai_analysis_result(
                    tracking_id,
                    ai_block=ai_block,
                    severity="pending",
                    severity_rank=0,
                    category_mismatch=False,
                )

        # 3. Read Public Resized Image Bytes
        # Resized, metadata-stripped copy only: no EXIF GPS, no citizen personal data
        key_public = ev0.get("key_public")
        if not key_public:
            ai_block = {
                "status": "failed",
                "model_version": getattr(provider, "model_version", "unknown"),
                "prompt_version": PROMPT_VERSION,
                "checked_at": datetime.now(timezone.utc),
                "error": "Missing key_public in evidence",
            }
            return await self.complaint_repo.update_ai_analysis_result(
                tracking_id,
                ai_block=ai_block,
                severity="pending",
                severity_rank=0,
                category_mismatch=False,
            )

        try:
            image_bytes = await self.storage.get_file(key_public)
        except Exception as exc:
            logger.error(f"Failed to read public image bytes for {tracking_id}: {exc}")
            ai_block = {
                "status": "failed",
                "model_version": getattr(provider, "model_version", "unknown"),
                "prompt_version": PROMPT_VERSION,
                "checked_at": datetime.now(timezone.utc),
                "error": f"Storage read error: {exc}",
            }
            return await self.complaint_repo.update_ai_analysis_result(
                tracking_id,
                ai_block=ai_block,
                severity="pending",
                severity_rank=0,
                category_mismatch=False,
            )

        # 4. Call Provider (retry once on transient error; graceful skip on AISkippedError)
        claimed_category = doc.get("category", "other")
        vision_res: Optional[VisionResult] = None
        last_error: Optional[Exception] = None

        for attempt in range(1, 3):
            try:
                vision_res = await provider.analyse(image_bytes, claimed_category)
                break
            except AISkippedError as skip_exc:
                logger.info("Skipping AI analysis for %s: %s", tracking_id, skip_exc.reason)
                ai_block = {
                    "status": "skipped",
                    "model_version": skip_exc.model_version,
                    "prompt_version": PROMPT_VERSION,
                    "checked_at": datetime.now(timezone.utc),
                    "error": skip_exc.reason[:300],
                }
                return await self.complaint_repo.update_ai_analysis_result(
                    tracking_id,
                    ai_block=ai_block,
                    severity="pending",
                    severity_rank=0,
                    category_mismatch=False,
                )
            except Exception as exc:
                last_error = exc
                logger.warning(
                    f"AI analysis attempt {attempt} failed for {tracking_id}: {exc}"
                )
                if attempt < 2:
                    await asyncio.sleep(0.5)

        if not vision_res:
            error_msg = str(last_error) if last_error else "Unknown AI provider error"
            logger.error(f"AI analysis failed for {tracking_id} after retries: {error_msg}")
            ai_block = {
                "status": "failed",
                "model_version": getattr(provider, "model_version", "unknown"),
                "prompt_version": PROMPT_VERSION,
                "checked_at": datetime.now(timezone.utc),
                "error": error_msg[:300],
            }
            return await self.complaint_repo.update_ai_analysis_result(
                tracking_id,
                ai_block=ai_block,
                severity="pending",
                severity_rank=0,
                category_mismatch=False,
            )

        # 5. Process Successful AI Result
        top_preds = vision_res.top_predictions or [
            {"category": vision_res.category, "confidence": vision_res.category_confidence}
        ]
        ai_block = {
            "status": "completed",
            "model_version": vision_res.model_version,
            "prompt_version": vision_res.prompt_version,
            "checked_at": datetime.now(timezone.utc),
            "category": vision_res.category,
            "category_confidence": vision_res.category_confidence,
            "top_predictions": top_preds,
            "severity": vision_res.severity,
            "likely_ai_generated": vision_res.likely_ai_generated,
            "ai_generated_confidence": vision_res.ai_generated_confidence,
            "scene_description": vision_res.scene_description,
            "dataset_hash": vision_res.dataset_hash,
            "is_simulated": bool(getattr(vision_res, "is_simulated", False)),
            "is_pilot": bool(
                getattr(vision_res, "is_pilot", False) or settings.AI_PILOT_ADVISORY
            ),
            "fine_category": getattr(vision_res, "fine_category", None),
            "is_civic_issue": getattr(vision_res, "is_civic_issue", None),
            "relevance_reason": getattr(vision_res, "relevance_reason", None),
            "recommended_department": getattr(vision_res, "recommended_department", None),
            "visual_quality": getattr(vision_res, "visual_quality", None),
            "defect_presence_status": getattr(vision_res, "defect_presence_status", None),
            "defect_presence_confidence": getattr(vision_res, "defect_presence_confidence", None),
            "severity_confidence": getattr(vision_res, "severity_confidence", None),
            "severity_source": getattr(vision_res, "severity_source", None),
            "severity_evidence": getattr(vision_res, "severity_evidence", None),
            "uncertainty_status": getattr(vision_res, "uncertainty_status", None),
            "error": None,
        }

        # Category mismatch check (settings override -> model manifest threshold -> 0.7 default)
        threshold = (
            float(settings.AI_CATEGORY_MISMATCH_THRESHOLD)
            if settings.AI_CATEGORY_MISMATCH_THRESHOLD is not None
            else (
                float(vision_res.mismatch_threshold)
                if vision_res.mismatch_threshold is not None
                else 0.7
            )
        )
        is_mismatch = False
        if vision_res.category != claimed_category:
            if (vision_res.category_confidence or 0.0) >= threshold:
                is_mismatch = True

        # Severity rank
        severity = vision_res.severity or "pending"
        rank_map = {"high": 3, "medium": 2, "low": 1, "pending": 0}
        severity_rank = rank_map.get(severity, 0)

        # 6. Trust Score Recalculation (only when a provider explicitly flags synthetic media)
        existing_trust = ev0.get("trust", {})
        trust_update_doc: Optional[Dict[str, Any]] = None
        audit_entry: Optional[Dict[str, Any]] = None

        if vision_res.likely_ai_generated is True and (
            (vision_res.ai_generated_confidence or 0.0)
            >= settings.AI_GENERATED_SUSPECT_THRESHOLD
        ):
            penalty_pts = TrustScoreConfig().ai_generated_pts
            trust_update_doc = recompute_trust_score(
                existing_trust=existing_trust,
                penalty_key="ai_generated_suspected",
                penalty_pts=penalty_pts,
                flag="ai_generated_suspected",
            )
            audit_entry = {
                "action": "trust_score_recomputed",
                "reason": f"AI flagged image as likely AI-generated ({penalty_pts} pts)",
                "old_score": existing_trust.get("score"),
                "new_score": trust_update_doc["score"],
                "at": datetime.now(timezone.utc),
            }

        # 7. Atomic Mongo Update
        updated = await self.complaint_repo.update_ai_analysis_result(
            tracking_id=tracking_id,
            ai_block=ai_block,
            severity=severity,
            severity_rank=severity_rank,
            category_mismatch=is_mismatch,
            trust_score_doc=trust_update_doc,
            audit_entry=audit_entry,
        )
        # 8. Recalculate AI Priority Score now that AI severity & confidence are stored
        try:
            from app.services.priority.priority_service import safe_calculate_complaint_priority

            await safe_calculate_complaint_priority(tracking_id)
        except Exception as exc:
            logger.debug("Deferred priority recalc after AI analysis for %s: %s", tracking_id, exc)
        return updated
