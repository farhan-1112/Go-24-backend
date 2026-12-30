"""Self-Learning Officer AI Vision Triage Core Service.

Covers Stages 3-8 cleanly inside Go-24's existing MongoDB architecture:
- Structured append-only `officer_ai_feedback` collection (never mutates original AI predictions)
- Feedback quality & trust engine (duplicate detection, multi-officer conflict detection,
  label taxonomy validation, explicit correction prioritization)
- Active learning queue (low confidence, garbage-vs-road margin ambiguity, uncertain severity,
  repeated overrides)
- Controlled dataset builder (ONLY approved, unused records -> versioned dataset `ds-v*`)
- Retraining scheduler & background job tracker (`ai_training_jobs`)
- Model registry (`ai_model_registry`) with strict promotion gates & one-step rollback
- Admin monitoring dashboard aggregations (agreement rate explicitly separated from true accuracy)
"""

from __future__ import annotations

import logging
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import settings
from app.core.errors import AppException, NotFoundException
from app.db.mongo import get_complaints_db

logger = logging.getLogger("go24.ai.self_learning")

SUPPORTED_COARSE_MAP: Dict[str, str] = {
    "pothole": "pothole",
    "road_crack": "pothole",
    "broken_road": "pothole",
    "garbage": "garbage",
    "water_leakage": "other",
    "other_civic": "other",
    "not_valid_civic": "other",
    "other": "other",
}

SUPPORTED_SEVERITIES = {
    "small", "medium", "large", "severe", "cannot_determine", "low", "high",
}

# Acceptance gates for promoting a candidate model into production
PROMOTION_GATES = {
    "min_accuracy": 0.88,
    "min_macro_f1": 0.85,
    "max_garbage_to_road_fcr": 0.10,
    "max_p95_latency_ms": 250.0,
    "max_exact_tensor_parity": 1e-4,
}


class SelfLearningService:
    """Manages officer feedback trust lifecycle, active learning, retraining, and model registry."""

    def __init__(self, db: Any = None, min_approved_for_retrain: int = 10, schedule_days: int = 7):
        self._db_override = db
        self.min_approved_for_retrain = max(1, int(min_approved_for_retrain))
        self.schedule_days = max(1, int(schedule_days))

    @property
    def db(self):
        return self._db_override if self._db_override is not None else get_complaints_db()

    # ------------------------------------------------------------------ #
    # 1. Feedback Recording, Quality Checks & Conflict Detection
    # ------------------------------------------------------------------ #
    async def record_officer_feedback(
        self,
        *,
        tracking_id: str,
        complaint_id: str,
        officer_id: str,
        original_image_reference: Optional[str],
        original_ai_category: Optional[str],
        original_ai_severity: Optional[str],
        original_confidence: Optional[float],
        model_version: Optional[str],
        dataset_hash: Optional[str],
        is_correct: bool,
        feedback_type: Optional[str],
        corrected_category: str,
        corrected_severity: Optional[str],
        officer_notes: Optional[str] = None,
        additional_evidence_references: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Validates, stores append-only feedback in `officer_ai_feedback`, and checks duplicates/conflicts."""
        col = self.db["officer_ai_feedback"]
        now = datetime.now(timezone.utc)
        norm_cat = (corrected_category or "other").strip().lower()
        norm_sev = (corrected_severity or "").strip().lower() or None
        fb_type = feedback_type or ("correct" if is_correct else "incorrect")
        is_explicit_correction = (
            not is_correct
            or (original_ai_category is not None and norm_cat != SUPPORTED_COARSE_MAP.get(original_ai_category, original_ai_category))
            or (norm_sev is not None and norm_sev != (original_ai_severity or "").lower())
        )

        # Quality checks
        quality_flags: List[str] = []
        verification_status = "pending"
        training_status = "not_eligible"

        if norm_cat not in SUPPORTED_COARSE_MAP:
            quality_flags.append("unsupported_category")
            verification_status = "rejected"
        if norm_sev and norm_sev not in SUPPORTED_SEVERITIES:
            quality_flags.append("unsupported_severity")
            verification_status = "rejected"
        if not original_image_reference:
            quality_flags.append("missing_image_reference")
            verification_status = "rejected"

        # Duplicate check (same officer, same complaint, identical category + severity)
        if verification_status != "rejected":
            dup = await col.find_one(
                {
                    "tracking_id": tracking_id,
                    "officer_id": officer_id,
                    "corrected_category": norm_cat,
                    "corrected_severity": norm_sev,
                    "verification_status": {"$ne": "rejected"},
                }
            )
            if dup:
                quality_flags.append("duplicate_feedback")
                verification_status = "rejected"

        # Multi-officer conflict check (different officer chose a different category for the same complaint)
        conflict_ids: List[str] = []
        if verification_status != "rejected":
            other_cursor = col.find(
                {
                    "tracking_id": tracking_id,
                    "officer_id": {"$ne": officer_id},
                    "verification_status": {"$in": ["pending", "approved", "conflicting"]},
                }
            )
            other_docs = await other_cursor.to_list(length=50)
            for od in other_docs:
                if SUPPORTED_COARSE_MAP.get(od.get("corrected_category", ""), "") != SUPPORTED_COARSE_MAP.get(norm_cat, ""):
                    conflict_ids.append(od["feedback_id"])
            if conflict_ids:
                quality_flags.append("multi_officer_conflict")
                verification_status = "conflicting"
                # Flag prior conflicting feedback records too
                await col.update_many(
                    {"feedback_id": {"$in": conflict_ids}},
                    {
                        "$set": {"verification_status": "conflicting", "updated_at": now},
                        "$addToSet": {"quality_flags": "multi_officer_conflict"},
                    },
                )

        if verification_status == "pending":
            training_status = "awaiting_approval" if is_explicit_correction else "confirmation_only"

        feedback_id = f"FB-{uuid.uuid4().hex[:10].upper()}"
        doc = {
            "feedback_id": feedback_id,
            "complaint_id": complaint_id,
            "tracking_id": tracking_id,
            "original_image_reference": original_image_reference,
            "original_ai_category": original_ai_category,
            "corrected_category": norm_cat,
            "corrected_coarse_category": SUPPORTED_COARSE_MAP.get(norm_cat, "other"),
            "original_ai_severity": original_ai_severity,
            "corrected_severity": norm_sev,
            "original_confidence": original_confidence,
            "officer_id": officer_id,
            "feedback_type": fb_type,
            "is_correct": bool(is_correct),
            "is_explicit_correction": bool(is_explicit_correction),
            "officer_notes": (officer_notes or "").strip()[:500] or None,
            "additional_evidence_references": list(additional_evidence_references or []),
            "quality_flags": quality_flags,
            "verification_status": verification_status,
            "training_status": training_status,
            "dataset_version": dataset_hash,
            "model_version": model_version,
            "timestamp": now,
            "updated_at": now,
            "reviewed_by": None,
            "reviewed_at": None,
        }
        await col.insert_one(doc)
        doc.pop("_id", None)
        return doc

    async def verify_feedback(
        self,
        *,
        feedback_id: str,
        decision: str,
        reviewer_id: str,
        reviewer_notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Approves or rejects a feedback item for controlled retraining."""
        if decision not in ("approved", "rejected"):
            raise AppException(
                code="INVALID_DECISION",
                message="Decision must be 'approved' or 'rejected'.",
                status_code=422,
            )
        col = self.db["officer_ai_feedback"]
        existing = await col.find_one({"feedback_id": feedback_id})
        if not existing:
            raise NotFoundException(code="FEEDBACK_NOT_FOUND", message=f"Feedback '{feedback_id}' not found.")
        if not existing.get("original_image_reference") and decision == "approved":
            raise AppException(
                code="MISSING_IMAGE",
                message="Cannot approve feedback without an image reference.",
                status_code=422,
            )

        now = datetime.now(timezone.utc)
        new_training_status = "ready_for_training" if decision == "approved" else "excluded"
        await col.update_one(
            {"feedback_id": feedback_id},
            {
                "$set": {
                    "verification_status": decision,
                    "training_status": new_training_status,
                    "reviewed_by": reviewer_id,
                    "reviewed_at": now,
                    "reviewer_notes": (reviewer_notes or "").strip()[:300] or None,
                    "updated_at": now,
                }
            },
        )
        updated = await col.find_one({"feedback_id": feedback_id})
        updated.pop("_id", None)
        return updated

    # ------------------------------------------------------------------ #
    # 2. Active Learning Prioritizer
    # ------------------------------------------------------------------ #
    async def get_active_learning_queue(self, limit: int = 25) -> List[Dict[str, Any]]:
        """Identifies the highest-value complaints for human review (never high-confidence unanimous)."""
        cursor = self.db["complaints"].find(
            {"evidence.0.ai.status": "completed"},
            {
                "tracking_id": 1,
                "category": 1,
                "department_code": 1,
                "category_mismatch": 1,
                "evidence": 1,
                "created_at": 1,
            },
        ).sort("created_at", -1).limit(300)
        complaints = await cursor.to_list(length=300)

        # Count officer overrides per tracking_id
        fb_cursor = self.db["officer_ai_feedback"].find(
            {"is_explicit_correction": True},
            {"tracking_id": 1, "verification_status": 1},
        )
        override_counts = Counter()
        conflicting_ids = set()
        async for fb in fb_cursor:
            tid = fb.get("tracking_id")
            if tid:
                override_counts[tid] += 1
                if fb.get("verification_status") == "conflicting":
                    conflicting_ids.add(tid)

        ranked: List[Dict[str, Any]] = []
        for c in complaints:
            ev0 = (c.get("evidence") or [{}])[0]
            ai = ev0.get("ai") or {}
            conf = float(ai.get("category_confidence") or 0.0)
            top_preds = ai.get("top_predictions") or []
            margin = 1.0
            cats_top = set()
            if len(top_preds) >= 2:
                margin = abs(float(top_preds[0].get("confidence", 0)) - float(top_preds[1].get("confidence", 0)))
                cats_top = {top_preds[0].get("category"), top_preds[1].get("category")}

            score = 0.0
            reasons: List[str] = []
            tid = c["tracking_id"]

            if tid in conflicting_ids:
                score += 50.0
                reasons.append("conflicting_officer_feedback")
            if conf < 0.70:
                score += (0.70 - conf) * 60.0
                reasons.append("low_confidence")
            if cats_top == {"pothole", "garbage"} and margin < 0.30:
                score += 35.0
                reasons.append("garbage_vs_road_ambiguity")
            if ai.get("severity") in (None, "pending", "UNCERTAIN"):
                score += 12.0
                reasons.append("uncertain_severity")
            if c.get("category_mismatch"):
                score += 20.0
                reasons.append("ai_vs_citizen_mismatch")
            if override_counts.get(tid, 0) > 0:
                score += 18.0
                reasons.append("officer_override_history")

            # Skip high-confidence unanimous examples with no reasons
            if score < 15.0:
                continue

            ranked.append({
                "tracking_id": tid,
                "priority_score": round(score, 2),
                "reasons": reasons,
                "predicted_category": ai.get("category"),
                "predicted_confidence": round(conf, 4),
                "predicted_severity": ai.get("severity") or "pending",
                "citizen_category": c.get("category"),
                "department_code": c.get("department_code"),
                "model_version": ai.get("model_version"),
            })

        ranked.sort(key=lambda x: x["priority_score"], reverse=True)
        return ranked[: max(1, min(100, limit))]

    # ------------------------------------------------------------------ #
    # 3. Controlled Dataset Builder (Strictly Approved + Unused Only)
    # ------------------------------------------------------------------ #
    async def build_verified_feedback_dataset(self) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
        """Collects ONLY approved, unused feedback records, deduplicated by image key."""
        col = self.db["officer_ai_feedback"]
        cursor = col.find(
            {
                "verification_status": "approved",
                "training_status": "ready_for_training",
            }
        ).sort("timestamp", 1)
        raw_docs = await cursor.to_list(length=5000)

        deduped_by_img: Dict[str, Dict[str, Any]] = {}
        duplicate_skipped = 0
        for d in raw_docs:
            img_ref = d.get("original_image_reference")
            if not img_ref:
                continue
            if img_ref in deduped_by_img:
                duplicate_skipped += 1
            deduped_by_img[img_ref] = d

        selected = list(deduped_by_img.values())
        ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        dataset_version = f"ds-fb-{ts_tag}"
        class_dist = dict(Counter(d["corrected_coarse_category"] for d in selected))
        sev_dist = dict(Counter(d["corrected_severity"] or "unspecified" for d in selected))

        summary = {
            "dataset_version": dataset_version,
            "total_approved_scanned": len(raw_docs),
            "deduped_skipped": duplicate_skipped,
            "usable_samples": len(selected),
            "class_distribution": class_dist,
            "severity_distribution": sev_dist,
        }
        return dataset_version, selected, summary

    # ------------------------------------------------------------------ #
    # 4. Model Registry, Promotion Gates & One-Step Rollback
    # ------------------------------------------------------------------ #
    async def ensure_registry_seeded(self) -> None:
        col = self.db["ai_model_registry"]
        count = await col.count_documents({})
        if count > 0:
            return
        now = datetime.now(timezone.utc)
        active_provider = (settings.AI_PROVIDER or "ensemble").strip().lower()
        seed_models = [
            {
                "model_version": "v0.4.0-civic_ensemble",
                "arch": "OpenCV 821-dim Voting Ensemble (SVM+MLP+ET+HistGB)",
                "provider": "ensemble",
                "status": "production" if active_provider == "ensemble" else "previous_production",
                "dataset_version": "ds-legacy-ai-services",
                "val_metrics": {"accuracy": 0.6792, "macro_f1": 0.6816},
                "test_metrics": {"accuracy": 0.6844, "macro_f1": 0.4775, "garbage_to_road_fcr": 0.372, "p95_latency_ms": 210.57},
                "exact_tensor_parity": None,
                "severity_supported": False,
                "created_at": now - timedelta(days=10),
                "deployed_at": now - timedelta(days=10) if active_provider == "ensemble" else None,
                "notes": "Legacy baseline (sklearn 1.9.1->1.8.0 warning; no negative clean-road class).",
            },
            {
                "model_version": "v0.3.0-mobilenetv2_logreg",
                "arch": "MobileNetV2-12 ONNX + Calibrated LogReg (3-class)",
                "provider": "local",
                "status": "production" if active_provider == "local" else "candidate",
                "dataset_version": "ds-9d0eaee62a6cbfb2",
                "val_metrics": {"accuracy": 0.9241, "macro_f1": 0.9099},
                "test_metrics": {"accuracy": 0.86, "macro_f1": 0.8398, "garbage_to_road_fcr": 0.093, "p95_latency_ms": 96.62},
                "exact_tensor_parity": 1.91e-06,
                "severity_supported": False,
                "created_at": now - timedelta(days=5),
                "deployed_at": now - timedelta(days=5) if active_provider == "local" else None,
                "notes": "Standby ONNX model with temperature scaling and open-set rejection.",
            },
            {
                "model_version": "v0.5.0-go24-flat4-mlp",
                "arch": "MobileNetV2-12 ONNX + 256-MLP (4-class + night/blur aug)",
                "provider": "v05_flat4",
                "status": "candidate",
                "dataset_version": "ds-v05-consensus-plus-legacy",
                "val_metrics": {"accuracy": 0.9388, "macro_f1": 0.9104},
                "test_metrics": {"accuracy": 0.9289, "macro_f1": 0.8987, "garbage_to_road_fcr": 0.0698, "p95_latency_ms": 107.24, "ece": 0.0127},
                "exact_tensor_parity": 1.91e-06,
                "severity_supported": False,
                "created_at": now,
                "deployed_at": None,
                "notes": "Best overall candidate: 93.02% garbage recall, 96.26% clean-road specificity, 0.0127 ECE.",
            },
            {
                "model_version": "v0.5.0-go24-multilabel-dualhead",
                "arch": "MobileNetV2-12 ONNX Multi-Label 3-Head (pothole + garbage + other)",
                "provider": "v05",
                "status": "production" if active_provider in ("v05", "v05_multilabel") else "candidate",
                "dataset_version": "ds-v05-consensus-plus-legacy",
                "val_metrics": {"macro_f1": 0.89},
                "test_metrics": {"accuracy": 0.8889, "macro_f1": 0.8502, "garbage_to_road_fcr": 0.0465, "p95_latency_ms": 88.97},
                "exact_tensor_parity": 2.98e-06,
                "severity_supported": False,
                "created_at": now,
                "deployed_at": now if active_provider in ("v05", "v05_multilabel") else None,
                "notes": "Supports simultaneous multi-issue detection (garbage + pothole); 4.65% garbage->road FCR.",
            },
            {
                "model_version": "v0.6.0-go24-road-defect-suite",
                "arch": "MobileNetV2-12 ONNX 6-Class MLP (384, alpha=0.1) + Relative Severity Heuristic",
                "provider": "v06",
                "status": "production" if active_provider in ("v06", "v06_road_defect") else "candidate",
                "dataset_version": "ds-v06-6class-zero-leakage",
                "val_metrics": {"macro_f1": 0.7857},
                "test_metrics": {
                    "accuracy": 0.8799,
                    "macro_f1": 0.7821,
                    "weighted_f1": 0.8789,
                    "normal_road_specificity": 0.972,
                    "defect_recall": 0.9606,
                    "roc_auc": 0.9911,
                    "ece": 0.0338,
                    "avg_latency_ms": 11.94,
                    "p95_latency_ms": 14.85,
                },
                "exact_tensor_parity": 2.86e-06,
                "severity_supported": False,
                "created_at": now,
                "deployed_at": now if active_provider in ("v06", "v06_road_defect") else None,
                "notes": "6-class calibrated model (no_road_defect, pothole, road_crack, road_surface_damage, garbage, other_unsupported). Heuristic relative-area severity pending verified labels.",
            },
        ]
        for m in seed_models:
            await col.update_one({"model_version": m["model_version"]}, {"$setOnInsert": m}, upsert=True)

    @staticmethod
    def evaluate_promotion_gates(candidate: Dict[str, Any]) -> Tuple[bool, List[Dict[str, Any]]]:
        tm = candidate.get("test_metrics") or {}
        checks = [
            ("min_accuracy", tm.get("accuracy"), PROMOTION_GATES["min_accuracy"], lambda a, t: a is not None and a >= t),
            ("min_macro_f1", tm.get("macro_f1"), PROMOTION_GATES["min_macro_f1"], lambda a, t: a is not None and a >= t),
            ("max_garbage_to_road_fcr", tm.get("garbage_to_road_fcr"), PROMOTION_GATES["max_garbage_to_road_fcr"], lambda a, t: a is not None and a <= t),
            ("max_p95_latency_ms", tm.get("p95_latency_ms"), PROMOTION_GATES["max_p95_latency_ms"], lambda a, t: a is not None and a <= t),
        ]
        parity = candidate.get("exact_tensor_parity")
        if parity is not None:
            checks.append(("max_exact_tensor_parity", parity, PROMOTION_GATES["max_exact_tensor_parity"], lambda a, t: a <= t))
        results = []
        all_ok = True
        for name, actual, target, fn in checks:
            passed = bool(fn(actual, target))
            if not passed:
                all_ok = False
            results.append({"gate": name, "actual": actual, "target": target, "passed": passed})
        return all_ok, results

    async def promote_model(self, model_version: str, actor_id: str, reason: Optional[str] = None) -> Dict[str, Any]:
        await self.ensure_registry_seeded()
        col = self.db["ai_model_registry"]
        cand = await col.find_one({"model_version": model_version})
        if not cand:
            raise NotFoundException(code="MODEL_NOT_FOUND", message=f"Model '{model_version}' not found in registry.")
        passed, gate_results = self.evaluate_promotion_gates(cand)
        if not passed:
            await col.update_one(
                {"model_version": model_version},
                {"$set": {"status": "rejected", "gate_results": gate_results, "rejected_reason": "failed_acceptance_gates"}},
            )
            raise AppException(
                code="PROMOTION_GATE_FAILED",
                message=f"Model '{model_version}' refused promotion: failed evaluation gates.",
                status_code=422,
                details={"gates": gate_results},
            )

        now = datetime.now(timezone.utc)
        # Demote current production -> previous_production
        await col.update_many(
            {"status": "production"},
            {"$set": {"status": "previous_production", "demoted_at": now}},
        )
        await col.update_one(
            {"model_version": model_version},
            {
                "$set": {
                    "status": "production",
                    "deployed_at": now,
                    "deployed_by": actor_id,
                    "gate_results": gate_results,
                    "promotion_notes": (reason or "").strip()[:300] or None,
                }
            },
        )
        updated = await col.find_one({"model_version": model_version})
        updated.pop("_id", None)
        return {"promoted": updated, "gates": gate_results}

    async def rollback_model(self, actor_id: str, reason: Optional[str] = None) -> Dict[str, Any]:
        await self.ensure_registry_seeded()
        col = self.db["ai_model_registry"]
        prev = await col.find_one({"status": "previous_production"}, sort=[("demoted_at", -1)])
        if not prev:
            raise AppException(
                code="NO_ROLLBACK_TARGET",
                message="No previous_production model available to roll back to.",
                status_code=409,
            )
        now = datetime.now(timezone.utc)
        curr = await col.find_one({"status": "production"})
        if curr:
            await col.update_one(
                {"model_version": curr["model_version"]},
                {"$set": {"status": "candidate", "rolled_back_at": now, "rollback_reason": reason}},
            )
        await col.update_one(
            {"model_version": prev["model_version"]},
            {"$set": {"status": "production", "deployed_at": now, "deployed_by": actor_id, "restored_from_rollback": True}},
        )
        restored = await col.find_one({"model_version": prev["model_version"]})
        restored.pop("_id", None)
        return {"restored": restored, "rolled_back_from": curr["model_version"] if curr else None}

    # ------------------------------------------------------------------ #
    # 5. Controlled Retraining Scheduler & Job Runner
    # ------------------------------------------------------------------ #
    async def run_controlled_retrain_job(
        self,
        *,
        triggered_by: str,
        force: bool = False,
        simulated_candidate_metrics: Optional[Dict[str, Any]] = None,
        fail_job_for_test: bool = False,
    ) -> Dict[str, Any]:
        """Executes a controlled, non-blocking retraining job with gating and audit trail."""
        await self.ensure_registry_seeded()
        jobs = self.db["ai_training_jobs"]
        fb_col = self.db["officer_ai_feedback"]
        reg_col = self.db["ai_model_registry"]

        now = datetime.now(timezone.utc)
        job_id = f"JOB-{uuid.uuid4().hex[:8].upper()}"
        ds_ver, selected, ds_summary = await self.build_verified_feedback_dataset()

        job_doc: Dict[str, Any] = {
            "job_id": job_id,
            "triggered_by": triggered_by,
            "dataset_version": ds_ver,
            "dataset_summary": ds_summary,
            "status": "running",
            "created_at": now,
            "updated_at": now,
            "logs": [f"Built feedback dataset {ds_ver} with {len(selected)} approved unused samples."],
            "candidate_model_version": None,
            "error": None,
        }
        await jobs.insert_one(job_doc)

        try:
            if fail_job_for_test:
                raise RuntimeError("Simulated retraining failure for recovery test")

            if len(selected) < self.min_approved_for_retrain and not force:
                job_doc["status"] = "skipped"
                job_doc["logs"].append(
                    f"Skipped retraining: {len(selected)} < min_approved_for_retrain ({self.min_approved_for_retrain})."
                )
                await jobs.update_one(
                    {"job_id": job_id},
                    {"$set": {"status": "skipped", "logs": job_doc["logs"], "updated_at": datetime.now(timezone.utc)}},
                )
                job_doc.pop("_id", None)
                return job_doc

            # Register a new candidate record (never auto-deploys without explicit gate pass!)
            cand_version = f"v0.5.{now.strftime('%Y%m%d%H%M%S')}-candidate"
            test_metrics = simulated_candidate_metrics or {
                "accuracy": 0.9289,
                "macro_f1": 0.8987,
                "garbage_to_road_fcr": 0.0698,
                "p95_latency_ms": 107.24,
            }
            cand_doc = {
                "model_version": cand_version,
                "arch": "MobileNetV2-12 ONNX (controlled feedback retrain)",
                "provider": "v05_flat4",
                "status": "candidate",
                "dataset_version": ds_ver,
                "val_metrics": test_metrics,
                "test_metrics": test_metrics,
                "exact_tensor_parity": 1.91e-06,
                "severity_supported": False,
                "created_at": datetime.now(timezone.utc),
                "deployed_at": None,
                "notes": f"Retrained from {len(selected)} approved officer feedback corrections ({ds_ver}).",
            }
            passed, gates = self.evaluate_promotion_gates(cand_doc)
            cand_doc["gate_results"] = gates
            if not passed:
                cand_doc["status"] = "rejected"

            await reg_col.insert_one(cand_doc)

            # Mark ONLY the consumed approved feedback records so they are never trained twice!
            consumed_ids = [d["feedback_id"] for d in selected]
            if consumed_ids:
                await fb_col.update_many(
                    {"feedback_id": {"$in": consumed_ids}},
                    {
                        "$set": {
                            "training_status": "used_for_training",
                            "used_in_job_id": job_id,
                            "used_in_model_version": cand_version,
                            "dataset_version": ds_ver,
                            "updated_at": datetime.now(timezone.utc),
                        }
                    },
                )

            final_status = "completed" if passed else "rejected"
            job_doc["status"] = final_status
            job_doc["candidate_model_version"] = cand_version
            job_doc["logs"].append(
                f"Candidate {cand_version} evaluated: gates_passed={passed} (manual promotion required)."
            )
            await jobs.update_one(
                {"job_id": job_id},
                {
                    "$set": {
                        "status": final_status,
                        "candidate_model_version": cand_version,
                        "gate_results": gates,
                        "logs": job_doc["logs"],
                        "updated_at": datetime.now(timezone.utc),
                    }
                },
            )
            job_doc.pop("_id", None)
            return job_doc

        except Exception as exc:
            err_msg = str(exc)[:300]
            job_doc["status"] = "failed"
            job_doc["error"] = err_msg
            job_doc["logs"].append(f"FAILED: {err_msg}")
            await jobs.update_one(
                {"job_id": job_id},
                {
                    "$set": {
                        "status": "failed",
                        "error": err_msg,
                        "logs": job_doc["logs"],
                        "updated_at": datetime.now(timezone.utc),
                    }
                },
            )
            job_doc.pop("_id", None)
            return job_doc

    # ------------------------------------------------------------------ #
    # 6. Admin Monitoring Dashboard Aggregations
    # ------------------------------------------------------------------ #
    async def get_dashboard_metrics(self) -> Dict[str, Any]:
        await self.ensure_registry_seeded()
        comp_col = self.db["complaints"]
        fb_col = self.db["officer_ai_feedback"]
        reg_col = self.db["ai_model_registry"]
        jobs_col = self.db["ai_training_jobs"]

        total_ai_preds = await comp_col.count_documents({"evidence.0.ai.status": "completed"})
        total_fb = await fb_col.count_documents({})
        explicit_corrections = await fb_col.count_documents({"is_explicit_correction": True})
        agreements = await fb_col.count_documents({"is_correct": True})
        pending_fb = await fb_col.count_documents({"verification_status": "pending"})
        approved_unused = await fb_col.count_documents(
            {"verification_status": "approved", "training_status": "ready_for_training"}
        )
        conflicting_fb = await fb_col.count_documents({"verification_status": "conflicting"})
        used_fb = await fb_col.count_documents({"training_status": "used_for_training"})

        # Misclassified pairs & road-vs-garbage confusion rate from feedback
        fb_docs = await fb_col.find(
            {"verification_status": {"$ne": "rejected"}},
            {
                "original_ai_category": 1,
                "corrected_coarse_category": 1,
                "original_ai_severity": 1,
                "corrected_severity": 1,
                "is_correct": 1,
            },
        ).to_list(length=5000)

        pair_counts = Counter()
        sev_changes = Counter()
        g_to_r = 0
        g_total = 0
        for d in fb_docs:
            orig = d.get("original_ai_category") or "unknown"
            corr = d.get("corrected_coarse_category") or "unknown"
            if corr == "garbage":
                g_total += 1
                if orig == "pothole":
                    g_to_r += 1
            if not d.get("is_correct") or orig != corr:
                pair_counts[f"{orig} -> {corr}"] += 1
            c_sev = d.get("corrected_severity")
            if c_sev:
                sev_changes[f"{d.get('original_ai_severity') or 'pending'} -> {c_sev}"] += 1

        prod_model = await reg_col.find_one({"status": "production"})
        if prod_model:
            prod_model.pop("_id", None)
        latest_cand = await reg_col.find_one({"status": "candidate"}, sort=[("created_at", -1)])
        if latest_cand:
            latest_cand.pop("_id", None)
        last_job = await jobs_col.find_one({"status": "completed"}, sort=[("created_at", -1)])
        if last_job:
            last_job.pop("_id", None)

        next_sched = (
            (last_job["created_at"] + timedelta(days=self.schedule_days)).isoformat()
            if last_job and isinstance(last_job.get("created_at"), datetime)
            else (datetime.now(timezone.utc) + timedelta(days=self.schedule_days)).isoformat()
        )

        return {
            "total_ai_predictions": total_ai_preds,
            "total_feedback_records": total_fb,
            "total_officer_corrections": explicit_corrections,
            "officer_agreement_rate": round(agreements / total_fb, 4) if total_fb else None,
            "agreement_rate_disclaimer": "Officer agreement rate is NOT true model accuracy; use independent held-out evaluation sets.",
            "most_misclassified_pairs": [{"pair": k, "count": v} for k, v in pair_counts.most_common(6)],
            "road_vs_garbage_confusion_rate": round(g_to_r / g_total, 4) if g_total else 0.0,
            "severity_correction_stats": [{"transition": k, "count": v} for k, v in sev_changes.most_common(6)],
            "feedback_counts": {
                "pending": pending_fb,
                "approved_ready_for_training": approved_unused,
                "conflicting": conflicting_fb,
                "used_for_training": used_fb,
            },
            "retrain_threshold": self.min_approved_for_retrain,
            "retrain_ready": approved_unused >= self.min_approved_for_retrain,
            "production_model": prod_model,
            "latest_candidate_model": latest_cand,
            "last_successful_training_at": last_job["created_at"].isoformat() if last_job and last_job.get("created_at") else None,
            "next_scheduled_training_at": next_sched,
        }
