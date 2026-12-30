"""Go-24 Unified AI Complaint Decision Engine (v1.0.0).

Integrates four independent modules into ONE deterministic, explainable complaint assessment:
  1. AI Vision Trigger (what issue is visible & confidence)
  2. Evidence Integrity Module (technical reliability & SHA-256 integrity)
  3. Duplicate Complaint Detection (reused photo vs. multi-citizen public impact)
  4. AI Complaint Priority Scorer (urgency/danger of the physical issue)

Design principles:
  - Never averages the four scores together — each measures a distinct dimension.
  - Never invents predictions when a module is missing/unavailable (marks PARTIAL).
  - Never lowers urgency/priority because an evidence score is low or a report is duplicated.
  - Distinguishes reused photographs (evidence integrity warning) from multiple citizens
    reporting the same physical civic issue (public impact signal).
  - Deterministic rule-based officer recommendations (no LLM invention).
  - Preserves every module's original output and keeps human officers authoritative.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

UNIFIED_ENGINE_VERSION = "1.0.0"

SUPPORTED_CIVIC_CATEGORIES = {
    "pothole",
    "road_damage",
    "road_crack",
    "broken_road",
    "garbage",
    "water_supply",
    "water_leakage",
    "drainage",
    "streetlight",
}

VISION_MIN_CONFIDENCE = 0.55


def _now_iso(dt: Optional[datetime] = None) -> str:
    return (dt or datetime.now(timezone.utc)).isoformat()


def _make_assessment_id(complaint_id: str, version: int, generated_at_iso: str) -> str:
    raw = f"{complaint_id}:v{version}:{generated_at_iso}".encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()[:10].upper()
    return f"UA-{complaint_id}-V{version}-{digest}"


class UnifiedComplaintDecisionEngine:
    """Central deterministic decision engine combining all four Go-24 modules."""

    def __init__(self, *, vision_min_confidence: float = VISION_MIN_CONFIDENCE) -> None:
        self.vision_min_confidence = float(vision_min_confidence)

    def evaluate(
        self,
        *,
        complaint_id: str,
        complaint_category: Optional[str] = None,
        vision_result: Optional[Dict[str, Any]] = None,
        evidence_integrity: Optional[Dict[str, Any]] = None,
        duplicate_result: Optional[Dict[str, Any]] = None,
        priority_result: Optional[Dict[str, Any]] = None,
        assessment_version: int = 1,
        generated_at: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        ts_iso = _now_iso(generated_at)
        missing_modules: List[str] = []
        risk_flags: List[str] = []
        explanations: List[str] = []
        model_versions: Dict[str, str] = {
            "unified_decision_engine": UNIFIED_ENGINE_VERSION,
        }

        # ------------------------------------------------------------------ #
        # 1. AI Vision Trigger
        # ------------------------------------------------------------------ #
        vision_available = isinstance(vision_result, dict) and bool(
            vision_result.get("category") or vision_result.get("detected_category") or vision_result.get("fine_category")
        )
        detected_category: Optional[str] = None
        vision_confidence: Optional[float] = None
        category_status = "UNAVAILABLE"
        vision_module_out: Dict[str, Any]

        if not vision_available:
            missing_modules.append("ai_vision")
            risk_flags.append("missing_ai_vision")
            category_status = "MANUAL_CATEGORY_VERIFICATION_REQUIRED"
            vision_module_out = {
                "source_module": "ai_vision",
                "evaluation_status": "UNAVAILABLE",
                "detected_category": None,
                "detection_confidence": None,
                "predicted_class": None,
                "classification_status": category_status,
                "model_version": None,
                "timestamp": None,
                "warning_flags": ["missing_ai_vision"],
                "explanation": "AI Vision result is unavailable; manual category verification required.",
            }
        else:
            raw_cat = str(
                vision_result.get("detected_category")
                or vision_result.get("fine_category")
                or vision_result.get("category")
                or ""
            ).strip().lower()
            conf_raw = (
                vision_result.get("detection_confidence")
                if vision_result.get("detection_confidence") is not None
                else vision_result.get("category_confidence")
            )
            vision_confidence = round(float(conf_raw), 4) if conf_raw is not None else None
            v_ver = vision_result.get("model_version") or "unknown"
            model_versions["ai_vision"] = str(v_ver)

            v_flags: List[str] = []
            if raw_cat in ("", "other", "unknown", "no_issue", "no_defect", "unsupported"):
                detected_category = raw_cat or "unknown"
                category_status = "MANUAL_CATEGORY_VERIFICATION_REQUIRED"
                v_flags.append("unsupported_or_uncertain_category")
                risk_flags.append("manual_category_verification_required")
            elif vision_confidence is not None and vision_confidence < self.vision_min_confidence:
                detected_category = raw_cat
                category_status = "MANUAL_CATEGORY_VERIFICATION_REQUIRED"
                v_flags.append("low_vision_confidence")
                risk_flags.append("low_vision_confidence")
                risk_flags.append("manual_category_verification_required")
            elif raw_cat not in SUPPORTED_CIVIC_CATEGORIES:
                detected_category = raw_cat
                category_status = "MANUAL_CATEGORY_VERIFICATION_REQUIRED"
                v_flags.append("unsupported_category")
                risk_flags.append("manual_category_verification_required")
            else:
                detected_category = raw_cat
                category_status = "CONFIRMED"

            if complaint_category and detected_category in SUPPORTED_CIVIC_CATEGORIES:
                comp_norm = str(complaint_category).strip().lower()
                if comp_norm and comp_norm != detected_category and not (
                    comp_norm == "pothole" and detected_category in ("road_damage", "road_crack", "broken_road")
                ):
                    v_flags.append("citizen_ai_category_mismatch")
                    risk_flags.append("category_mismatch")

            explanations.append(
                f"AI Vision detected '{detected_category}'"
                + (f" ({round(vision_confidence * 100)}% confidence)" if vision_confidence is not None else "")
                + ("" if category_status == "CONFIRMED" else " — manual category verification required")
                + "."
            )
            vision_module_out = {
                "source_module": "ai_vision",
                "evaluation_status": "EVALUATED",
                "detected_category": detected_category,
                "detection_confidence": vision_confidence,
                "predicted_class": vision_result.get("predicted_class") or vision_result.get("category") or detected_category,
                "classification_status": category_status,
                "model_version": str(v_ver),
                "timestamp": vision_result.get("prediction_timestamp") or vision_result.get("analyzed_at"),
                "warning_flags": v_flags,
                "explanation": vision_result.get("explanation") or vision_result.get("scene_summary") or explanations[-1],
            }

        # ------------------------------------------------------------------ #
        # 2. Evidence Integrity Module
        # ------------------------------------------------------------------ #
        ev_available = isinstance(evidence_integrity, dict) and (
            evidence_integrity.get("integrity_score") is not None
            or evidence_integrity.get("integrity_classification") is not None
            or evidence_integrity.get("component_statuses") is not None
        )
        ev_score: Optional[float] = None
        ev_status: str = "UNAVAILABLE"
        sha256_mismatch = False
        low_quality = False
        dup_evidence_warning = False
        ev_module_out: Dict[str, Any]

        if not ev_available:
            missing_modules.append("evidence_integrity")
            risk_flags.append("missing_evidence_integrity")
            ev_module_out = {
                "source_module": "evidence_integrity",
                "evaluation_status": "UNAVAILABLE",
                "evidence_integrity_score": None,
                "integrity_classification": "UNAVAILABLE",
                "sha256_integrity_status": "UNAVAILABLE",
                "warning_flags": ["missing_evidence_integrity"],
                "timestamp": None,
                "explanation": "Evidence Integrity report is unavailable; do not assume evidence is verified.",
            }
        else:
            raw_ev_score = evidence_integrity.get("integrity_score")
            ev_score = round(float(raw_ev_score), 2) if raw_ev_score is not None else None
            ev_status = str(evidence_integrity.get("integrity_classification") or "Needs manual verification")
            ev_ver = evidence_integrity.get("engine_version") or "unknown"
            model_versions["evidence_integrity"] = str(ev_ver)

            statuses = evidence_integrity.get("component_statuses") or {}
            ev_flags = [str(f) for f in (evidence_integrity.get("risk_flags") or [])]

            sha256_mismatch = bool(
                evidence_integrity.get("critical_integrity_warning")
                or "critical_sha256_mismatch" in ev_flags
                or (evidence_integrity.get("cryptographic_integrity") or {}).get("integrity_status") == "hash_mismatch_critical"
            )
            if sha256_mismatch:
                risk_flags.append("critical_sha256_mismatch")
                risk_flags.append("CRITICAL_EVIDENCE_INTEGRITY_FAILURE")
                ev_status = "High evidence risk"

            q_info = evidence_integrity.get("quality_assessment") or {}
            low_quality = bool(q_info.get("retake_recommended")) or any(
                w in ev_flags for w in ("severely_blurry", "too_dark", "overexposed", "low_resolution")
            )
            if low_quality:
                risk_flags.append("low_image_quality")

            dup_ev_info = evidence_integrity.get("duplicate_verification") or {}
            dup_evidence_warning = bool(
                dup_ev_info.get("exact_duplicate") or dup_ev_info.get("perceptual_duplicate")
            )
            if dup_evidence_warning:
                risk_flags.append("possible_reused_evidence")

            for fl in ev_flags:
                risk_flags.append(fl)

            explanations.append(
                f"Evidence Integrity: {ev_status}"
                + (f" ({ev_score}/100)" if ev_score is not None else "")
                + (" — CRITICAL SHA-256 mismatch!" if sha256_mismatch else ".")
            )
            ev_module_out = {
                "source_module": "evidence_integrity",
                "evaluation_status": "EVALUATED",
                "evidence_integrity_score": ev_score,
                "integrity_classification": ev_status,
                "metadata_status": statuses.get("metadata_originality", "NOT CHECKED"),
                "gps_status": statuses.get("gps_verification", "NOT CHECKED"),
                "duplicate_evidence_status": statuses.get("duplicate_detection", "NOT CHECKED"),
                "manipulation_status": statuses.get("manipulation_screening", "NOT CHECKED"),
                "quality_status": statuses.get("quality_assessment", "NOT CHECKED"),
                "sha256_integrity_status": statuses.get("cryptographic_integrity", "NOT CHECKED"),
                "critical_integrity_warning": sha256_mismatch,
                "model_version": str(ev_ver),
                "timestamp": evidence_integrity.get("evaluated_at"),
                "warning_flags": sorted(set(ev_flags)),
                "explanation": (
                    "CRITICAL: SHA-256 mismatch detected; file integrity cannot be trusted."
                    if sha256_mismatch
                    else f"Technical evidence consistency classified as '{ev_status}' (not a probability of authenticity)."
                ),
            }

        # ------------------------------------------------------------------ #
        # 3. Duplicate Complaint Detection (Public Impact vs Evidence Reuse)
        # ------------------------------------------------------------------ #
        dup_available = isinstance(duplicate_result, dict) and bool(
            duplicate_result.get("master_complaint_id")
            or duplicate_result.get("duplicate_status")
            or duplicate_result.get("total_report_count") is not None
        )
        duplicate_status = "UNAVAILABLE"
        related_count: Optional[int] = None
        affected_citizens: Optional[int] = None
        master_id: Optional[str] = None
        dup_module_out: Dict[str, Any]

        if not dup_available:
            missing_modules.append("duplicate_detection")
            risk_flags.append("missing_duplicate_detection")
            dup_module_out = {
                "source_module": "duplicate_detection",
                "evaluation_status": "UNAVAILABLE",
                "duplicate_status": "UNAVAILABLE",
                "related_complaint_count": None,
                "affected_citizen_count": None,
                "master_complaint_id": None,
                "warning_flags": ["missing_duplicate_detection"],
                "timestamp": None,
                "explanation": "Duplicate complaint clustering status is unavailable.",
            }
        else:
            master_id = duplicate_result.get("master_complaint_id")
            related_count = int(duplicate_result.get("total_report_count") or duplicate_result.get("related_complaint_count") or 1)
            raw_cit = duplicate_result.get("unique_reporting_citizen_count")
            if raw_cit is None:
                raw_cit = duplicate_result.get("affected_citizen_count")
            affected_citizens = int(raw_cit) if raw_cit is not None else None
            dup_ver = duplicate_result.get("model_version") or "clustering-v1"
            model_versions["duplicate_detection"] = str(dup_ver)

            d_flags: List[str] = []
            raw_dup_st = str(duplicate_result.get("duplicate_status") or "").lower()
            if related_count >= 2 or raw_dup_st in ("confirmed_duplicate", "confirmed_multi_report", "grouped"):
                duplicate_status = "CONFIRMED_MULTI_REPORT"
                d_flags.append("public_impact_multi_report")
                risk_flags.append("multi_report_cluster")
                explanations.append(
                    f"Grouped under {master_id or 'master cluster'} with {related_count} related report(s)"
                    + (f" from {affected_citizens} distinct citizen(s)." if affected_citizens is not None else ".")
                )
            elif raw_dup_st in ("pending_review", "suggested", "possible_duplicate"):
                duplicate_status = "POSSIBLE_DUPLICATE_PENDING_REVIEW"
                d_flags.append("duplicate_review_pending")
            elif dup_evidence_warning:
                duplicate_status = "EVIDENCE_REUSE_WARNING"
                d_flags.append("evidence_reuse_without_confirmed_incident_match")
                explanations.append(
                    "Image resembles a previously submitted photo, but physical incident grouping is not confirmed (evidence-reuse warning)."
                )
            else:
                duplicate_status = "UNIQUE"
                explanations.append("No confirmed duplicate complaint cluster linked.")

            dup_module_out = {
                "source_module": "duplicate_detection",
                "evaluation_status": "EVALUATED",
                "duplicate_status": duplicate_status,
                "master_complaint_id": master_id,
                "related_complaint_count": related_count,
                "affected_citizen_count": affected_citizens,
                "duplicate_confidence": duplicate_result.get("duplicate_confidence"),
                "duplicate_group_status": duplicate_result.get("current_status") or duplicate_result.get("duplicate_group_status"),
                "model_version": str(dup_ver),
                "timestamp": duplicate_result.get("updated_at") or duplicate_result.get("timestamp"),
                "warning_flags": d_flags,
                "explanation": (
                    f"Master {master_id}: {related_count} report(s)"
                    + (f", {affected_citizens} unique citizen(s)." if affected_citizens is not None else ".")
                    if duplicate_status == "CONFIRMED_MULTI_REPORT"
                    else (
                        "Photo similarity detected — review previous submission before merging."
                        if duplicate_status == "EVIDENCE_REUSE_WARNING"
                        else "Standalone unique civic issue."
                    )
                ),
            }

        # ------------------------------------------------------------------ #
        # 4. AI Complaint Priority Scorer (preserved unmodified!)
        # ------------------------------------------------------------------ #
        pr_available = isinstance(priority_result, dict) and (
            priority_result.get("score") is not None or priority_result.get("priority_score") is not None
        )
        priority_score: Optional[float] = None
        priority_level: str = "UNAVAILABLE"
        pr_module_out: Dict[str, Any]

        if not pr_available:
            missing_modules.append("priority_scorer")
            risk_flags.append("missing_priority_score")
            pr_module_out = {
                "source_module": "priority_scorer",
                "evaluation_status": "UNAVAILABLE",
                "priority_score": None,
                "priority_level": "UNAVAILABLE",
                "warning_flags": ["missing_priority_score"],
                "timestamp": None,
                "explanation": "AI Priority Score is unavailable; officer triage required.",
            }
        else:
            raw_ps = priority_result.get("score") if priority_result.get("score") is not None else priority_result.get("priority_score")
            eff_ov = priority_result.get("officer_override") if isinstance(priority_result.get("officer_override"), dict) else {}
            if eff_ov.get("applied") and eff_ov.get("updated_score") is not None:
                priority_score = round(float(eff_ov["updated_score"]), 2)
                priority_level = str(eff_ov.get("updated_level") or priority_result.get("level") or "MEDIUM").upper()
            else:
                priority_score = round(float(raw_ps), 2)
                priority_level = str(priority_result.get("level") or priority_result.get("priority_level") or "MEDIUM").upper()

            p_ver = priority_result.get("algorithm_version") or "unknown"
            model_versions["priority_scorer"] = str(p_ver)
            p_flags: List[str] = []
            if priority_result.get("provisional"):
                p_flags.append("provisional_priority")
                risk_flags.append("provisional_priority")
            if priority_level == "CRITICAL":
                priority_level = "HIGH"

            explanations.append(
                f"AI Priority Scorer rated urgency as {priority_level} ({priority_score}/100)."
            )
            pr_module_out = {
                "source_module": "priority_scorer",
                "evaluation_status": "EVALUATED",
                "priority_score": priority_score,
                "priority_level": priority_level,
                "original_ai_score": round(float(raw_ps), 2),
                "override_applied": bool(eff_ov.get("applied")),
                "severity": (priority_result.get("factors") or {}).get("severity"),
                "location_risk": (priority_result.get("factors") or {}).get("sensitive_facility_exposure"),
                "safety_risk": (priority_result.get("factors") or {}).get("safety_environmental_impact"),
                "model_version": str(p_ver),
                "timestamp": priority_result.get("calculated_at") or priority_result.get("updated_at"),
                "warning_flags": p_flags,
                "explanation": priority_result.get("explanation") or f"{priority_level} priority risk ({priority_score}/100).",
            }

        # ------------------------------------------------------------------ #
        # Final Assessment Status & Deterministic Officer Recommendation
        # ------------------------------------------------------------------ #
        if sha256_mismatch:
            final_status = "CRITICAL_INTEGRITY_ALERT"
            rec_code = "INVESTIGATE_EVIDENCE_INTEGRITY"
            recommendation = "Investigate evidence integrity immediately — SHA-256 hash mismatch detected. Do not close complaint automatically."
        elif missing_modules:
            final_status = "PARTIAL"
            rec_code = "RECOMPUTE_MISSING_MODULES"
            recommendation = (
                f"Partial assessment ({len(missing_modules)} module(s) unavailable: {', '.join(missing_modules)}). "
                "Officer review required; recompute when missing services are available."
            )
        elif category_status == "MANUAL_CATEGORY_VERIFICATION_REQUIRED":
            final_status = "MANUAL_REVIEW_REQUIRED"
            rec_code = "VERIFY_CATEGORY_MANUALLY"
            recommendation = "Verify complaint category manually before dispatching field team (AI Vision confidence is low or unsupported)."
        elif priority_level == "HIGH" and ev_status in ("High evidence risk", "Needs manual verification"):
            final_status = "MANUAL_REVIEW_REQUIRED"
            rec_code = "URGENT_MANUAL_VERIFICATION"
            recommendation = "Urgent manual verification — HIGH priority issue with uncertain or risky evidence. Inspect promptly without reducing urgency."
        elif priority_level == "HIGH" and duplicate_status == "CONFIRMED_MULTI_REPORT":
            final_status = "COMPLETE"
            rec_code = "PRIORITIZE_CONSOLIDATED_INSPECTION"
            recommendation = f"Prioritize inspection of consolidated incident ({related_count} linked reports, HIGH urgency)."
        elif priority_level == "HIGH":
            final_status = "COMPLETE"
            rec_code = "PRIORITIZE_INSPECTION"
            recommendation = "Prioritize field inspection — HIGH urgency with verified/acceptable evidence."
        elif dup_evidence_warning and duplicate_status != "CONFIRMED_MULTI_REPORT":
            final_status = "MANUAL_REVIEW_REQUIRED"
            rec_code = "INSPECT_REUSED_EVIDENCE"
            recommendation = "Inspect previous matching submission — possible reused photograph detected."
        elif low_quality:
            final_status = "MANUAL_REVIEW_REQUIRED"
            rec_code = "REQUEST_ADDITIONAL_EVIDENCE"
            recommendation = "Request additional clearer evidence photo (blur, lighting, or resolution warning)."
        elif duplicate_status == "CONFIRMED_MULTI_REPORT":
            final_status = "COMPLETE"
            rec_code = "REVIEW_CONSOLIDATED_INCIDENT"
            recommendation = f"Review consolidated incident ({related_count} linked reports) and coordinate single field resolution."
        else:
            final_status = "COMPLETE"
            rec_code = "STANDARD_OFFICER_REVIEW"
            recommendation = "Proceed with standard department inspection and SLA tracking."

        return {
            "final_assessment_id": _make_assessment_id(complaint_id, assessment_version, ts_iso),
            "assessment_version": int(assessment_version),
            "complaint_id": complaint_id,
            "detected_category": detected_category,
            "category_status": category_status,
            "vision_confidence": vision_confidence,
            "evidence_integrity_score": ev_score,
            "evidence_integrity_status": ev_status,
            "duplicate_status": duplicate_status,
            "master_complaint_id": master_id,
            "related_complaint_count": related_count,
            "affected_citizen_count": affected_citizens,
            "priority_score": priority_score,
            "priority_level": priority_level,
            "final_assessment_status": final_status,
            "recommendation_code": rec_code,
            "final_recommendation": recommendation,
            "explanation": " ".join(explanations) if explanations else "No module results were available to assess.",
            "risk_flags": sorted(set(risk_flags)),
            "missing_module_results": missing_modules,
            "module_results": {
                "ai_vision": vision_module_out,
                "evidence_integrity": ev_module_out,
                "duplicate_detection": dup_module_out,
                "priority_scorer": pr_module_out,
            },
            "model_versions": model_versions,
            "authority_notice": "Advisory consolidated assessment only; human municipal officer remains authoritative.",
            "generated_at": ts_iso,
        }
