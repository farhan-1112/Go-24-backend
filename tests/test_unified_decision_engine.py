"""Comprehensive tests for Go-24 Unified AI Complaint Decision Engine (v1.0.0)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from httpx import AsyncClient

from app.services.unified_decision_engine import (
    UNIFIED_ENGINE_VERSION,
    UnifiedComplaintDecisionEngine,
)

FIXED_TS = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)


def _vision(category="pothole", conf=0.88, model="v0.6.0-go24-road-defect-suite"):
    return {
        "category": category,
        "category_confidence": conf,
        "model_version": model,
        "analyzed_at": FIXED_TS.isoformat(),
    }


def _evidence(score=92.0, cls="Strong evidence", flags=None, sha_mismatch=False, quality_retake=False, dup_ev=False):
    return {
        "engine_version": "2.0.0",
        "integrity_score": score,
        "integrity_classification": cls,
        "risk_flags": flags or ([] if not sha_mismatch else ["critical_sha256_mismatch"]),
        "critical_integrity_warning": sha_mismatch,
        "component_statuses": {
            "metadata_originality": "PASS",
            "gps_verification": "VERIFIED",
            "duplicate_detection": "SUSPICIOUS" if dup_ev else "PASS",
            "manipulation_screening": "PASS",
            "quality_assessment": "WARNING" if quality_retake else "PASS",
            "cryptographic_integrity": "FAILED" if sha_mismatch else "VERIFIED",
        },
        "quality_assessment": {"retake_recommended": quality_retake},
        "duplicate_verification": {"exact_duplicate": dup_ev, "perceptual_duplicate": dup_ev},
        "cryptographic_integrity": {
            "integrity_status": "hash_mismatch_critical" if sha_mismatch else "verified_unchanged"
        },
        "evaluated_at": FIXED_TS.isoformat(),
    }


def _duplicate(master_id="GO24-MASTER-0001", count=1, citizens=1, status="unique"):
    return {
        "master_complaint_id": master_id,
        "total_report_count": count,
        "unique_reporting_citizen_count": citizens,
        "duplicate_status": status,
        "model_version": "clustering-v1",
        "updated_at": FIXED_TS.isoformat(),
    }


def _priority(score=78.0, level="HIGH"):
    return {
        "score": score,
        "level": level,
        "algorithm_version": "2.0.0",
        "factors": {"severity": 85, "sensitive_facility_exposure": 80, "safety_environmental_impact": 75},
        "calculated_at": FIXED_TS.isoformat(),
    }


def test_scenario_1_high_vision_strong_evidence_unique_high_priority():
    eng = UnifiedComplaintDecisionEngine()
    res = eng.evaluate(
        complaint_id="GO24-MYS-001",
        complaint_category="pothole",
        vision_result=_vision("pothole", 0.91),
        evidence_integrity=_evidence(94.0, "Strong evidence"),
        duplicate_result=_duplicate(count=1, citizens=1, status="unique"),
        priority_result=_priority(82.0, "HIGH"),
        generated_at=FIXED_TS,
    )
    assert res["final_assessment_status"] == "COMPLETE"
    assert res["recommendation_code"] == "PRIORITIZE_INSPECTION"
    assert res["detected_category"] == "pothole"
    assert res["priority_level"] == "HIGH"
    assert res["priority_score"] == 82.0
    assert res["evidence_integrity_score"] == 94.0
    assert res["model_versions"]["unified_decision_engine"] == UNIFIED_ENGINE_VERSION


def test_scenario_2_high_priority_with_poor_evidence_keeps_high_priority():
    eng = UnifiedComplaintDecisionEngine()
    res = eng.evaluate(
        complaint_id="GO24-MYS-002",
        complaint_category="pothole",
        vision_result=_vision("pothole", 0.89),
        evidence_integrity=_evidence(38.0, "High evidence risk", flags=["ela_compression_inconsistency"]),
        duplicate_result=_duplicate(count=1, citizens=1, status="unique"),
        priority_result=_priority(80.0, "HIGH"),
        generated_at=FIXED_TS,
    )
    # Priority MUST NOT be lowered because evidence score is low!
    assert res["priority_level"] == "HIGH"
    assert res["priority_score"] == 80.0
    assert res["final_assessment_status"] == "MANUAL_REVIEW_REQUIRED"
    assert res["recommendation_code"] == "URGENT_MANUAL_VERIFICATION"


def test_scenario_3_low_vision_confidence_requires_manual_category():
    eng = UnifiedComplaintDecisionEngine()
    res = eng.evaluate(
        complaint_id="GO24-MYS-003",
        complaint_category="pothole",
        vision_result=_vision("pothole", 0.41),
        evidence_integrity=_evidence(90.0, "Strong evidence"),
        duplicate_result=_duplicate(),
        priority_result=_priority(74.0, "HIGH"),
        generated_at=FIXED_TS,
    )
    assert res["category_status"] == "MANUAL_CATEGORY_VERIFICATION_REQUIRED"
    assert res["final_assessment_status"] == "MANUAL_REVIEW_REQUIRED"
    assert res["recommendation_code"] == "VERIFY_CATEGORY_MANUALLY"
    assert "low_vision_confidence" in res["risk_flags"]


def test_scenario_4_reused_photo_distinguished_from_duplicate_cluster():
    eng = UnifiedComplaintDecisionEngine()
    res = eng.evaluate(
        complaint_id="GO24-MYS-004",
        complaint_category="garbage",
        vision_result=_vision("garbage", 0.84),
        evidence_integrity=_evidence(58.0, "Needs manual verification", flags=["perceptual_duplicate_phash"], dup_ev=True),
        duplicate_result=_duplicate(count=1, citizens=1, status="unique"),
        priority_result=_priority(55.0, "MEDIUM"),
        generated_at=FIXED_TS,
    )
    assert res["duplicate_status"] == "EVIDENCE_REUSE_WARNING"
    assert res["recommendation_code"] == "INSPECT_REUSED_EVIDENCE"
    assert "possible_reused_evidence" in res["risk_flags"]


def test_scenario_5_multi_report_dangerous_pothole_prioritizes_consolidated():
    eng = UnifiedComplaintDecisionEngine()
    res = eng.evaluate(
        complaint_id="GO24-MYS-005",
        complaint_category="pothole",
        vision_result=_vision("pothole", 0.92),
        evidence_integrity=_evidence(88.0, "Strong evidence"),
        duplicate_result=_duplicate(master_id="GO24-MASTER-99", count=7, citizens=6, status="confirmed_multi_report"),
        priority_result=_priority(86.0, "HIGH"),
        generated_at=FIXED_TS,
    )
    assert res["duplicate_status"] == "CONFIRMED_MULTI_REPORT"
    assert res["related_complaint_count"] == 7
    assert res["affected_citizen_count"] == 6
    assert res["recommendation_code"] == "PRIORITIZE_CONSOLIDATED_INSPECTION"
    assert res["priority_score"] == 86.0


def test_scenario_6_sha256_mismatch_triggers_critical_alert():
    eng = UnifiedComplaintDecisionEngine()
    res = eng.evaluate(
        complaint_id="GO24-MYS-006",
        complaint_category="garbage",
        vision_result=_vision("garbage", 0.90),
        evidence_integrity=_evidence(20.0, "High evidence risk", sha_mismatch=True),
        duplicate_result=_duplicate(),
        priority_result=_priority(72.0, "HIGH"),
        generated_at=FIXED_TS,
    )
    assert res["final_assessment_status"] == "CRITICAL_INTEGRITY_ALERT"
    assert res["recommendation_code"] == "INVESTIGATE_EVIDENCE_INTEGRITY"
    assert "CRITICAL_EVIDENCE_INTEGRITY_FAILURE" in res["risk_flags"]
    assert res["priority_level"] == "HIGH"


def test_scenario_7_low_quality_requests_additional_evidence():
    eng = UnifiedComplaintDecisionEngine()
    res = eng.evaluate(
        complaint_id="GO24-MYS-007",
        complaint_category="pothole",
        vision_result=_vision("pothole", 0.78),
        evidence_integrity=_evidence(66.0, "Acceptable evidence", flags=["severely_blurry"], quality_retake=True),
        duplicate_result=_duplicate(),
        priority_result=_priority(48.0, "MEDIUM"),
        generated_at=FIXED_TS,
    )
    assert res["recommendation_code"] == "REQUEST_ADDITIONAL_EVIDENCE"
    assert "low_image_quality" in res["risk_flags"]


def test_scenario_8_missing_modules_return_partial_without_fabrication():
    eng = UnifiedComplaintDecisionEngine()
    res = eng.evaluate(
        complaint_id="GO24-MYS-008",
        complaint_category="pothole",
        vision_result=None,
        evidence_integrity=None,
        duplicate_result=None,
        priority_result=_priority(62.0, "MEDIUM"),
        generated_at=FIXED_TS,
    )
    assert res["final_assessment_status"] == "PARTIAL"
    assert set(res["missing_module_results"]) == {"ai_vision", "evidence_integrity", "duplicate_detection"}
    assert res["detected_category"] is None
    assert res["vision_confidence"] is None
    assert res["evidence_integrity_score"] is None
    assert res["priority_score"] == 62.0


def test_determinism_identical_inputs_produce_identical_assessment():
    eng = UnifiedComplaintDecisionEngine()
    kwargs = dict(
        complaint_id="GO24-MYS-DET",
        complaint_category="garbage",
        vision_result=_vision("garbage", 0.85),
        evidence_integrity=_evidence(87.5, "Strong evidence"),
        duplicate_result=_duplicate(count=3, citizens=3, status="confirmed_multi_report"),
        priority_result=_priority(64.0, "MEDIUM"),
        assessment_version=2,
        generated_at=FIXED_TS,
    )
    assert eng.evaluate(**kwargs) == eng.evaluate(**kwargs)


@pytest.mark.asyncio
async def test_unified_assessment_endpoints_require_auth(client: AsyncClient):
    r_get = await client.get("/api/v1/officer/complaints/GO24-MYS-TEST01/unified-assessment")
    assert r_get.status_code in (401, 403)

    r_post = await client.post("/api/v1/officer/complaints/GO24-MYS-TEST01/unified-assessment/recompute")
    assert r_post.status_code in (401, 403)
