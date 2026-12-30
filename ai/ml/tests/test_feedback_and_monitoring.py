"""Unit tests for feedback privacy filtering, holdout isolation, and monitoring aggregation."""

import sys
from datetime import datetime, timezone
from pathlib import Path

ML_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ML_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.data.export_feedback import filter_and_dedupe_feedback  # noqa: E402
from ml.monitor_report import compute_monitoring_metrics, render_markdown_report  # noqa: E402


def test_feedback_export_filters_unconsented_and_holdout_leakage():
    docs = [
        # Unreviewed draft policy v1.0 must be skipped by default approved list
        {
            "evidence_public_key": "public/draft.jpg",
            "corrected_category": "pothole",
            "is_correct": True,
            "privacy_policy_version": "1.0",
            "updated_at": datetime(2026, 12, 1, tzinfo=timezone.utc),
        },
        # Missing public key
        {
            "evidence_public_key": None,
            "corrected_category": "garbage",
            "is_correct": False,
            "privacy_policy_version": "1.1",
            "updated_at": datetime(2026, 12, 1, tzinfo=timezone.utc),
        },
        # Holdout SHA match -> blocked
        {
            "evidence_public_key": "public/holdout_sha.jpg",
            "corrected_category": "pothole",
            "is_correct": True,
            "privacy_policy_version": "1.1",
            "sha256": "deadbeefholdout",
            "updated_at": datetime(2026, 12, 2, tzinfo=timezone.utc),
        },
        # Holdout pHash within Hamming <= 6 -> blocked
        {
            "evidence_public_key": "public/holdout_phash.jpg",
            "corrected_category": "other",
            "is_correct": False,
            "privacy_policy_version": "1.1",
            "phash": "0000000000000003",
            "updated_at": datetime(2026, 12, 2, tzinfo=timezone.utc),
        },
        # Valid consented feedback (earlier + newer for same key -> keeps latest)
        {
            "evidence_public_key": "public/valid1.jpg",
            "corrected_category": "garbage",
            "predicted_category": "pothole",
            "predicted_confidence": 0.88,
            "is_correct": False,
            "privacy_policy_version": "1.1",
            "sha256": "aaa111",
            "phash": "ffffffffffffffff",
            "citizen_id": "must_be_stripped",
            "updated_at": datetime(2026, 12, 1, tzinfo=timezone.utc),
        },
        {
            "evidence_public_key": "public/valid1.jpg",
            "corrected_category": "pothole",
            "predicted_category": "pothole",
            "predicted_confidence": 0.92,
            "is_correct": True,
            "privacy_policy_version": "1.1",
            "sha256": "aaa111",
            "phash": "ffffffffffffffff",
            "updated_at": datetime(2026, 12, 3, tzinfo=timezone.utc),
        },
    ]

    exported, stats = filter_and_dedupe_feedback(
        docs,
        allowed_policy_versions={"1.1"},
        holdout_shas={"deadbeefholdout"},
        holdout_phashes=["0000000000000000"],
    )
    assert stats["total_scanned"] == 6
    assert stats["skipped_unconsented_policy"] == 1
    assert stats["skipped_missing_public_key"] == 1
    assert stats["skipped_holdout_leakage"] == 2
    assert stats["deduped_replaced"] == 1
    assert stats["exported_count"] == 1
    assert len(exported) == 1
    row = exported[0]
    assert row["evidence_public_key"] == "public/valid1.jpg"
    assert row["label"] == "pothole"
    assert row["is_correct"] is True
    assert "citizen_id" not in row


def test_monitoring_report_aggregates_counts_histograms_and_agreement():
    complaints = [
        {
            "category": "pothole",
            "category_mismatch": False,
            "evidence": [{"ai": {"status": "completed", "category": "pothole", "category_confidence": 0.93}}],
        },
        {
            "category": "pothole",
            "category_mismatch": True,
            "evidence": [{"ai": {"status": "completed", "category": "garbage", "category_confidence": 0.85}}],
        },
        {
            "category": "garbage",
            "category_mismatch": False,
            "evidence": [{"ai": {"status": "skipped", "error": "local_model_missing"}}],
        },
        {
            "category": "pothole",
            "category_mismatch": False,
            "evidence": [{"ai": {"status": "failed", "error": "decode error"}}],
        },
    ]
    feedback = [
        {"predicted_category": "pothole", "corrected_category": "pothole", "is_correct": True},
        {"predicted_category": "garbage", "corrected_category": "pothole", "is_correct": False},
    ]

    m = compute_monitoring_metrics(complaints, feedback)
    assert m["total_complaints"] == 4
    assert m["completed_count"] == 2
    assert m["mismatch_flagged_count"] == 1
    assert m["mismatch_flag_rate"] == 0.5
    assert m["confidence_histogram"]["0.8-0.9"] == 1
    assert m["confidence_histogram"]["0.9-1.0"] == 1
    assert m["skip_reasons"]["local_model_missing"] == 1
    assert m["fail_reasons"]["decode error"] == 1
    assert m["feedback_summary"]["agreement_rate"] == 0.5
    assert m["feedback_summary"]["top_corrections"]["garbage -> pothole"] == 1

    md = render_markdown_report(m, days=30)
    assert "Go-24 AI Vision Monitoring Report" in md
    assert "garbage -> pothole" in md
