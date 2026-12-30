"""Unit tests for severity rubric, annotation workflow & heuristic safety properties."""

import cv2
import numpy as np
import pytest

from ai.ml.severity_annotation_tool import (
    RUBRIC_VERSION,
    build_review_record,
    summarize_annotations,
    validate_record,
)
from app.services.ai.go24_v06_provider import estimate_relative_damage_severity


def _make_road_bgr(defect_radius: int = 0, bright_mark: bool = False) -> np.ndarray:
    rng = np.random.default_rng(42)
    base = np.full((360, 480, 3), 145, dtype=np.uint8)
    noise = rng.integers(-6, 7, size=base.shape, dtype=np.int16)
    img = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if defect_radius > 0:
        cv2.circle(img, (240, 230), defect_radius, (35, 35, 35), -1)
    if bright_mark:
        cv2.rectangle(img, (160, 180), (320, 290), (240, 240, 240), -1)
    return img


def test_small_pothole_gets_low_and_large_pothole_gets_high_heuristic():
    small_img = _make_road_bgr(defect_radius=20)
    sev_s, src_s, ev_s = estimate_relative_damage_severity(small_img, "pothole", {"is_blurry": False, "is_underexposed": False})
    assert sev_s == "low"
    assert "heuristic" in src_s
    assert ev_s["label"] == "LOW"

    large_img = _make_road_bgr(defect_radius=95)
    sev_l, src_l, ev_l = estimate_relative_damage_severity(large_img, "pothole", {"is_blurry": False, "is_underexposed": False})
    assert sev_l == "high"
    assert "heuristic" in src_l
    assert ev_l["label"] == "HIGH"


def test_bright_road_marking_does_not_trigger_high_pothole_severity():
    mark_img = _make_road_bgr(bright_mark=True)
    sev, _, ev = estimate_relative_damage_severity(mark_img, "pothole", {"is_blurry": False, "is_underexposed": False})
    assert sev == "low"
    assert ev["relative_defect_area_pct"] < 3.80


def test_garbage_and_no_defect_do_not_fabricate_severity():
    road = _make_road_bgr()
    sev_g, _, ev_g = estimate_relative_damage_severity(road, "garbage", {})
    assert sev_g == "pending"
    assert ev_g["label"] == "UNCERTAIN"

    sev_n, _, ev_n = estimate_relative_damage_severity(road, "no_road_defect", {})
    assert sev_n == "pending"
    assert ev_n["label"] == "NOT_APPLICABLE"


def test_annotation_workflow_rejects_auto_labels_and_requires_metadata():
    rec = build_review_record(
        evidence_ref="GO24-TEST-001",
        issue_category="pothole",
        severity_label="LOW",
        reviewer_id="off-1",
        reviewer_role="municipal_officer",
        notes="Small edge pothole",
        visual_heuristic_at_review="LOW",
    )
    assert rec["label_source"] == "HUMAN_VERIFIED"
    assert rec["rubric_version"] == RUBRIC_VERSION
    assert validate_record(rec) == []

    auto_rec = dict(rec, label_source="AI_HEURISTIC")
    assert validate_record(auto_rec)

    with pytest.raises(ValueError):
        build_review_record(
            evidence_ref="GO24-TEST-002",
            issue_category="no_road_defect",
            severity_label="HIGH",
            reviewer_id="off-1",
        )

    summary = summarize_annotations([rec])
    assert summary["total_human_verified"] == 1
    assert summary["ready_for_supervised_training"] is False
