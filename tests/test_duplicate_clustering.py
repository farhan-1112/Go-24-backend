"""Comprehensive tests for Go-24 Intelligent Duplicate Complaint Detection & Clustering."""

from __future__ import annotations

import copy
import io
from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw

from app.services.clustering.dbscan_cluster import cluster_complaints_anti_chaining
from app.services.clustering.embeddings import (
    CivicTextSimilarityEngine,
    MobileNetV2ImageEmbedder,
)
from app.services.clustering.master_complaint_service import MasterComplaintService
from app.services.clustering.similarity import DuplicateScoringConfig, compute_pair_similarity


class _FakeCursor:
    def __init__(self, docs: List[Dict[str, Any]]):
        self._docs = docs

    def sort(self, key: str, direction: int):
        self._docs = sorted(self._docs, key=lambda d: d.get(key) or 0, reverse=(direction < 0))
        return self

    def limit(self, n: int):
        self._docs = self._docs[:n]
        return self

    async def to_list(self, length: int = 100):
        return [copy.deepcopy(d) for d in self._docs[:length]]


def _match(doc: Dict[str, Any], query: Dict[str, Any]) -> bool:
    for k, v in query.items():
        cur = doc.get(k)
        if isinstance(v, dict):
            if "$ne" in v and cur == v["$ne"]:
                return False
            if "$in" in v and cur not in v["$in"]:
                return False
            if "$gte" in v and (cur is None or cur < v["$gte"]):
                return False
        elif cur != v:
            return False
    return True


class _FakeCollection:
    def __init__(self):
        self.docs: List[Dict[str, Any]] = []

    async def insert_one(self, doc: Dict[str, Any]):
        self.docs.append(copy.deepcopy(doc))

    async def find_one(self, query: Dict[str, Any]):
        for d in self.docs:
            if _match(d, query):
                return copy.deepcopy(d)
        return None

    async def find_one_and_update(self, query: Dict[str, Any], update: Dict[str, Any], upsert: bool = False, return_document: bool = True):
        for d in self.docs:
            if _match(d, query):
                for k, v in update.get("$inc", {}).items():
                    d[k] = int(d.get(k, 0)) + int(v)
                return copy.deepcopy(d)
        if upsert:
            new_doc = dict(query)
            for k, v in update.get("$inc", {}).items():
                new_doc[k] = int(v)
            self.docs.append(new_doc)
            return copy.deepcopy(new_doc)
        return None

    def find(self, query: Dict[str, Any]):
        return _FakeCursor([d for d in self.docs if _match(d, query)])

    async def update_one(self, query: Dict[str, Any], update: Dict[str, Any], upsert: bool = False):
        for d in self.docs:
            if _match(d, query):
                d.update(copy.deepcopy(update.get("$set", {})))
                return
        if upsert:
            new_doc = dict(update.get("$setOnInsert", {}))
            new_doc.update(copy.deepcopy(update.get("$set", {})))
            self.docs.append(new_doc)

    async def update_many(self, query: Dict[str, Any], update: Dict[str, Any]):
        for d in self.docs:
            if _match(d, query):
                d.update(copy.deepcopy(update.get("$set", {})))


class _FakeDB:
    def __init__(self):
        self._cols: Dict[str, _FakeCollection] = {}

    def __getitem__(self, name: str) -> _FakeCollection:
        return self._cols.setdefault(name, _FakeCollection())


class _FakeStorage:
    def __init__(self, files: Dict[str, bytes]):
        self.files = files

    async def get_file(self, key: str) -> bytes:
        return self.files[key]


def _make_jpeg(color=(80, 80, 80), hole=True) -> bytes:
    im = Image.new("RGB", (320, 320), color)
    draw = ImageDraw.Draw(im)
    if hole:
        draw.ellipse([90, 120, 230, 240], fill=(25, 25, 25), outline=(140, 140, 140), width=4)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def test_real_mobilenetv2_embedding_normalized():
    embedder = MobileNetV2ImageEmbedder()
    vec = embedder.embed_bytes(_make_jpeg())
    assert vec is not None
    assert len(vec) == 1280
    norm = float(np.linalg.norm(np.asarray(vec, dtype=np.float32)))
    assert abs(norm - 1.0) < 1e-3


def test_text_similarity_synonyms_and_generic_suppression():
    eng = CivicTextSimilarityEngine()
    sim_same = eng.similarity(
        "Large pothole near the main bus stop.",
        "Deep road hole beside the bus stand.",
    )
    sim_generic = eng.similarity("road problem", "please fix road issue")
    assert sim_same >= 0.50, f"Expected synonym match >= 0.50, got {sim_same}"
    assert sim_generic == 0.0, f"Expected generic descriptions suppressed to 0.0, got {sim_generic}"


def test_safety_guards_incompatible_and_gps_only():
    eng = CivicTextSimilarityEngine()
    base = {
        "category": "pothole",
        "description": "Large pothole near bus stop",
        "location": {"lat": 12.2958, "lng": 76.6394},
        "image_embeddings": [[1.0, 0.0, 0.0]],
    }
    # 1. Incompatible category within 1 meter -> NEVER merged!
    garbage_near = {
        "category": "garbage",
        "description": "Garbage dump near bus stop",
        "location": {"lat": 12.2958, "lng": 76.6394},
        "image_embeddings": [[1.0, 0.0, 0.0]],
    }
    r1 = compute_pair_similarity(complaint_a=base, complaint_b=garbage_near, text_engine=eng)
    assert r1["decision"] == "different_issue"
    assert r1["reason"] == "incompatible_categories"

    # 2. Same GPS (0m) + same category, completely different image -> NEVER auto-merged!
    diff_img = {
        "category": "pothole",
        "description": "Large pothole near bus stop",
        "location": {"lat": 12.2958, "lng": 76.6394},
        "image_embeddings": [[0.0, 1.0, 0.0]],
    }
    r2 = compute_pair_similarity(complaint_a=base, complaint_b=diff_img, text_engine=eng)
    assert r2["decision"] != "high_confidence_match"
    assert r2["reason"] == "gps_alone_insufficient_weak_image_match"

    # 3. Same GPS (0m) + similar landmark text, moderate generic-texture image sim (0.62) -> NEVER auto-merged!
    mod_img = {
        "category": "pothole",
        "description": "Separate pothole near bus stop",
        "location": {"lat": 12.2958, "lng": 76.6394},
        "image_embeddings": [[0.62, float(np.sqrt(1.0 - 0.62**2)), 0.0]],
    }
    r3 = compute_pair_similarity(complaint_a=base, complaint_b=mod_img, text_engine=eng)
    assert r3["decision"] == "possible_match", f"Expected possible_match for officer review, got {r3}"
    assert r3["reason"] == "gps_alone_insufficient_weak_image_match"


def test_dbscan_anti_chaining():
    eng = CivicTextSimilarityEngine()
    # A matches B, B matches C, but A does NOT match C (orthogonal image embeddings & different text)
    cfg = DuplicateScoringConfig(high_confidence_threshold=0.70, min_image_for_auto_merge=0.50, min_text_or_strong_image=0.0)
    a = {"tracking_id": "A", "category": "pothole", "description": "pothole east gate", "location": {"lat": 12.29580, "lng": 76.63940}, "image_embeddings": [[1.0, 0.0]]}
    b = {"tracking_id": "B", "category": "pothole", "description": "pothole east gate west gate", "location": {"lat": 12.29581, "lng": 76.63940}, "image_embeddings": [[0.707, 0.707]]}
    c = {"tracking_id": "C", "category": "pothole", "description": "pothole west gate", "location": {"lat": 12.29582, "lng": 76.63940}, "image_embeddings": [[0.0, 1.0]]}
    clusters = cluster_complaints_anti_chaining([a, b, c], eng, cfg)
    # Must NOT collapse all 3 into one cluster!
    assert all(len(cl) < 3 for cl in clusters), f"DBSCAN chaining occurred: {clusters}"


async def test_master_complaint_unique_citizens_idempotency_merge_separate():
    db = _FakeDB()
    img_bytes = _make_jpeg()
    storage = _FakeStorage({"p1.jpg": img_bytes, "p2.jpg": img_bytes, "p3.jpg": img_bytes})
    svc = MasterComplaintService(db=db, storage=storage)

    now = datetime.now(timezone.utc)
    db["complaints"].docs = [
        {"tracking_id": "GO24-1001", "citizen_id": "CIT-1", "category": "pothole", "department_code": "ROADS", "description": "Large pothole near Kuvempunagar bus stop", "status": "submitted", "location": {"type": "Point", "coordinates": [76.63940, 12.29580], "locality": "Kuvempunagar"}, "evidence": [{"key_public": "p1.jpg"}], "created_at": now},
        {"tracking_id": "GO24-1002", "citizen_id": "CIT-1", "category": "pothole", "department_code": "ROADS", "description": "Deep road hole near Kuvempunagar bus stand", "status": "submitted", "location": {"type": "Point", "coordinates": [76.63941, 12.29581], "locality": "Kuvempunagar"}, "evidence": [{"key_public": "p2.jpg"}], "created_at": now},
        {"tracking_id": "GO24-1003", "citizen_id": "CIT-2", "category": "pothole", "department_code": "ROADS", "description": "Big pothole at Kuvempunagar bus stop", "status": "submitted", "location": {"type": "Point", "coordinates": [76.63942, 12.29581], "locality": "Kuvempunagar"}, "evidence": [{"key_public": "p3.jpg"}], "created_at": now},
    ]

    r1 = await svc.process_complaint("GO24-1001")
    assert r1["outcome"] == "new_issue"
    # Idempotent retry must NOT create a second master!
    r1_retry = await svc.process_complaint("GO24-1001")
    assert r1_retry["master_complaint_id"] == r1["master_complaint_id"]

    r2 = await svc.process_complaint("GO24-1002")
    assert r2["outcome"] == "high_confidence_match"
    assert r2["master_complaint_id"] == r1["master_complaint_id"]

    r3 = await svc.process_complaint("GO24-1003")
    assert r3["outcome"] == "high_confidence_match"

    # 3 reports from ONLY 2 unique citizens (CIT-1 submitted twice!)
    analytics = await svc.get_analytics()
    assert analytics["total_complaint_reports"] == 3
    assert analytics["unique_physical_civic_problems"] == 1
    assert analytics["duplicate_reports_grouped"] == 2
    assert analytics["unique_reporting_citizens"] == 2

    # Separate GO24-1003 into its own master, then merge back -> audit trail recorded!
    sep = await svc.separate_complaint(r1["master_complaint_id"], "GO24-1003", "officer-1", "Different side of junction")
    assert sep["new_master_id"] != r1["master_complaint_id"]
    m_after_sep = await svc.get_analytics()
    assert m_after_sep["unique_physical_civic_problems"] == 2

    merged = await svc.merge_masters(r1["master_complaint_id"], sep["new_master_id"], "officer-1", "Confirmed same hole")
    assert merged["total_report_count"] == 3
    assert merged["unique_reporting_citizen_count"] == 2
    assert len(db["duplicate_review_history"].docs) >= 4


async def test_merge_masters_tz_safety_already_merged_and_alert():
    import pytest

    from app.core.errors import AppException

    db = _FakeDB()
    svc = MasterComplaintService(db=db)
    naive_dt = datetime(2026, 12, 20, 10, 0, 0)  # intentionally naive
    aware_dt = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)

    db["master_complaints"].docs = [
        {
            "master_complaint_id": "GO24-MASTER-A",
            "primary_category": "pothole",
            "locality": "Mysuru",
            "responsible_department": "ROADS",
            "associated_complaint_ids": ["T1", "T2"],
            "unique_citizen_ids": ["C1", ""],
            "total_report_count": 2,
            "unique_reporting_citizen_count": 1,
            "representative_image_references": ["a.jpg"],
            "current_status": "submitted",
            "last_reported_at": naive_dt,
        },
        {
            "master_complaint_id": "GO24-MASTER-B",
            "primary_category": "pothole",
            "locality": "Mysuru",
            "responsible_department": "ROADS",
            "associated_complaint_ids": ["T3"],
            "unique_citizen_ids": ["C2"],
            "total_report_count": 1,
            "unique_reporting_citizen_count": 1,
            "representative_image_references": ["b.jpg"],
            "current_status": "submitted",
            "last_reported_at": aware_dt,
        },
    ]
    db["complaints"].docs = [
        {"tracking_id": "T1", "master_complaint_id": "GO24-MASTER-A"},
        {"tracking_id": "T2", "master_complaint_id": "GO24-MASTER-A"},
        {"tracking_id": "T3", "master_complaint_id": "GO24-MASTER-B"},
    ]
    db["duplicate_detection_results"].docs = [
        {"tracking_id": "T9", "suggested_master_id": "GO24-MASTER-B", "master_complaint_id": "GO24-MASTER-Z"},
    ]

    res = await svc.merge_masters("GO24-MASTER-A", "GO24-MASTER-B", "officer-1", "Same pothole")
    assert res["total_report_count"] == 3
    assert res["unique_reporting_citizen_count"] == 2  # empty string excluded
    assert res["high_attention_alert"] is True
    assert db["duplicate_detection_results"].docs[0]["suggested_master_id"] == "GO24-MASTER-A"
    assert len(db["officer_notifications"].docs) == 1

    # Re-merging an already merged source must raise 422
    with pytest.raises(AppException) as exc_info:
        await svc.merge_masters("GO24-MASTER-A", "GO24-MASTER-B", "officer-1")
    assert exc_info.value.code == "SOURCE_ALREADY_MERGED"
