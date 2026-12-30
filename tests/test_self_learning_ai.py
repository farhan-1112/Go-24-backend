"""End-to-end automated tests for Go-24 Self-Learning Officer AI Vision Triage."""

from __future__ import annotations

import asyncio
import copy
from datetime import datetime, timezone
from typing import Any, Dict, List

import pytest

from app.core.errors import AppException
from app.services.ai.self_learning_service import SelfLearningService


class _FakeCursor:
    def __init__(self, docs: List[Dict[str, Any]]):
        self._docs = docs

    def sort(self, key: str, direction: int):
        self._docs = sorted(
            self._docs,
            key=lambda d: d.get(key) or datetime.min.replace(tzinfo=timezone.utc),
            reverse=(direction < 0),
        )
        return self

    def limit(self, n: int):
        self._docs = self._docs[:n]
        return self

    async def to_list(self, length: int = 100):
        return [copy.deepcopy(d) for d in self._docs[:length]]

    def __aiter__(self):
        self._iter = iter([copy.deepcopy(d) for d in self._docs])
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration


def _match(doc: Dict[str, Any], query: Dict[str, Any]) -> bool:
    for k, v in query.items():
        # Support dotted key e.g. evidence.0.ai.status
        cur: Any = doc
        for part in k.split("."):
            if isinstance(cur, list) and part.isdigit():
                idx = int(part)
                cur = cur[idx] if idx < len(cur) else None
            elif isinstance(cur, dict):
                cur = cur.get(part)
            else:
                cur = None
                break
        if isinstance(v, dict):
            if "$ne" in v and cur == v["$ne"]:
                return False
            if "$in" in v and cur not in v["$in"]:
                return False
        elif cur != v:
            return False
    return True


class _FakeCollection:
    def __init__(self):
        self.docs: List[Dict[str, Any]] = []

    async def insert_one(self, doc: Dict[str, Any]):
        self.docs.append(copy.deepcopy(doc))

    async def find_one(self, query: Dict[str, Any], sort=None):
        matches = [d for d in self.docs if _match(d, query)]
        if not matches:
            return None
        if sort:
            k, direction = sort[0]
            matches.sort(
                key=lambda d: d.get(k) or datetime.min.replace(tzinfo=timezone.utc),
                reverse=(direction < 0),
            )
        return copy.deepcopy(matches[0])

    def find(self, query: Dict[str, Any], projection=None):
        return _FakeCursor([d for d in self.docs if _match(d, query)])

    async def count_documents(self, query: Dict[str, Any]) -> int:
        return sum(1 for d in self.docs if _match(d, query))

    async def update_one(self, query: Dict[str, Any], update: Dict[str, Any], upsert: bool = False):
        for d in self.docs:
            if _match(d, query):
                for k, val in update.get("$set", {}).items():
                    d[k] = val
                return
        if upsert:
            new_doc = dict(query)
            new_doc.update(update.get("$setOnInsert", {}))
            new_doc.update(update.get("$set", {}))
            self.docs.append(new_doc)

    async def update_many(self, query: Dict[str, Any], update: Dict[str, Any]):
        for d in self.docs:
            if _match(d, query):
                for k, val in update.get("$set", {}).items():
                    d[k] = val
                for k, val in update.get("$addToSet", {}).items():
                    arr = d.setdefault(k, [])
                    if val not in arr:
                        arr.append(val)


class _FakeDB:
    def __init__(self):
        self._cols: Dict[str, _FakeCollection] = {}

    def __getitem__(self, name: str) -> _FakeCollection:
        return self._cols.setdefault(name, _FakeCollection())


def _run(coro):
    return asyncio.run(coro)


def test_feedback_correction_duplicate_and_conflict_lifecycle():
    db = _FakeDB()
    svc = SelfLearningService(db=db, min_approved_for_retrain=1)

    # 1. Officer 1 corrects garbage-on-road predicted as pothole, sets independent severity='small'
    fb1 = _run(svc.record_officer_feedback(
        tracking_id="GO24-001",
        complaint_id="cid-1",
        officer_id="off-1",
        original_image_reference="public/img1.jpg",
        original_ai_category="pothole",
        original_ai_severity="pending",
        original_confidence=0.62,
        model_version="v0.4.0-civic_ensemble",
        dataset_hash=None,
        is_correct=False,
        feedback_type="incorrect",
        corrected_category="garbage",
        corrected_severity="small",
        officer_notes="Garbage accumulated on asphalt road, small pile",
    ))
    assert fb1["verification_status"] == "pending"
    assert fb1["training_status"] == "awaiting_approval"
    assert fb1["original_ai_category"] == "pothole"
    assert fb1["corrected_category"] == "garbage"
    assert fb1["corrected_severity"] == "small"

    # 2. Duplicate feedback by same officer -> rejected
    dup = _run(svc.record_officer_feedback(
        tracking_id="GO24-001",
        complaint_id="cid-1",
        officer_id="off-1",
        original_image_reference="public/img1.jpg",
        original_ai_category="pothole",
        original_ai_severity="pending",
        original_confidence=0.62,
        model_version="v0.4.0-civic_ensemble",
        dataset_hash=None,
        is_correct=False,
        feedback_type="incorrect",
        corrected_category="garbage",
        corrected_severity="small",
    ))
    assert dup["verification_status"] == "rejected"
    assert "duplicate_feedback" in dup["quality_flags"]

    # 3. Conflicting feedback by Officer 2 -> BOTH marked conflicting!
    fb2 = _run(svc.record_officer_feedback(
        tracking_id="GO24-001",
        complaint_id="cid-1",
        officer_id="off-2",
        original_image_reference="public/img1.jpg",
        original_ai_category="pothole",
        original_ai_severity="pending",
        original_confidence=0.62,
        model_version="v0.4.0-civic_ensemble",
        dataset_hash=None,
        is_correct=True,
        feedback_type="correct",
        corrected_category="pothole",
        corrected_severity="medium",
    ))
    assert fb2["verification_status"] == "conflicting"
    fb1_after = _run(db["officer_ai_feedback"].find_one({"feedback_id": fb1["feedback_id"]}))
    assert fb1_after["verification_status"] == "conflicting"

    # 4. Unverified / conflicting records MUST NOT enter dataset builder
    _, selected, _ = _run(svc.build_verified_feedback_dataset())
    assert len(selected) == 0

    # 5. Admin approves fb1 -> enters dataset builder -> retrain consumes it ONCE
    approved = _run(svc.verify_feedback(feedback_id=fb1["feedback_id"], decision="approved", reviewer_id="admin-1"))
    assert approved["verification_status"] == "approved"
    assert approved["training_status"] == "ready_for_training"

    job = _run(svc.run_controlled_retrain_job(triggered_by="admin-1"))
    assert job["status"] == "completed"
    assert job["dataset_summary"]["usable_samples"] == 1

    # Second retrain check -> 0 unused approved records -> skipped!
    job2 = _run(svc.run_controlled_retrain_job(triggered_by="admin-1"))
    assert job2["status"] == "skipped"


def test_active_learning_prioritizes_ambiguous_and_skips_easy():
    db = _FakeDB()
    now = datetime.now(timezone.utc)
    db["complaints"].docs = [
        {
            "tracking_id": "EASY-1",
            "category": "pothole",
            "department_code": "ROADS",
            "category_mismatch": False,
            "created_at": now,
            "evidence": [{"ai": {
                "status": "completed",
                "category": "pothole",
                "category_confidence": 0.97,
                "severity": "high",
                "top_predictions": [{"category": "pothole", "confidence": 0.97}, {"category": "other", "confidence": 0.02}],
            }}],
        },
        {
            "tracking_id": "HARD-1",
            "category": "garbage",
            "department_code": "SANITATION",
            "category_mismatch": True,
            "created_at": now,
            "evidence": [{"ai": {
                "status": "completed",
                "category": "pothole",
                "category_confidence": 0.51,
                "severity": "pending",
                "top_predictions": [{"category": "pothole", "confidence": 0.51}, {"category": "garbage", "confidence": 0.45}],
            }}],
        },
    ]
    svc = SelfLearningService(db=db)
    q = _run(svc.get_active_learning_queue(limit=10))
    ids = [item["tracking_id"] for item in q]
    assert "HARD-1" in ids
    assert "EASY-1" not in ids
    assert "garbage_vs_road_ambiguity" in q[0]["reasons"]


def test_failed_job_bad_candidate_gate_and_one_step_rollback(monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "AI_PROVIDER", "v06")
    db = _FakeDB()
    svc = SelfLearningService(db=db, min_approved_for_retrain=1)
    _run(svc.ensure_registry_seeded())

    # 1. Simulated job failure -> status='failed', production untouched
    fail_job = _run(svc.run_controlled_retrain_job(triggered_by="admin-1", force=True, fail_job_for_test=True))
    assert fail_job["status"] == "failed"

    # 2. Bad candidate metrics -> rejected by gates, refused promotion!
    bad_job = _run(svc.run_controlled_retrain_job(
        triggered_by="admin-1",
        force=True,
        simulated_candidate_metrics={"accuracy": 0.62, "macro_f1": 0.55, "garbage_to_road_fcr": 0.35, "p95_latency_ms": 95.0},
    ))
    assert bad_job["status"] == "rejected"
    with pytest.raises(AppException) as exc:
        _run(svc.promote_model(bad_job["candidate_model_version"], actor_id="admin-1"))
    assert exc.value.code == "PROMOTION_GATE_FAILED"

    # 3. Good candidate (`v0.5.0-go24-flat4-mlp`) promotes cleanly, then rollback restores previous!
    orig_prod = _run(db["ai_model_registry"].find_one({"status": "production"}))
    promoted = _run(svc.promote_model("v0.5.0-go24-flat4-mlp", actor_id="admin-1", reason="Passed all gates"))
    assert promoted["promoted"]["status"] == "production"

    rolled = _run(svc.rollback_model(actor_id="admin-1", reason="Rollback test"))
    assert rolled["restored"]["model_version"] == orig_prod["model_version"]
    assert rolled["rolled_back_from"] == "v0.5.0-go24-flat4-mlp"

    # 4. Dashboard metrics work cleanly
    dash = _run(svc.get_dashboard_metrics())
    assert "NOT true model accuracy" in dash["agreement_rate_disclaimer"]
    assert dash["production_model"]["model_version"] == orig_prod["model_version"]
