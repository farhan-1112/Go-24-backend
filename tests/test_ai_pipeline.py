from datetime import datetime, timezone

import pytest

from app.models.evidence import (
    EvidenceItem,
    TrustScoreResult,
)
from app.repositories.complaint_repository import ComplaintRepository
from app.services.ai.base import PROMPT_VERSION, VisionResult
from app.services.ai.fake_provider import FakeAIProvider
from app.services.ai_pipeline_service import AIPipelineService
from app.services.storage.local import LocalStorageService


@pytest.fixture
def fake_storage(tmp_path):
    return LocalStorageService(str(tmp_path / "storage"))


@pytest.fixture
def fake_provider():
    return FakeAIProvider(model_version="test-model-v1", default_severity="medium")


@pytest.fixture
def pipeline(fake_storage, fake_provider):
    repo = ComplaintRepository()
    return AIPipelineService(
        complaint_repo=repo,
        storage_service=fake_storage,
        ai_provider=fake_provider,
    )


async def _seed_complaint(repo, storage, category="pothole", initial_score=80):
    now = datetime.now(timezone.utc)
    key_pub = await storage.save_file(b"test_jpeg_bytes", "public", ext="jpg")
    key_orig = await storage.save_file(b"test_orig_bytes", "private", ext="jpg")

    doc = {
        "citizen_id": "test_citizen_123",
        "category": category,
        "department_code": "PWD",
        "description": "Test complaint",
        "location": {"type": "Point", "coordinates": [76.65, 12.30]},
        "locality": "Kuvempunagar",
        "pincode": "570023",
        "status": "submitted",
        "severity": "pending",
        "severity_rank": 0,
        "category_mismatch": False,
        "evidence": [
            EvidenceItem(
                key_original=key_orig,
                key_public=key_pub,
                sha256="abc",
                phash="123",
                mime="image/jpeg",
                size_bytes=100,
                trust=TrustScoreResult(
                    score=initial_score,
                    band="high" if initial_score >= 80 else "medium",
                    flags=[],
                    breakdown={"base": initial_score},
                ),
            ).model_dump()
        ],
        "status_history": [],
        "messages": [],
        "created_at": now,
        "updated_at": now,
    }
    return await repo.create_complaint(doc)


@pytest.mark.asyncio
async def test_ai_pipeline_success(pipeline, fake_storage, fake_provider):
    repo = pipeline.complaint_repo
    created = await _seed_complaint(repo, fake_storage, category="pothole")
    tracking_id = created["tracking_id"]

    res = await pipeline.run_ai_analysis_task(tracking_id)
    assert res is not None
    assert res["severity"] == "medium"
    assert res["severity_rank"] == 2
    assert res["category_mismatch"] is False

    ai = res["evidence"][0]["ai"]
    assert ai["status"] == "completed"
    assert ai["model_version"] == "test-model-v1"
    assert ai["prompt_version"] == PROMPT_VERSION
    assert ai["category"] == "pothole"


@pytest.mark.asyncio
async def test_ai_pipeline_category_mismatch(pipeline, fake_storage, fake_provider):
    repo = pipeline.complaint_repo
    created = await _seed_complaint(repo, fake_storage, category="pothole")
    tracking_id = created["tracking_id"]

    # Provider detects garbage instead of claimed pothole
    mismatch_result = VisionResult(
        category="garbage",
        category_confidence=0.95,
        severity="high",
        likely_ai_generated=False,
        ai_generated_confidence=0.01,
        scene_description="Heap of garbage on sidewalk",
        model_version="test-model-v1",
        prompt_version=PROMPT_VERSION,
    )
    fake_provider.set_next_result(mismatch_result)

    res = await pipeline.run_ai_analysis_task(tracking_id)
    assert res["category_mismatch"] is True
    assert res["severity"] == "high"
    assert res["severity_rank"] == 3


@pytest.mark.asyncio
async def test_ai_pipeline_generated_image_penalty(pipeline, fake_storage, fake_provider):
    repo = pipeline.complaint_repo
    created = await _seed_complaint(repo, fake_storage, category="pothole", initial_score=85)
    tracking_id = created["tracking_id"]

    ai_gen_result = VisionResult(
        category="pothole",
        category_confidence=0.90,
        severity="medium",
        likely_ai_generated=True,
        ai_generated_confidence=0.92,
        scene_description="Synthetic digital rendering of road crater",
        model_version="test-model-v1",
        prompt_version=PROMPT_VERSION,
    )
    fake_provider.set_next_result(ai_gen_result)

    res = await pipeline.run_ai_analysis_task(tracking_id)
    trust = res["evidence"][0]["trust"]
    # 85 - 40 = 45 -> medium band
    assert trust["score"] == 45
    assert trust["band"] == "low" or trust["band"] == "medium"
    assert "ai_generated_suspected" in trust["flags"]
    assert trust["breakdown"]["ai_generated_suspected"] == -40

    audit = res.get("audit_log", [])
    assert len(audit) > 0
    assert audit[0]["action"] == "trust_score_recomputed"


@pytest.mark.asyncio
async def test_ai_pipeline_provider_failure_and_retry(pipeline, fake_storage, fake_provider):
    repo = pipeline.complaint_repo
    created = await _seed_complaint(repo, fake_storage, category="pothole")
    tracking_id = created["tracking_id"]

    fake_provider.set_should_fail(True)

    res = await pipeline.run_ai_analysis_task(tracking_id)
    assert res is not None
    assert res["severity"] == "pending"
    assert res["severity_rank"] == 0

    ai = res["evidence"][0]["ai"]
    assert ai["status"] == "failed"
    assert "simulated 500" in ai["error"]


@pytest.mark.asyncio
async def test_ai_pipeline_concurrent_officer_update(pipeline, fake_storage, fake_provider):
    repo = pipeline.complaint_repo
    created = await _seed_complaint(repo, fake_storage, category="pothole")
    tracking_id = created["tracking_id"]

    # Simulate officer updating status to in_progress before/while AI runs
    now = datetime.now(timezone.utc)
    await repo.update_status_atomic(
        tracking_id=tracking_id,
        department_code="PWD",
        new_status="in_progress",
        history_entry={
            "from": "submitted",
            "to": "in_progress",
            "by": "officer_999",
            "role": "field_officer",
            "note": "Inspecting site",
            "at": now,
        },
    )

    # Run AI pipeline
    res = await pipeline.run_ai_analysis_task(tracking_id)

    # Ensure status was preserved and not overwritten!
    assert res["status"] == "in_progress"
    assert res["severity"] == "medium"
    assert res["severity_rank"] == 2
    assert res["evidence"][0]["ai"]["status"] == "completed"
