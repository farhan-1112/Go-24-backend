import io
from datetime import datetime, timezone

import cv2
import numpy as np
import pytest
from PIL import Image

from app.core.config import settings
from app.services.ai.civic_ensemble_provider import CivicEnsembleProvider
from app.services.ai.civic_features import compute_visual_quality, extract_features
from app.services.ai.factory import (
    clear_ensemble_provider_cache,
    get_ai_provider,
    get_ai_readiness_info,
)
from app.services.ai.routing_recommender import recommend_routing
from app.services.ai_pipeline_service import AIPipelineService


def _encode_bgr_to_jpeg(bgr: np.ndarray) -> bytes:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_civic_feature_extractor_dimensions_and_quality():
    rng = np.random.default_rng(42)
    noisy = rng.integers(30, 220, size=(240, 320, 3), dtype=np.uint8)
    feats = extract_features(noisy)
    assert feats.shape == (821,)
    assert feats.dtype == np.float32

    quality = compute_visual_quality(noisy)
    assert set(quality.keys()) == {
        "blur_score",
        "mean_brightness",
        "is_blurry",
        "is_underexposed",
        "is_overexposed",
    }
    assert quality["is_blurry"] is False
    assert quality["is_underexposed"] is False
    assert quality["is_overexposed"] is False


@pytest.mark.asyncio
async def test_civic_ensemble_provider_blank_frame_rejected_by_relevance_gate():
    provider = CivicEnsembleProvider(model_path="models/ai_services/civic_issue_model.joblib")
    assert provider.is_loaded is True

    blank = np.full((300, 300, 3), 128, dtype=np.uint8)
    res = await provider.analyse(_encode_bgr_to_jpeg(blank), claimed_category="pothole")
    assert res.is_civic_issue is False
    assert res.category == "other"
    assert res.severity == "pending"
    assert res.model_version == "v0.4.0-civic_ensemble"


@pytest.mark.asyncio
async def test_civic_ensemble_provider_classifies_textured_road_image():
    provider = CivicEnsembleProvider(
        model_path="models/ai_services/civic_issue_model.joblib",
        relevance_threshold=0.20,
    )
    assert provider.is_loaded is True

    # Construct textured asphalt-like frame with dark central cavity
    rng = np.random.default_rng(7)
    img = rng.integers(85, 130, size=(240, 320, 3), dtype=np.uint8)
    cv2.circle(img, (160, 120), 45, (25, 25, 28), -1)
    cv2.circle(img, (160, 120), 48, (150, 150, 155), 3)

    res = await provider.analyse(_encode_bgr_to_jpeg(img), claimed_category="pothole")
    assert res.category in ("pothole", "garbage", "other")
    assert res.fine_category in {
        "broken road",
        "garbage dump",
        "open manhole",
        "pothole",
        "road crack",
        "waterlogging",
    }
    assert len(res.top_predictions) == 2
    assert res.visual_quality is not None
    assert res.recommended_department in {"ROADS", "SANITATION", "DRAINAGE"}


def test_factory_ensemble_readiness_has_no_filesystem_paths(monkeypatch):
    clear_ensemble_provider_cache()
    monkeypatch.setattr(settings, "AI_ENABLED", True)
    monkeypatch.setattr(settings, "AI_PROVIDER", "ensemble")
    monkeypatch.setattr(settings, "AI_ENSEMBLE_MODEL_PATH", "models/ai_services/civic_issue_model.joblib")

    provider = get_ai_provider()
    assert isinstance(provider, CivicEnsembleProvider)

    info = get_ai_readiness_info()
    assert info["provider"] == "ensemble"
    assert info["model_loaded"] is True
    assert info["model_version"] == "v0.4.0-civic_ensemble"
    assert "models/" not in str(info)
    assert "civic_issue_model" not in str(info)
    clear_ensemble_provider_cache()


def test_routing_recommender_ranks_department_zone_and_load():
    officers = [
        {"id": "off-1", "name": "A", "department_id": "ROADS", "zone": "South", "active_load": 5, "status": "active"},
        {"id": "off-2", "name": "B", "department_id": "DRAINAGE", "zone": "Central Zone", "active_load": 4, "status": "active"},
        {"id": "off-3", "name": "C", "department_id": "DRAINAGE", "zone": "Central Zone", "active_load": 1, "status": "active"},
    ]
    res = recommend_routing(issue_category="open manhole", zone="Central Zone", officers=officers)
    assert res["routing_mode"] == "OFFICER_SELECTED"
    assert res["department"]["code"] == "DRAINAGE"
    assert res["recommended_officer"]["officer_id"] == "off-3"


@pytest.mark.asyncio
async def test_ai_pipeline_persists_ensemble_fields(monkeypatch):
    from mongomock_motor import AsyncMongoMockClient

    client = AsyncMongoMockClient()
    db = client["go24_complaints_test"]
    monkeypatch.setattr("app.services.ai_pipeline_service.get_complaints_db", lambda: db)
    monkeypatch.setattr("app.repositories.complaint_repository.get_complaints_db", lambda: db)

    class _FakeStorage:
        def __init__(self, payload: bytes):
            self.payload = payload

        async def get_file(self, key: str) -> bytes:
            return self.payload

    rng = np.random.default_rng(11)
    img = rng.integers(60, 180, size=(240, 320, 3), dtype=np.uint8)
    jpeg_bytes = _encode_bgr_to_jpeg(img)

    await db.complaints.insert_one(
        {
            "tracking_id": "GO24-ENS-001",
            "category": "pothole",
            "status": "submitted",
            "created_at": datetime.now(timezone.utc),
            "evidence": [{"key_public": "pub/GO24-ENS-001.jpg"}],
        }
    )

    provider = CivicEnsembleProvider(model_path="models/ai_services/civic_issue_model.joblib")
    service = AIPipelineService(storage_service=_FakeStorage(jpeg_bytes), ai_provider=provider)
    updated = await service.run_ai_analysis_task("GO24-ENS-001")

    assert updated is not None
    ai_doc = updated["evidence"][0]["ai"]
    assert ai_doc["status"] == "completed"
    assert ai_doc["model_version"] == "v0.4.0-civic_ensemble"
    assert ai_doc["fine_category"] is not None
    assert ai_doc["visual_quality"] is not None
    assert ai_doc["recommended_department"] in {"ROADS", "SANITATION", "DRAINAGE"}


@pytest.mark.asyncio
async def test_ai_analyze_endpoint_returns_prediction_for_citizen(
    client, auth_database, monkeypatch
):
    from bson import ObjectId

    from app.core.security import create_access_token

    clear_ensemble_provider_cache()
    monkeypatch.setattr(settings, "AI_ENABLED", True)
    monkeypatch.setattr(settings, "AI_PROVIDER", "ensemble")
    monkeypatch.setattr(settings, "AI_ENSEMBLE_MODEL_PATH", "models/ai_services/civic_issue_model.joblib")

    cid = ObjectId()
    await auth_database.citizens.insert_one(
        {"_id": cid, "full_name": "Test Citizen", "email": "cit@example.com", "is_verified": True, "status": "active"}
    )
    token = create_access_token(subject=str(cid), role="citizen")
    citizen_headers = {"Authorization": f"Bearer {token}"}

    rng = np.random.default_rng(19)
    img = rng.integers(50, 190, size=(240, 320, 3), dtype=np.uint8)
    jpeg_bytes = _encode_bgr_to_jpeg(img)

    resp = await client.post(
        "/api/v1/complaints/ai-analyze",
        headers=citizen_headers,
        files={"photo": ("road.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert body["model_version"] == "v0.4.0-civic_ensemble"
    assert body["fine_category"] in {
        "broken road",
        "garbage dump",
        "open manhole",
        "pothole",
        "road crack",
        "waterlogging",
    }
    assert body["recommended_department"] in {"ROADS", "SANITATION", "DRAINAGE"}
    clear_ensemble_provider_cache()
