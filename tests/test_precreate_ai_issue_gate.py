"""Tests that the pre-create AI no-issue gate blocks clean/no-issue photos when AI_PROVIDER=v06."""

from __future__ import annotations

import io
from unittest.mock import AsyncMock, MagicMock, patch

from PIL import Image

from app.core.config import settings
from app.services.ai.base import VisionResult


def _make_jpeg() -> bytes:
    im = Image.new("RGB", (640, 640), (110, 110, 115))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


async def test_v06_precreate_gate_blocks_no_civic_issue(client, auth_database, complaints_database, monkeypatch):
    from bson import ObjectId

    from app.core.security import create_access_token
    from app.db.seed import seed_database

    await seed_database(auth_database, complaints_database)
    cit_oid = ObjectId()
    await auth_database.citizens.insert_one({
        "_id": cit_oid,
        "full_name": "Gate Test",
        "email": "gate@test.local",
        "role": "citizen",
        "status": "active",
        "language": "en",
    })
    token = create_access_token(subject=str(cit_oid), role="citizen")

    monkeypatch.setattr(settings, "AI_ENABLED", True)
    monkeypatch.setattr(settings, "AI_PROVIDER", "v06")
    monkeypatch.setattr(settings, "EVIDENCE_POLICY_STRICT", False)

    fake_provider = MagicMock()
    fake_provider.analyse = AsyncMock(
        return_value=VisionResult(
            category="other",
            category_confidence=0.92,
            severity="pending",
            model_version="v0.6.0-go24-road-defect-suite",
            fine_category="no_road_defect",
            is_civic_issue=False,
            defect_presence_status="NO_ROAD_DEFECT",
            relevance_reason="No road defect detected (normal road / clean scene, 92.0%).",
        )
    )

    with patch("app.services.ai.factory.get_ai_provider", return_value=fake_provider):
        resp = await client.post(
            "/api/v1/complaints",
            headers={"Authorization": f"Bearer {token}"},
            data={
                "category": "pothole",
                "description": "Clean road test",
                "lat": "12.3056",
                "lng": "76.6571",
                "locality": "Mysuru",
                "pincode": "570001",
                "capture_method": "native_camera",
            },
            files={"photo": ("road.jpg", _make_jpeg(), "image/jpeg")},
        )

    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "NO_CIVIC_ISSUE_DETECTED"
    assert await complaints_database.complaints.count_documents({}) == 0
    assert await complaints_database.media_files.count_documents({}) == 0
