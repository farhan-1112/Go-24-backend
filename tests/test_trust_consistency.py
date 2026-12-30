from datetime import datetime, timezone

import pytest

from app.core.config import settings
from app.core.security import create_access_token
from app.db.seed import seed_database
from app.models.evidence import EvidenceItem, TrustScoreResult
from app.repositories.citizen_repository import CitizenRepository
from app.repositories.complaint_repository import ComplaintRepository
from app.services.ai.base import PROMPT_VERSION, VisionResult
from app.services.ai.fake_provider import FakeAIProvider
from app.services.ai_pipeline_service import AIPipelineService
from app.services.evidence_service import (
    EvidenceService,
    compute_trust_band,
    extract_evidence_trust,
    recompute_trust_score,
)
from app.services.storage.local import LocalStorageService
from scripts.migrate_trust_schema import migrate_complaints_collection
from tests.image_fixtures import make_mysuru_jpeg, make_no_exif_jpeg


@pytest.mark.asyncio
async def test_newly_created_complaint_exposes_trust_in_officer_portal_and_hides_from_citizen_gets(
    client, auth_database, complaints_database
):
    await seed_database(auth_database, complaints_database)

    cit_repo = CitizenRepository(auth_database)
    await cit_repo.create_citizen(
        full_name="Asha Mysuru",
        email="asha.trust@example.com",
        password_hash="$argon2id$v=19$m=65536,t=3,p=4$fakehash",
        pincode="570001",
        address="Lakshmipuram, Mysuru",
        language="en",
        policy_version="1.0",
    )
    await cit_repo.col.update_one(
        {"email": "asha.trust@example.com"},
        {"$set": {"email_verified": True}},
    )
    user = await cit_repo.get_by_email("asha.trust@example.com")
    cit_token = create_access_token(subject=str(user["_id"]), role="citizen")

    # 1. File high-trust complaint with full EXIF + matching browser GPS
    r_high = await client.post(
        "/api/v1/complaints",
        data={
            "category": "pothole",
            "description": "Pothole near temple circle",
            "lat": "12.2850",
            "lng": "76.6350",
            "browser_lat": "12.2850",
            "browser_lng": "76.6350",
            "browser_accuracy": "10.0",
        },
        files={"photo": ("pothole_exif.jpg", make_mysuru_jpeg(), "image/jpeg")},
        headers={"Authorization": f"Bearer {cit_token}"},
    )
    assert r_high.status_code == 201
    tid_high = r_high.json()["tracking_id"]

    # 2. File lower-trust complaint via live capture session with no EXIF and >500m (within 1000m) browser GPS
    sess_res = await client.post(
        "/api/v1/complaints/capture-sessions",
        json={"pin_lat": 12.2860, "pin_lng": 76.6360},
        headers={"Authorization": f"Bearer {cit_token}"},
    )
    assert sess_res.status_code == 201
    sess_id = sess_res.json()["session_id"]

    r_low = await client.post(
        "/api/v1/complaints",
        data={
            "category": "pothole",
            "description": "No exif photo",
            "lat": "12.2860",
            "lng": "76.6360",
            "browser_lat": "12.2920",
            "browser_lng": "76.6410",
            "capture_method": "web_camera",
            "capture_session_id": sess_id,
        },
        files={"photo": ("pothole_noexif.jpg", make_no_exif_jpeg(), "image/jpeg")},
        headers={"Authorization": f"Bearer {cit_token}"},
    )
    assert r_low.status_code == 201
    tid_low = r_low.json()["tracking_id"]

    # Citizen GET endpoints must NEVER expose trust or AI fields
    mine_res = await client.get("/api/v1/complaints/mine", headers={"Authorization": f"Bearer {cit_token}"})
    assert mine_res.status_code == 200
    for item in mine_res.json()["items"]:
        assert "trust" not in item
        assert "trust_score" not in item
        assert "trust_band" not in item
        assert "ai" not in item

    cit_detail = await client.get(
        f"/api/v1/complaints/{tid_high}", headers={"Authorization": f"Bearer {cit_token}"}
    )
    assert cit_detail.status_code == 200
    detail_payload = cit_detail.json()
    for hidden_key in ("trust", "trust_score", "trust_band", "flags", "checks", "ai", "severity"):
        assert hidden_key not in detail_payload

    # Login as Roads officer
    off_login = await client.post(
        "/api/v1/auth/login",
        json={"email": settings.ROADS_OFFICER_EMAIL, "password": settings.ROADS_OFFICER_PASSWORD},
    )
    assert off_login.status_code == 200
    off_token = off_login.json()["access_token"]

    # Officer list sees real numeric trust_score, band, and flags
    off_list = await client.get(
        "/api/v1/officer/complaints?sort_by=trust_desc",
        headers={"Authorization": f"Bearer {off_token}"},
    )
    assert off_list.status_code == 200
    items = off_list.json()["items"]
    assert len(items) == 2
    assert items[0]["tracking_id"] == tid_high
    assert items[0]["trust_score"] >= 70
    assert items[0]["trust_band"] == "high"
    assert items[1]["tracking_id"] == tid_low
    assert items[1]["trust_score"] < items[0]["trust_score"]
    low_band = items[1]["trust_band"]
    assert low_band in {"low", "medium"}
    assert "browser_location_mismatch" in items[1]["flags"]

    # Ascending sort & trust_band filter work on nested documents
    off_low = await client.get(
        f"/api/v1/officer/complaints?trust_band={low_band}&sort_by=trust_asc",
        headers={"Authorization": f"Bearer {off_token}"},
    )
    assert off_low.status_code == 200
    assert off_low.json()["total"] == 1
    assert off_low.json()["items"][0]["tracking_id"] == tid_low

    # Officer detail shows populated trust_score, trust_band, flags, and pipeline checks
    off_det = await client.get(
        f"/api/v1/officer/complaints/{tid_low}",
        headers={"Authorization": f"Bearer {off_token}"},
    )
    assert off_det.status_code == 200
    ev = off_det.json()["evidence"]
    assert ev["trust_score"] == items[1]["trust_score"]
    assert ev["trust_band"] == low_band
    assert "browser_location_mismatch" in ev["flags"]
    assert ev["checks"]["capture_origin"] == "pass"
    assert ev["checks"]["location_match"] in {"pass", "info"}


@pytest.mark.asyncio
async def test_trust_band_unified_between_evidence_and_ai_recomputation(tmp_path):
    storage = LocalStorageService(str(tmp_path / "st"))
    ev_svc = EvidenceService(storage_service=storage)

    # Initial score 70 -> high (>=70); AI -40 -> 30 -> low (<40)
    # Previously ai_pipeline_service summed breakdown without base_score (bug!) and used 80/50 bands.
    item = await ev_svc.process_evidence(
        raw_bytes=make_mysuru_jpeg(),
        original_filename="test.jpg",
        map_pin=(12.2850, 76.6350),
    )
    assert item.trust.band == compute_trust_band(item.trust.score)

    recomputed = recompute_trust_score(
        existing_trust=item.trust.model_dump(),
        penalty_key="ai_generated_suspected",
        penalty_pts=-40,
        flag="ai_generated_suspected",
    )
    expected_score = max(0, min(100, item.trust.score - 40))
    assert recomputed["score"] == expected_score
    assert recomputed["band"] == compute_trust_band(expected_score)

    # Test real AIPipelineService end-to-end with realistic EvidenceItem (no "base" key in breakdown)
    repo = ComplaintRepository()
    provider = FakeAIProvider()
    provider.set_next_result(
        VisionResult(
            category="pothole",
            category_confidence=0.95,
            severity="high",
            likely_ai_generated=True,
            ai_generated_confidence=0.95,
            model_version="test-v1",
            prompt_version=PROMPT_VERSION,
        )
    )
    pipeline = AIPipelineService(complaint_repo=repo, storage_service=storage, ai_provider=provider)
    created = await repo.create_complaint(
        {
            "citizen_id": "cit_1",
            "category": "pothole",
            "department_code": "ROADS",
            "status": "submitted",
            "severity": "pending",
            "severity_rank": 0,
            "category_mismatch": False,
            "evidence": [item.model_dump()],
            "status_history": [],
            "messages": [],
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        }
    )
    updated = await pipeline.run_ai_analysis_task(created["tracking_id"])
    new_trust = updated["evidence"][0]["trust"]
    assert new_trust["score"] == expected_score
    assert new_trust["band"] == compute_trust_band(expected_score)


def test_extract_and_migrate_legacy_flat_trust_schema(complaints_database):
    legacy_ev = {
        "key_public": "public/2026/11/a.jpg",
        "trust_score": 68,
        "trust_band": "medium",
        "flags": ["no_exif"],
        "checks": {"format_valid": True},
    }
    parsed = extract_evidence_trust(legacy_ev)
    assert parsed["score"] == 68
    assert parsed["band"] == "medium"
    assert parsed["flags"] == ["no_exif"]
    assert parsed["checks"] == {"format_valid": True}

    nested_ev = EvidenceItem(
        key_original="priv.jpg",
        key_public="pub.jpg",
        sha256="a",
        phash="b",
        mime="image/jpeg",
        size_bytes=100,
        trust=TrustScoreResult(score=75, band="high", flags=[], breakdown={"exif_recent": 15}),
    ).model_dump()
    parsed_nested = extract_evidence_trust(nested_ev)
    assert parsed_nested["score"] == 75
    assert parsed_nested["band"] == "high"
    assert parsed_nested["checks"]["exif_metadata_present"] is True

    # Test idempotent synchronous migration helper using mongomock delegate
    col = complaints_database.complaints.delegate
    col.insert_one({"tracking_id": "GO24-MYS-OLD1", "evidence": [legacy_ev]})
    col.insert_one({"tracking_id": "GO24-MYS-NEW1", "evidence": [nested_ev]})

    dry = migrate_complaints_collection(col, apply_changes=False)
    assert dry["docs_needing_migration"] == 1
    assert dry["docs_updated"] == 0

    applied = migrate_complaints_collection(col, apply_changes=True)
    assert applied["docs_needing_migration"] == 1
    assert applied["docs_updated"] == 1

    # Running again must be idempotent (0 needing migration)
    again = migrate_complaints_collection(col, apply_changes=True)
    assert again["docs_needing_migration"] == 0
    assert again["docs_updated"] == 0
