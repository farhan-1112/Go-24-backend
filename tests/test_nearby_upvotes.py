from datetime import datetime, timezone

import pytest

from app.core.config import settings
from app.core.errors import ConflictException, RateLimitException, UnprocessableException
from app.core.utils import create_opaque_id, resolve_opaque_id
from app.models.evidence import EvidenceItem, TrustScoreResult
from app.repositories.complaint_repository import ComplaintRepository
from app.services.complaint_service import ComplaintService


async def _seed_complaint(
    repo,
    citizen_id="citizen_1",
    category="pothole",
    status="submitted",
    lat=12.3052,
    lng=76.6552,
):
    now = datetime.now(timezone.utc)
    doc = {
        "citizen_id": citizen_id,
        "category": category,
        "department_code": "PWD",
        "description": "Pothole near palace",
        "location": {"type": "Point", "coordinates": [lng, lat]},
        "locality": "Lashkar Mohalla",
        "pincode": "570001",
        "status": status,
        "severity": "medium",
        "severity_rank": 2,
        "category_mismatch": False,
        "upvotes": 0,
        "evidence": [
            EvidenceItem(
                key_original="private/test.jpg",
                key_public="public/test.jpg",
                sha256="abc",
                phash="123",
                mime="image/jpeg",
                size_bytes=100,
                trust=TrustScoreResult(score=80, band="high", flags=[], breakdown={"base": 80}),
            ).model_dump()
        ],
        "status_history": [],
        "messages": [],
        "created_at": now,
        "updated_at": now,
    }
    return await repo.create_complaint(doc)


def test_opaque_id_generation_and_tampering():
    tracking_id = "GO24-MYS-ABC123"
    token = create_opaque_id(tracking_id)
    assert token.startswith("upv_")

    # Resolved properly
    assert resolve_opaque_id(token) == tracking_id

    # Tampered token fails
    tampered = token[:-2] + "xx"
    assert resolve_opaque_id(tampered) is None

    # Invalid token fails
    assert resolve_opaque_id("invalid-token") is None
    assert resolve_opaque_id("upv_not_valid_base64") is None


@pytest.mark.asyncio
async def test_find_nearby_open_complaints_radius_and_category():
    repo = ComplaintRepository()
    service = ComplaintService(complaint_repo=repo)

    # 1. Complaint at central palace (12.30520, 76.65520)
    await _seed_complaint(
        repo, citizen_id="cit_owner", category="pothole", lat=12.30520, lng=76.65520
    )

    # 2. Query within ~15m (12.30530, 76.65525) with same category
    res_nearby = await service.find_nearby_duplicates(
        lat=12.30530, lng=76.65525, category="pothole", citizen_id="cit_viewer"
    )
    assert res_nearby.count == 1
    item = res_nearby.items[0]
    assert item.distance_bucket in ("under_25m", "25m_to_50m")
    assert item.category == "pothole"
    assert item.opaque_id.startswith("upv_")
    # Verify tracking ID is NOT in the public item
    assert not hasattr(item, "tracking_id")

    # 3. Query with different category -> should NOT find it
    res_diff_cat = await service.find_nearby_duplicates(
        lat=12.30530, lng=76.65525, category="garbage", citizen_id="cit_viewer"
    )
    assert res_diff_cat.count == 0

    # 4. Query far away (>200m) -> should NOT find it
    res_far = await service.find_nearby_duplicates(
        lat=12.31000, lng=76.66000, category="pothole", citizen_id="cit_viewer"
    )
    assert res_far.count == 0

    # 5. Owner querying -> excluded because exclude_citizen_id matches owner
    res_owner = await service.find_nearby_duplicates(
        lat=12.30530, lng=76.65525, category="pothole", citizen_id="cit_owner"
    )
    assert res_owner.count == 0


@pytest.mark.asyncio
async def test_find_nearby_excludes_resolved_closed():
    repo = ComplaintRepository()
    service = ComplaintService(complaint_repo=repo)

    # Resolved complaint
    await _seed_complaint(
        repo, citizen_id="cit_1", category="pothole", status="resolved", lat=12.30520, lng=76.65520
    )

    res = await service.find_nearby_duplicates(
        lat=12.30525, lng=76.65520, category="pothole", citizen_id="cit_2"
    )
    assert res.count == 0


@pytest.mark.asyncio
async def test_upvote_lifecycle_and_fraud_controls():
    repo = ComplaintRepository()
    service = ComplaintService(complaint_repo=repo)

    created = await _seed_complaint(
        repo, citizen_id="cit_owner", category="pothole", status="submitted"
    )
    tracking_id = created["tracking_id"]
    opaque_id = create_opaque_id(tracking_id)

    # 1. Citizen cannot upvote own complaint
    with pytest.raises(UnprocessableException) as exc_info:
        await service.upvote_nearby_complaint(opaque_id, citizen_id="cit_owner")
    assert exc_info.value.code == "CANNOT_UPVOTE_OWN_COMPLAINT"

    # 2. Another citizen upvotes successfully
    upvote_res = await service.upvote_nearby_complaint(opaque_id, citizen_id="cit_supporter_1")
    assert upvote_res.upvotes == 1

    # Database count verified
    doc = await repo.get_by_tracking_id_unscoped(tracking_id)
    assert doc["upvotes"] == 1

    # 3. Same citizen upvoting again -> Conflict (409)
    with pytest.raises(ConflictException) as exc_info2:
        await service.upvote_nearby_complaint(opaque_id, citizen_id="cit_supporter_1")
    assert exc_info2.value.code == "ALREADY_UPVOTED"

    # 4. Another citizen upvotes -> count becomes 2
    upvote_res2 = await service.upvote_nearby_complaint(opaque_id, citizen_id="cit_supporter_2")
    assert upvote_res2.upvotes == 2

    # 5. Invalid opaque ID
    with pytest.raises(UnprocessableException) as exc_info3:
        await service.upvote_nearby_complaint("upv_invalid_payload", citizen_id="cit_supporter_3")
    assert exc_info3.value.code == "INVALID_OPAQUE_ID"


@pytest.mark.asyncio
async def test_upvote_daily_rate_limit(monkeypatch):
    repo = ComplaintRepository()
    service = ComplaintService(complaint_repo=repo)
    monkeypatch.setattr(settings, "UPVOTE_DAILY_LIMIT", 2)

    c1 = await _seed_complaint(repo, citizen_id="owner_1", category="pothole", lat=12.1, lng=76.1)
    c2 = await _seed_complaint(repo, citizen_id="owner_2", category="pothole", lat=12.2, lng=76.2)
    c3 = await _seed_complaint(repo, citizen_id="owner_3", category="pothole", lat=12.3, lng=76.3)

    supporter = "cit_active_voter"
    await service.upvote_nearby_complaint(create_opaque_id(c1["tracking_id"]), supporter)
    await service.upvote_nearby_complaint(create_opaque_id(c2["tracking_id"]), supporter)

    # 3rd vote exceeds limit
    with pytest.raises(RateLimitException) as exc_info:
        await service.upvote_nearby_complaint(create_opaque_id(c3["tracking_id"]), supporter)
    assert exc_info.value.code == "UPVOTE_DAILY_LIMIT_EXCEEDED"
