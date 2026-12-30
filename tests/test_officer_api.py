import io
from datetime import datetime, timedelta, timezone

import pytest
from PIL import Image

from app.core.config import settings
from app.db.seed import seed_database
from app.repositories.citizen_repository import CitizenRepository
from app.repositories.complaint_repository import ComplaintRepository


def make_test_image(width=800, height=600):
    """Generates a valid test JPEG image."""
    img = Image.new("RGB", (width, height), color=(100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


@pytest.fixture(autouse=True)
async def setup_meta(mock_mongo):
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    complaints_db = mock_mongo[settings.MONGO_DB_COMPLAINTS]
    await seed_database(auth_db, complaints_db)


async def get_officer_token(client, email, password):
    login_res = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login_res.status_code == 200
    return login_res.json()["access_token"]


async def create_test_complaint(
    mock_mongo,
    tracking_id: str,
    category: str,
    department_code: str,
    status: str = "submitted",
    created_at=None,
    trust_score=80,
    trust_band="high",
):
    complaints_db = mock_mongo[settings.MONGO_DB_COMPLAINTS]
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]

    # Create test citizen
    citizen_repo = CitizenRepository(auth_db)
    citizen = await citizen_repo.create_citizen(
        full_name="Deepa Gowda",
        email=f"citizen.{tracking_id.lower()}@mysuru.test",
        password_hash="fakehash",
        address="Kuvempunagar, Mysuru",
        pincode="570023",
        language="kn",
    )
    citizen_id = str(citizen["_id"])

    now = created_at or datetime.now(timezone.utc)
    doc = {
        "tracking_id": tracking_id,
        "citizen_id": citizen_id,
        "category": category,
        "department_code": department_code,
        "description": f"Test grievance for {department_code}",
        "location": {"type": "Point", "coordinates": [76.634, 12.327]},
        "locality": "Kuvempunagar",
        "pincode": "570023",
        "status": status,
        "priority": "normal",
        "severity": "pending",
        "evidence": [
            {
                "key_private": f"private/test/{tracking_id}.jpg",
                "key_public": f"public/test/{tracking_id}.jpg",
                "sha256": f"sha256_{tracking_id}",
                "phash": "0123456789abcdef",
                "mime_type": "image/jpeg",
                "trust_score": trust_score,
                "trust_band": trust_band,
                "flags": [],
                "checks": {"format_valid": True, "has_exif": True},
                "created_at": now,
            }
        ],
        "after_evidence": [],
        "status_history": [
            {
                "from": None,
                "to": status,
                "by": citizen_id,
                "role": "citizen",
                "note": "Filed by citizen",
                "at": now,
            }
        ],
        "messages": [],
        "created_at": now,
        "updated_at": now,
    }
    repo = ComplaintRepository(complaints_db)
    await repo.col.insert_one(doc)
    return doc


@pytest.mark.asyncio
async def test_officer_list_scoped_to_department(client, mock_mongo):
    roads_token = await get_officer_token(
        client, settings.ROADS_OFFICER_EMAIL, settings.ROADS_OFFICER_PASSWORD
    )
    sanitation_token = await get_officer_token(
        client, settings.SANITATION_OFFICER_EMAIL, settings.SANITATION_OFFICER_PASSWORD
    )

    # Insert 2 ROADS and 1 SANITATION complaint
    await create_test_complaint(mock_mongo, "GO24-MYS-RD0001", "pothole", "ROADS")
    await create_test_complaint(mock_mongo, "GO24-MYS-RD0002", "pothole", "ROADS")
    await create_test_complaint(mock_mongo, "GO24-MYS-SN0001", "garbage", "SANITATION")

    # 1. Roads officer query
    res_roads = await client.get(
        "/api/v1/officer/complaints",
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert res_roads.status_code == 200
    data_roads = res_roads.json()
    assert data_roads["total"] == 2
    assert all(item["department_code"] == "ROADS" for item in data_roads["items"])

    # 2. Sanitation officer query
    res_san = await client.get(
        "/api/v1/officer/complaints",
        headers={"Authorization": f"Bearer {sanitation_token}"},
    )
    assert res_san.status_code == 200
    data_san = res_san.json()
    assert data_san["total"] == 1
    assert data_san["items"][0]["department_code"] == "SANITATION"
    assert data_san["items"][0]["tracking_id"] == "GO24-MYS-SN0001"


@pytest.mark.asyncio
async def test_officer_detail_scoped_and_minimal_citizen_privacy(client, mock_mongo):
    roads_token = await get_officer_token(
        client, settings.ROADS_OFFICER_EMAIL, settings.ROADS_OFFICER_PASSWORD
    )
    sanitation_token = await get_officer_token(
        client, settings.SANITATION_OFFICER_EMAIL, settings.SANITATION_OFFICER_PASSWORD
    )

    await create_test_complaint(mock_mongo, "GO24-MYS-RD0003", "pothole", "ROADS")

    # 1. Roads officer reads ROADS complaint -> 200 OK
    res = await client.get(
        "/api/v1/officer/complaints/GO24-MYS-RD0003",
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["tracking_id"] == "GO24-MYS-RD0003"
    assert data["department_code"] == "ROADS"
    assert data["evidence"]["trust_band"] == "high"

    # Verify strict minimal citizen exposure: display name and language ONLY
    assert data["citizen"]["name"] == "Deepa Gowda"
    assert data["citizen"]["language"] == "kn"
    assert "address" not in data["citizen"]
    assert "email" not in data["citizen"]
    assert "phone" not in data["citizen"]

    # 2. Sanitation officer tries to access ROADS complaint -> 404 NOT_FOUND (Anti-IDOR)
    cross_res = await client.get(
        "/api/v1/officer/complaints/GO24-MYS-RD0003",
        headers={"Authorization": f"Bearer {sanitation_token}"},
    )
    assert cross_res.status_code == 404
    assert cross_res.json()["error"]["code"] == "NOT_FOUND"


@pytest.mark.asyncio
async def test_officer_ist_date_filtering(client, mock_mongo):
    roads_token = await get_officer_token(
        client, settings.ROADS_OFFICER_EMAIL, settings.ROADS_OFFICER_PASSWORD
    )

    # IST offset is +05:30
    ist_tz = timezone(timedelta(hours=5, minutes=30))
    # 2026-11-16 23:45 IST -> 2026-11-16 18:15 UTC
    dt_day1 = datetime(2026, 11, 16, 23, 45, tzinfo=ist_tz).astimezone(timezone.utc)
    # 2026-11-17 00:15 IST -> 2026-11-16 18:45 UTC
    dt_day2 = datetime(2026, 11, 17, 0, 15, tzinfo=ist_tz).astimezone(timezone.utc)

    await create_test_complaint(
        mock_mongo, "GO24-MYS-DAY1", "pothole", "ROADS", created_at=dt_day1
    )
    await create_test_complaint(
        mock_mongo, "GO24-MYS-DAY2", "pothole", "ROADS", created_at=dt_day2
    )

    # Filter for 2026-11-16 IST only
    res = await client.get(
        "/api/v1/officer/complaints?from_date=2026-11-16&to_date=2026-11-16",
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 1
    assert data["items"][0]["tracking_id"] == "GO24-MYS-DAY1"

    # Filter for 2026-11-17 IST only
    res2 = await client.get(
        "/api/v1/officer/complaints?from_date=2026-11-17&to_date=2026-11-17",
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert res2.status_code == 200
    data2 = res2.json()
    assert data2["total"] == 1
    assert data2["items"][0]["tracking_id"] == "GO24-MYS-DAY2"


@pytest.mark.asyncio
async def test_officer_status_transitions_and_rules(client, mock_mongo):
    roads_token = await get_officer_token(
        client, settings.ROADS_OFFICER_EMAIL, settings.ROADS_OFFICER_PASSWORD
    )
    await create_test_complaint(mock_mongo, "GO24-MYS-TRANS", "pothole", "ROADS", status="submitted")

    # 1. Invalid jump: submitted -> resolved directly -> 409 INVALID_TRANSITION
    res_bad = await client.patch(
        "/api/v1/officer/complaints/GO24-MYS-TRANS/status",
        json={"to_status": "resolved"},
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert res_bad.status_code == 409
    assert res_bad.json()["error"]["code"] == "INVALID_TRANSITION"

    # 2. Rejection requires note -> 422 NOTE_REQUIRED
    res_reject_empty = await client.patch(
        "/api/v1/officer/complaints/GO24-MYS-TRANS/status",
        json={"to_status": "rejected", "note": ""},
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert res_reject_empty.status_code == 422
    assert res_reject_empty.json()["error"]["code"] == "NOTE_REQUIRED"

    # 3. Valid transition: submitted -> under_review
    res_ur = await client.patch(
        "/api/v1/officer/complaints/GO24-MYS-TRANS/status",
        json={"to_status": "under_review", "note": "Reviewing with zone inspector"},
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert res_ur.status_code == 200
    assert res_ur.json()["status"] == "under_review"

    # 4. Valid transition: under_review -> in_progress
    res_ip = await client.patch(
        "/api/v1/officer/complaints/GO24-MYS-TRANS/status",
        json={"to_status": "in_progress", "note": "Repair crew dispatched"},
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert res_ip.status_code == 200
    assert res_ip.json()["status"] == "in_progress"

    # 5. in_progress -> resolved without after-photo -> 422 AFTER_PHOTO_REQUIRED
    res_res_no_photo = await client.patch(
        "/api/v1/officer/complaints/GO24-MYS-TRANS/status",
        json={"to_status": "resolved", "note": "Filled pothole"},
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert res_res_no_photo.status_code == 422
    assert res_res_no_photo.json()["error"]["code"] == "AFTER_PHOTO_REQUIRED"


@pytest.mark.asyncio
async def test_status_concurrency_conflict(client, mock_mongo):
    roads_token = await get_officer_token(
        client, settings.ROADS_OFFICER_EMAIL, settings.ROADS_OFFICER_PASSWORD
    )
    await create_test_complaint(mock_mongo, "GO24-MYS-RACE", "pothole", "ROADS", status="submitted")

    # Officer A transitions from submitted -> under_review
    res_a = await client.patch(
        "/api/v1/officer/complaints/GO24-MYS-RACE/status",
        json={"from_status": "submitted", "to_status": "under_review", "note": "Officer A action"},
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert res_a.status_code == 200

    # Officer B had stale state and also tries to act from "submitted" -> rejected
    res_b = await client.patch(
        "/api/v1/officer/complaints/GO24-MYS-RACE/status",
        json={"from_status": "submitted", "to_status": "rejected", "note": "Duplicate report"},
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert res_b.status_code == 409
    assert res_b.json()["error"]["code"] == "CONCURRENT_UPDATE_CONFLICT"


@pytest.mark.asyncio
async def test_after_photo_upload_and_resolution(client, mock_mongo):
    roads_token = await get_officer_token(
        client, settings.ROADS_OFFICER_EMAIL, settings.ROADS_OFFICER_PASSWORD
    )
    await create_test_complaint(mock_mongo, "GO24-MYS-PHOTO", "pothole", "ROADS", status="in_progress")

    # 1. Upload after-photo
    img_bytes = make_test_image(800, 600)
    upload_res = await client.post(
        "/api/v1/officer/complaints/GO24-MYS-PHOTO/after-photo",
        files={"photo": ("fixed.jpg", img_bytes, "image/jpeg")},
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert upload_res.status_code == 201
    upload_data = upload_res.json()
    assert "after_photo_url" in upload_data

    # 2. Now transition to resolved succeeds
    res_resolved = await client.patch(
        "/api/v1/officer/complaints/GO24-MYS-PHOTO/status",
        json={"to_status": "resolved", "note": "Road surface repaved completely"},
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert res_resolved.status_code == 200
    data = res_resolved.json()
    assert data["status"] == "resolved"
    assert data["after_photo_url"] is not None

    # 3. Transition resolved -> closed is accepted by OfficerStatusUpdateRequest
    res_closed = await client.patch(
        "/api/v1/officer/complaints/GO24-MYS-PHOTO/status",
        json={"from_status": "resolved", "to_status": "closed", "note": "Verified and closed"},
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert res_closed.status_code == 200
    assert res_closed.json()["status"] == "closed"

    # 4. Transition closed -> reopened works if follow-up inspection is needed
    res_reopened = await client.patch(
        "/api/v1/officer/complaints/GO24-MYS-PHOTO/status",
        json={"from_status": "closed", "to_status": "reopened", "note": "Follow-up inspection"},
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert res_reopened.status_code == 200
    assert res_reopened.json()["status"] == "reopened"


@pytest.mark.asyncio
async def test_officer_message_thread(client, mock_mongo):
    roads_token = await get_officer_token(
        client, settings.ROADS_OFFICER_EMAIL, settings.ROADS_OFFICER_PASSWORD
    )
    await create_test_complaint(mock_mongo, "GO24-MYS-MSG", "pothole", "ROADS")

    msg_res = await client.post(
        "/api/v1/officer/complaints/GO24-MYS-MSG/messages",
        json={"text": "Our maintenance van is en route to site."},
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert msg_res.status_code == 201
    msg_data = msg_res.json()
    assert msg_data["from_role"] == "officer"
    assert msg_data["text"] == "Our maintenance van is en route to site."

    # Fetch detail to verify message persistence in thread
    detail_res = await client.get(
        "/api/v1/officer/complaints/GO24-MYS-MSG",
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert detail_res.status_code == 200
    detail_data = detail_res.json()
    assert len(detail_data["messages"]) == 1
    assert detail_data["messages"][0]["text"] == "Our maintenance van is en route to site."


@pytest.mark.asyncio
async def test_officer_filters_tolerate_empty_params_and_regex_search(client, mock_mongo):
    roads_token = await get_officer_token(
        client, settings.ROADS_OFFICER_EMAIL, settings.ROADS_OFFICER_PASSWORD
    )
    await create_test_complaint(mock_mongo, "GO24-MYS-FLT1", "pothole", "ROADS", status="submitted")

    # Empty strings in query parameters (e.g. unchecked category_mismatch="") must NOT return 422
    res_empty = await client.get(
        "/api/v1/officer/complaints?status=&severity=&category_mismatch=&trust_band=&from_date=&to_date=&q=&sort_by=newest",
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert res_empty.status_code == 200
    assert res_empty.json()["total"] == 1

    # Regex special chars and pincode searches work without failing
    res_regex = await client.get(
        "/api/v1/officer/complaints?q=(570023)",
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert res_regex.status_code == 200

    res_pincode = await client.get(
        "/api/v1/officer/complaints?q=570023",
        headers={"Authorization": f"Bearer {roads_token}"},
    )
    assert res_pincode.status_code == 200
    assert res_pincode.json()["total"] == 1
