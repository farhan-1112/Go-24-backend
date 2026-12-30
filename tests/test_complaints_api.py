import re
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from app.core.config import settings
from app.db.seed import seed_database
from app.repositories.citizen_repository import CitizenRepository
from tests.image_fixtures import make_mysuru_jpeg


@pytest.fixture(autouse=True)
async def seed_env(auth_database, complaints_database):
    await seed_database(auth_database, complaints_database)


async def create_verified_citizen(client, email="citizen.test@example.com", name="Test Citizen"):
    citizen_repo = CitizenRepository()
    await citizen_repo.create_citizen(
        full_name=name,
        email=email,
        password_hash="$argon2id$v=19$m=65536,t=3,p=4$fakehash",
        pincode="570001",
        address="123 Kuvempunagar, Mysuru",
        language="en",
        policy_version="1.0",
    )
    # Mark verified
    await citizen_repo.col.update_one(
        {"email": email},
        {"$set": {"email_verified": True}},
    )
    # Login via token generator directly
    from app.core.security import create_access_token

    user = await citizen_repo.get_by_email(email)
    token = create_access_token(subject=str(user["_id"]), role="citizen")
    return str(user["_id"]), token


@pytest.mark.asyncio
async def test_create_complaint_success(client):
    citizen_id, token = await create_verified_citizen(client)
    photo_bytes = make_mysuru_jpeg()

    files = {
        "photo": ("pothole.jpg", photo_bytes, "image/jpeg"),
    }
    data = {
        "category": "pothole",
        "description": "Deep road pothole near junction",
        "lat": "12.2850",
        "lng": "76.6350",
        "browser_lat": "12.2850",
        "browser_lng": "76.6350",
        "browser_accuracy": "15.0",
        "capture_method": "native_camera",
    }

    res = await client.post(
        "/api/v1/complaints",
        data=data,
        files=files,
        headers={"Authorization": f"Bearer {token}"},
    )

    assert res.status_code == 201
    payload = res.json()
    tracking_id = payload["tracking_id"]
    assert re.match(r"^GO24-MYS-[2-9A-HJ-NP-Z]{6}$", tracking_id)
    assert payload["status"] == "submitted"
    assert payload["department"] == "Roads & Potholes (Mysuru)"
    assert payload["trust_band"] in {"high", "medium", "low"}


@pytest.mark.asyncio
async def test_create_complaint_outside_mysuru_fails(client):
    _, token = await create_verified_citizen(client)
    photo_bytes = make_mysuru_jpeg()

    # Lat/Lng for Bengaluru (outside Mysuru)
    data = {
        "category": "pothole",
        "lat": "12.9716",
        "lng": "77.5946",
    }
    files = {"photo": ("pothole.jpg", photo_bytes, "image/jpeg")}

    res = await client.post(
        "/api/v1/complaints",
        data=data,
        files=files,
        headers={"Authorization": f"Bearer {token}"},
    )

    assert res.status_code == 422
    err = res.json()["error"]
    assert err["code"] == "OUTSIDE_SERVICE_AREA"
    assert "Go-24 currently serves Mysuru only" in err["message"]


@pytest.mark.asyncio
async def test_create_complaint_duplicate_image_by_same_citizen(client):
    _, token = await create_verified_citizen(client)
    photo_bytes = make_mysuru_jpeg()

    data = {
        "category": "garbage",
        "lat": "12.2850",
        "lng": "76.6350",
    }

    # First upload succeeds
    res1 = await client.post(
        "/api/v1/complaints",
        data=data,
        files={"photo": ("garbage1.jpg", photo_bytes, "image/jpeg")},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert res1.status_code == 201

    # Second upload with identical bytes by same citizen rejected
    res2 = await client.post(
        "/api/v1/complaints",
        data=data,
        files={"photo": ("garbage2.jpg", photo_bytes, "image/jpeg")},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert res2.status_code == 422
    assert res2.json()["error"]["code"] == "DUPLICATE_IMAGE"


@pytest.mark.asyncio
async def test_daily_complaint_limit(client, complaints_database):
    citizen_id, token = await create_verified_citizen(client)
    photo_bytes = make_mysuru_jpeg()

    # Insert 10 mock complaints for this citizen
    for i in range(10):
        await complaints_database.complaints.insert_one(
            {
                "tracking_id": f"GO24-MYS-TEST{i:02d}",
                "citizen_id": citizen_id,
                "category": "pothole",
                "created_at": datetime.now(timezone.utc),
            }
        )

    # 11th complaint rejected with 429
    res = await client.post(
        "/api/v1/complaints",
        data={"category": "pothole", "lat": "12.2850", "lng": "76.6350"},
        files={"photo": ("pothole.jpg", photo_bytes, "image/jpeg")},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert res.status_code == 429
    assert res.json()["error"]["code"] == "DAILY_LIMIT_REACHED"
    assert "Retry-After" in res.headers


@pytest.mark.asyncio
async def test_idor_citizen_cannot_read_others_complaint(client):
    _, token_a = await create_verified_citizen(client, email="citizen.a@example.com")
    _, token_b = await create_verified_citizen(client, email="citizen.b@example.com")

    # Citizen A creates complaint
    photo_bytes = make_mysuru_jpeg()
    res_a = await client.post(
        "/api/v1/complaints",
        data={"category": "pothole", "lat": "12.2850", "lng": "76.6350"},
        files={"photo": ("photo.jpg", photo_bytes, "image/jpeg")},
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert res_a.status_code == 201
    tracking_id = res_a.json()["tracking_id"]

    # Citizen B attempts to fetch Citizen A's complaint
    res_b = await client.get(
        f"/api/v1/complaints/{tracking_id}",
        headers={"Authorization": f"Bearer {token_b}"},
    )
    # Must return 404 NOT_FOUND to prevent IDOR existence leaks
    assert res_b.status_code == 404
    assert res_b.json()["error"]["code"] == "NOT_FOUND"

    # Citizen A fetches own complaint -> 200 OK
    res_own = await client.get(
        f"/api/v1/complaints/{tracking_id}",
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert res_own.status_code == 200
    data = res_own.json()
    assert data["tracking_id"] == tracking_id
    assert "public_photo_url" in data
    # Confirm raw original file key or private storage paths are NOT exposed
    assert "key_original" not in data
    assert "private" not in str(data.get("public_photo_url"))


@pytest.mark.asyncio
async def test_role_and_auth_security(client):
    # Unauthenticated create -> 401
    res_unauth = await client.post(
        "/api/v1/complaints",
        data={"category": "pothole", "lat": "12.2850", "lng": "76.6350"},
    )
    assert res_unauth.status_code == 401

    # Officer login -> gets officer token
    officer_login = await client.post(
        "/api/v1/auth/login",
        json={"email": settings.ROADS_OFFICER_EMAIL, "password": settings.ROADS_OFFICER_PASSWORD},
    )
    assert officer_login.status_code == 200
    officer_token = officer_login.json()["access_token"]

    # Officer cannot create complaints -> 403
    photo_bytes = make_mysuru_jpeg()
    res_officer = await client.post(
        "/api/v1/complaints",
        data={"category": "pothole", "lat": "12.2850", "lng": "76.6350"},
        files={"photo": ("photo.jpg", photo_bytes, "image/jpeg")},
        headers={"Authorization": f"Bearer {officer_token}"},
    )
    assert res_officer.status_code == 403
    assert res_officer.json()["error"]["code"] == "FORBIDDEN"


@pytest.mark.asyncio
async def test_failing_geocoder_and_email_never_blocks_complaint(client):
    _, token = await create_verified_citizen(client)
    photo_bytes = make_mysuru_jpeg()

    # Simulate geocoder and email network exceptions
    with patch("app.services.place_service.PlaceService.reverse_geocode", side_effect=Exception("Local Lookup Error")):
        with patch("app.services.email_service.EmailService.send_email", side_effect=Exception("Brevo API Network Down")):
            res = await client.post(
                "/api/v1/complaints",
                data={"category": "garbage", "lat": "12.2850", "lng": "76.6350"},
                files={"photo": ("garbage.jpg", photo_bytes, "image/jpeg")},
                headers={"Authorization": f"Bearer {token}"},
            )
            # Must succeed despite external failures
            assert res.status_code == 201
            assert "tracking_id" in res.json()


@pytest.mark.asyncio
async def test_meta_service_area_endpoint(client):
    res = await client.get("/api/v1/meta/service-area")
    assert res.status_code == 200
    data = res.json()
    assert data["code"] == "mysuru"
    assert "center" in data
    assert "bounds" in data
    assert "pincodes" in data
    assert len(data["pincodes"]) >= 30


@pytest.mark.asyncio
async def test_citizen_list_complaints(client):
    _, token = await create_verified_citizen(client)
    photo_bytes = make_mysuru_jpeg()

    # Create one complaint
    await client.post(
        "/api/v1/complaints",
        data={"category": "pothole", "lat": "12.2850", "lng": "76.6350"},
        files={"photo": ("photo.jpg", photo_bytes, "image/jpeg")},
        headers={"Authorization": f"Bearer {token}"},
    )

    res = await client.get(
        "/api/v1/complaints/mine",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total"] >= 1
    assert len(data["items"]) >= 1
    assert data["items"][0]["category"] == "pothole"


@pytest.mark.asyncio
async def test_idempotency_key_prevents_duplicate_complaint(client):
    _, token = await create_verified_citizen(client, email="idempotent.citizen@example.com")
    photo_bytes = make_mysuru_jpeg()
    headers = {
        "Authorization": f"Bearer {token}",
        "Idempotency-Key": "test-idempotency-key-001",
    }
    payload = {"category": "pothole", "lat": "12.2850", "lng": "76.6350"}

    # First submission
    res1 = await client.post(
        "/api/v1/complaints",
        data=payload,
        files={"photo": ("photo.jpg", photo_bytes, "image/jpeg")},
        headers=headers,
    )
    assert res1.status_code == 201
    tid1 = res1.json()["tracking_id"]

    # Re-submission with identical Idempotency-Key
    res2 = await client.post(
        "/api/v1/complaints",
        data=payload,
        files={"photo": ("photo.jpg", photo_bytes, "image/jpeg")},
        headers=headers,
    )
    assert res2.status_code == 201
    tid2 = res2.json()["tracking_id"]
    assert tid1 == tid2, "Idempotency key must return the existing tracking ID"

    # Confirm only 1 complaint exists in database
    list_res = await client.get("/api/v1/complaints/mine", headers=headers)
    assert list_res.json()["total"] == 1


@pytest.mark.asyncio
async def test_citizen_feedback_lifecycle(client, complaints_database):
    citizen_id, token = await create_verified_citizen(client, email="feedback.citizen@example.com")
    photo_bytes = make_mysuru_jpeg()
    headers = {"Authorization": f"Bearer {token}"}

    create_res = await client.post(
        "/api/v1/complaints",
        data={"category": "pothole", "lat": "12.2850", "lng": "76.6350"},
        files={"photo": ("photo.jpg", photo_bytes, "image/jpeg")},
        headers=headers,
    )
    tracking_id = create_res.json()["tracking_id"]

    # Attempt feedback before resolution -> 409
    bad_fb = await client.post(
        f"/api/v1/complaints/{tracking_id}/feedback",
        json={"rating": 5, "comment": "Premature review"},
        headers=headers,
    )
    assert bad_fb.status_code == 409
    assert bad_fb.json()["error"]["code"] == "INVALID_TRANSITION"

    # Move complaint to resolved
    await complaints_database.complaints.update_one(
        {"tracking_id": tracking_id},
        {"$set": {"status": "resolved"}},
    )

    # Submit feedback successfully
    fb_res = await client.post(
        f"/api/v1/complaints/{tracking_id}/feedback",
        json={"rating": 5, "comment": "Pothole filled and road smoothed nicely."},
        headers=headers,
    )
    assert fb_res.status_code == 200
    fb_data = fb_res.json()
    assert fb_data["status"] == "closed"
    assert fb_data["feedback"]["rating"] == 5

    # Second attempt to submit feedback -> 409
    dup_fb = await client.post(
        f"/api/v1/complaints/{tracking_id}/feedback",
        json={"rating": 4, "comment": "Duplicate review"},
        headers=headers,
    )
    assert dup_fb.status_code == 409


@pytest.mark.asyncio
async def test_citizen_reopen_lifecycle(client, complaints_database):
    citizen_id, token = await create_verified_citizen(client, email="reopen.citizen@example.com")
    photo_bytes = make_mysuru_jpeg()
    headers = {"Authorization": f"Bearer {token}"}

    create_res = await client.post(
        "/api/v1/complaints",
        data={"category": "pothole", "lat": "12.2850", "lng": "76.6350"},
        files={"photo": ("photo.jpg", photo_bytes, "image/jpeg")},
        headers=headers,
    )
    tracking_id = create_res.json()["tracking_id"]

    # Attempt reopen before resolution -> 409
    bad_reopen = await client.post(
        f"/api/v1/complaints/{tracking_id}/reopen",
        json={"reason": "Cannot reopen a newly submitted issue"},
        headers=headers,
    )
    assert bad_reopen.status_code == 409

    # Reopen with too short reason -> 422
    await complaints_database.complaints.update_one(
        {"tracking_id": tracking_id},
        {"$set": {"status": "resolved"}},
    )
    short_res = await client.post(
        f"/api/v1/complaints/{tracking_id}/reopen",
        json={"reason": "Short"},
        headers=headers,
    )
    assert short_res.status_code == 422

    # Successful reopen
    valid_reopen = await client.post(
        f"/api/v1/complaints/{tracking_id}/reopen",
        json={"reason": "Pothole was only partially patched and collapsed again after morning rain."},
        headers=headers,
    )
    assert valid_reopen.status_code == 200
    assert valid_reopen.json()["status"] == "reopened"

    # Confirm status in DB
    doc = await complaints_database.complaints.find_one({"tracking_id": tracking_id})
    assert doc["status"] == "reopened"
    assert any(h["to"] == "reopened" for h in doc["status_history"])


@pytest.mark.asyncio
async def test_non_owner_cannot_feedback_or_reopen(client, complaints_database):
    _, token_owner = await create_verified_citizen(client, email="owner@example.com")
    _, token_intruder = await create_verified_citizen(client, email="intruder@example.com")
    photo_bytes = make_mysuru_jpeg()

    create_res = await client.post(
        "/api/v1/complaints",
        data={"category": "pothole", "lat": "12.2850", "lng": "76.6350"},
        files={"photo": ("photo.jpg", photo_bytes, "image/jpeg")},
        headers={"Authorization": f"Bearer {token_owner}"},
    )
    tracking_id = create_res.json()["tracking_id"]
    await complaints_database.complaints.update_one(
        {"tracking_id": tracking_id},
        {"$set": {"status": "resolved"}},
    )

    # Intruder tries feedback
    res_fb = await client.post(
        f"/api/v1/complaints/{tracking_id}/feedback",
        json={"rating": 1, "comment": "Malicious review"},
        headers={"Authorization": f"Bearer {token_intruder}"},
    )
    assert res_fb.status_code == 404

    # Intruder tries reopen
    res_ro = await client.post(
        f"/api/v1/complaints/{tracking_id}/reopen",
        json={"reason": "Intruder attempting to disrupt workflow status"},
        headers={"Authorization": f"Bearer {token_intruder}"},
    )
    assert res_ro.status_code == 404


@pytest.mark.asyncio
async def test_unread_update_lifecycle(client, complaints_database):
    citizen_id, token = await create_verified_citizen(client, email="unread.citizen@example.com")
    photo_bytes = make_mysuru_jpeg()
    headers = {"Authorization": f"Bearer {token}"}

    create_res = await client.post(
        "/api/v1/complaints",
        data={"category": "pothole", "lat": "12.2850", "lng": "76.6350"},
        files={"photo": ("photo.jpg", photo_bytes, "image/jpeg")},
        headers=headers,
    )
    tracking_id = create_res.json()["tracking_id"]

    # Initial list -> has_unread_update should be False
    l1 = await client.get("/api/v1/complaints/mine", headers=headers)
    assert l1.json()["items"][0]["has_unread_update"] is False

    # Simulate officer updating status after initial creation
    officer_action_time = datetime.now(timezone.utc)
    # Set initial viewed time in past so the officer update is definitely newer
    await complaints_database.complaints.update_one(
        {"tracking_id": tracking_id},
        {
            "$set": {
                "status": "in_progress",
                "updated_at": officer_action_time,
                "citizen_last_viewed_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
            },
            "$push": {
                "status_history": {
                    "from": "submitted",
                    "to": "in_progress",
                    "by": "officer_123",
                    "role": "officer",
                    "note": "Work crew dispatched",
                    "at": officer_action_time,
                }
            },
        },
    )

    # Now list -> has_unread_update should be True
    l2 = await client.get("/api/v1/complaints/mine", headers=headers)
    assert l2.json()["items"][0]["has_unread_update"] is True

    # Citizen visits detail page -> touches citizen_last_viewed_at to now (>= officer_action_time)
    detail_res = await client.get(f"/api/v1/complaints/{tracking_id}", headers=headers)
    assert detail_res.status_code == 200

    # List again -> has_unread_update should now be False
    l3 = await client.get("/api/v1/complaints/mine", headers=headers)
    assert l3.json()["items"][0]["has_unread_update"] is False
