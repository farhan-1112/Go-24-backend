from urllib.parse import parse_qs, urlparse

import pytest

from app.core.config import settings
from app.db.mongo import get_complaints_db
from app.db.seed import seed_database
from app.services.storage.mongo import MongoStorageService
from app.services.storage.signing import build_signed_media_url, verify_media_signature
from tests.image_fixtures import make_mysuru_jpeg


@pytest.fixture(autouse=True)
async def _seed_db(auth_database, complaints_database):
    await seed_database(auth_database, complaints_database)


@pytest.mark.asyncio
async def test_mongo_storage_saves_reads_and_signs_public_keys(mock_mongo):
    storage = MongoStorageService()
    payload = make_mysuru_jpeg()

    public_key = await storage.save_file(payload, "public", "jpg")
    private_key = await storage.save_file(payload, "private", "jpg")

    assert public_key.startswith("public/")
    assert private_key.startswith("private/")
    assert await storage.get_file(public_key) == payload
    assert await storage.get_file(private_key) == payload

    db = get_complaints_db()
    stored_pub = await db.media_files.find_one({"key": public_key})
    assert stored_pub is not None
    assert stored_pub["area"] == "public"
    assert stored_pub["mime_type"] == "image/jpeg"
    assert bytes(stored_pub["data"]) == payload

    signed_url = storage.get_url(public_key)
    assert signed_url.startswith(f"/api/v1/complaints/media/{public_key}?")
    parsed = urlparse(signed_url)
    params = parse_qs(parsed.query)
    assert verify_media_signature(public_key, int(params["exp"][0]), params["sig"][0])

    with pytest.raises(ValueError):
        storage.get_url(private_key)


@pytest.mark.asyncio
async def test_mongo_storage_legacy_disk_fallback_backfills_mongo(mock_mongo, tmp_path):
    legacy_rel = "public/2026/12/legacytestimage.jpg"
    legacy_file = tmp_path / legacy_rel
    legacy_file.parent.mkdir(parents=True, exist_ok=True)
    payload = b"legacy-disk-jpeg-bytes"
    legacy_file.write_bytes(payload)

    storage = MongoStorageService(fallback_local_dir=str(tmp_path))
    assert await storage.get_file(legacy_rel) == payload

    db = get_complaints_db()
    backfilled = await db.media_files.find_one({"key": legacy_rel})
    assert backfilled is not None
    assert bytes(backfilled["data"]) == payload


@pytest.mark.asyncio
async def test_complaint_and_officer_photos_stored_in_mongo_and_served_via_signed_url(
    client, auth_database, complaints_database
):
    await client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Photo Test Citizen",
            "email": "phototest@example.com",
            "password": "Password123!",
            "address": "Vijayanagar, Mysuru",
            "pincode": "570017",
            "language": "en",
            "consent": True,
        },
    )
    await auth_database.citizens.update_one(
        {"email": "phototest@example.com"},
        {"$set": {"status": "active", "email_verified": True}},
    )
    cit_login = await client.post(
        "/api/v1/auth/login",
        json={"email": "phototest@example.com", "password": "Password123!"},
    )
    cit_token = cit_login.json()["access_token"]

    photo_bytes = make_mysuru_jpeg()
    create_res = await client.post(
        "/api/v1/complaints",
        data={
            "category": "pothole",
            "description": "Deep crater on main junction",
            "lat": "12.2850",
            "lng": "76.6350",
            "locality": "Krishnamurthypuram",
            "pincode": "570004",
        },
        files={"photo": ("defect.jpg", photo_bytes, "image/jpeg")},
        headers={"Authorization": f"Bearer {cit_token}"},
    )
    assert create_res.status_code == 201
    tracking_id = create_res.json()["tracking_id"]

    # Confirm both raw private and sanitized public images are persisted in MongoDB media_files
    complaint_doc = await complaints_database.complaints.find_one({"tracking_id": tracking_id})
    ev = complaint_doc["evidence"][0]
    pub_key = ev["key_public"]
    priv_key = ev["key_original"]
    assert await complaints_database.media_files.find_one({"key": pub_key}) is not None
    assert await complaints_database.media_files.find_one({"key": priv_key}) is not None

    # Citizen tracking detail URL loads directly (like <img> or new tab without Bearer header)
    cit_detail = await client.get(
        f"/api/v1/complaints/{tracking_id}",
        headers={"Authorization": f"Bearer {cit_token}"},
    )
    assert cit_detail.status_code == 200
    public_photo_url = cit_detail.json()["public_photo_url"]

    img_res = await client.get(public_photo_url)
    assert img_res.status_code == 200
    assert img_res.headers["content-type"].startswith("image/jpeg")
    assert len(img_res.content) > 1000

    # Officer portal views both original photo and uploaded resolution after-photo
    off_login = await client.post(
        "/api/v1/auth/login",
        json={"email": settings.ROADS_OFFICER_EMAIL, "password": settings.ROADS_OFFICER_PASSWORD},
    )
    assert off_login.status_code == 200
    off_token = off_login.json()["access_token"]

    off_detail = await client.get(
        f"/api/v1/officer/complaints/{tracking_id}",
        headers={"Authorization": f"Bearer {off_token}"},
    )
    assert off_detail.status_code == 200
    off_evidence_url = off_detail.json()["evidence"]["public_url"]
    assert off_evidence_url == public_photo_url
    assert (await client.get(off_evidence_url)).status_code == 200

    after_res = await client.post(
        f"/api/v1/officer/complaints/{tracking_id}/after-photo",
        files={"photo": ("resolved.jpg", photo_bytes, "image/jpeg")},
        headers={"Authorization": f"Bearer {off_token}"},
    )
    assert after_res.status_code == 201
    after_url = after_res.json()["after_photo_url"]
    assert (await client.get(after_url)).status_code == 200

    # Security checks on /media endpoint:
    # 1. Unsigned direct request -> 401 UNAUTHORIZED
    unauth_res = await client.get(f"/api/v1/complaints/media/{pub_key}")
    assert unauth_res.status_code == 401
    assert unauth_res.json()["error"]["code"] == "UNAUTHORIZED"

    # 2. Tampered signature -> 401 UNAUTHORIZED
    tampered_res = await client.get(f"/api/v1/complaints/media/{pub_key}?exp=9999999999&sig=deadbeef")
    assert tampered_res.status_code == 401

    # 3. Expired signature -> 401 UNAUTHORIZED
    expired_res = await client.get(
        f"/api/v1/complaints/media/{pub_key}?exp=1&sig=deadbeef"
    )
    assert expired_res.status_code == 401

    # 4. Private key access blocked even with valid user token -> 403 FORBIDDEN
    priv_res = await client.get(
        f"/api/v1/complaints/media/{priv_key}",
        headers={"Authorization": f"Bearer {off_token}"},
    )
    assert priv_res.status_code == 403

    # 5. Unsigned URL still works when Bearer Authorization header is supplied
    bearer_res = await client.get(
        f"/api/v1/complaints/media/{pub_key}",
        headers={"Authorization": f"Bearer {off_token}"},
    )
    assert bearer_res.status_code == 200
    assert build_signed_media_url(pub_key).startswith("/api/v1/complaints/media/public/")
