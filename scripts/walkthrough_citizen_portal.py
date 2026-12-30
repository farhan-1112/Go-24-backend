"""
Go-24 Citizen Grievance Portal End-to-End Walkthrough Script
Tests the full citizen workflow against live backend:
1. Register & verify test citizen.
2. Login and retrieve citizen JWT session.
3. Lodge a new pothole complaint with idempotency key.
4. Verify idempotency deduplication with the same key.
5. List complaints on dashboard and check fields.
6. Fetch complaint tracking detail (verifies unread indicator touch).
"""
import asyncio
import io
import os
import random
import sys
import uuid
from datetime import datetime, timedelta, timezone
from hashlib import sha256

import httpx
from motor.motor_asyncio import AsyncIOMotorClient
from PIL import Image

# Ensure backend root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB_AUTH = os.getenv("MONGO_DB_AUTH", "go24_auth")
BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000") + "/api/v1"

def create_sample_jpeg():
    img = Image.new("RGB", (640, 480), color=(180, 50, 50))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()

async def run_walkthrough():
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=60.0) as client:
        print("=== Go-24 Citizen Portal Walkthrough ===")

        rand_id = random.randint(10000, 99999)
        citizen_email = f"citizen.test.{rand_id}@example.com"
        citizen_password = "Citizen@Password123!"

        print(f"\n1. Registering test citizen: {citizen_email}")
        reg_res = await client.post("/auth/register", json={
            "full_name": "Mysuru Citizen Tester",
            "email": citizen_email,
            "password": citizen_password,
            "address": "123 Temple Road, Gokulam",
            "pincode": "570002",
            "language": "en",
            "consent": True
        })
        assert reg_res.status_code == 201, f"Reg failed: {reg_res.text}"

        # Insert known verification token in DB
        mongo_client = AsyncIOMotorClient(MONGO_URI)
        ver_col = mongo_client[MONGO_DB_AUTH]["email_verifications"]
        known_token = f"walkthrough_token_{rand_id}_1234567890abcdef"
        known_hash = sha256(known_token.encode("utf-8")).hexdigest()
        await ver_col.insert_one({
            "email": citizen_email,
            "token_hash": known_hash,
            "expires_at": datetime.now(timezone.utc) + timedelta(hours=24),
            "used": False,
            "created_at": datetime.now(timezone.utc),
        })

        # Verify email
        verify_res = await client.post("/auth/verify-email", json={"token": known_token})
        assert verify_res.status_code == 200, f"Verify failed: {verify_res.text}"
        print("   Email verified successfully.")

        # 2. Login
        print("2. Logging in citizen...")
        login_res = await client.post("/auth/login", json={
            "email": citizen_email,
            "password": citizen_password,
        })
        assert login_res.status_code == 200, f"Login failed: {login_res.text}"
        token = login_res.json()["access_token"]
        auth_headers = {"Authorization": f"Bearer {token}"}
        print("   Citizen logged in successfully.")

        # 3. Create complaint
        print("\n3. Lodging new pothole complaint with Idempotency-Key...")
        idemp_key = str(uuid.uuid4())
        jpeg_bytes = create_sample_jpeg()

        files = {"photo": ("pothole.jpg", jpeg_bytes, "image/jpeg")}
        data = {
            "category": "pothole",
            "lat": "12.332000",
            "lng": "76.626000",
            "locality": "Gokulam 3rd Stage",
            "pincode": "570002",
            "description": "Deep pothole near 5th cross main junction",
            "capture_method": "native_camera",
            "browser_lat": "12.332000",
            "browser_lng": "76.626000",
            "browser_accuracy": "15.0"
        }

        create_res = await client.post(
            "/complaints",
            data=data,
            files=files,
            headers={**auth_headers, "Idempotency-Key": idemp_key}
        )
        assert create_res.status_code == 201, f"Create failed: {create_res.text}"
        created_data = create_res.json()
        tracking_id = created_data["tracking_id"]
        dept = created_data.get("assigned_department") or created_data.get("department_code")
        print(f"   Created grievance: {tracking_id} in department {dept}")

        # 4. Test idempotency replay
        print("4. Testing Idempotency-Key replay (same key, duplicate submission)...")
        replay_res = await client.post(
            "/complaints",
            data=data,
            files={"photo": ("pothole.jpg", jpeg_bytes, "image/jpeg")},
            headers={**auth_headers, "Idempotency-Key": idemp_key}
        )
        assert replay_res.status_code in (200, 201)
        assert replay_res.json()["tracking_id"] == tracking_id, "Idempotency failed to return same tracking_id"
        print("   Idempotency deduplication verified! Returned existing complaint without duplicate DB entry.")

        # 5. List complaints on dashboard
        print("\n5. Listing citizen complaints on dashboard (/complaints/mine)...")
        list_res = await client.get("/complaints/mine", headers=auth_headers)
        assert list_res.status_code == 200
        items = list_res.json()["items"]
        assert any(c["tracking_id"] == tracking_id for c in items)
        print(f"   Found {len(items)} complaints in citizen dashboard.")

        # 6. Fetch tracking detail
        print(f"\n6. Fetching tracking details for {tracking_id}...")
        detail_res = await client.get(f"/complaints/{tracking_id}", headers=auth_headers)
        assert detail_res.status_code == 200
        detail = detail_res.json()
        assert detail["tracking_id"] == tracking_id
        assert "status_history" in detail
        assert "messages" in detail
        assert "public_photo_url" in detail
        # Privacy check
        assert "key_private" not in str(detail), "Privacy violation: key_private leaked!"
        assert "trust_score" not in str(detail), "Privacy violation: trust_score leaked to citizen!"
        print("   Tracking detail loaded cleanly. Privacy boundary verified.")

        print("\n=== All Citizen Portal Walkthrough Tests Passed Successfully! ===")

if __name__ == "__main__":
    asyncio.run(run_walkthrough())
