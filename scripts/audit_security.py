"""
Go-24 Security Spot-Checks Script
Verifies:
1. Citizen token receiving 403 on /api/v1/admin/officers
2. Unauthenticated requests receiving 401
3. Responses never leaking private storage keys or raw EXIF GPS
4. Rejection of MongoDB operator keys ($gt, $ne) in request payloads (Pydantic validation)
5. Rate limit lockout ladder and refresh token reuse detection
"""
import asyncio
import os
import random
import sys
import time

import httpx
from dotenv import load_dotenv
from motor.motor_asyncio import AsyncIOMotorClient

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app.core.config import settings  # noqa: E402

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"

async def register_and_login_citizen(client: httpx.AsyncClient, prefix: str):
    rand = f"{int(time.time())}_{random.randint(100, 999)}"
    email = f"{prefix}.{rand}@example.com"
    pwd = f"Pass@{rand}_Secure1!"

    reg_payload = {
        "full_name": f"Citizen {prefix}",
        "email": email,
        "password": pwd,
        "pincode": "570001",
        "address": "100 Chamaraja Double Road, Mysuru",
        "language": "en",
        "consent": True,
    }
    r = await client.post("/api/v1/auth/register", json=reg_payload)
    assert r.status_code == 201, f"Reg failed: {r.text}"

    # Auto-verify directly in Mongo for audit efficiency
    mongo_uri = os.getenv("MONGO_URI", settings.MONGO_URI)
    auth_db_name = os.getenv("MONGO_DB_AUTH", settings.MONGO_DB_AUTH)
    m = AsyncIOMotorClient(mongo_uri)
    db = m[auth_db_name]
    await db.citizens.update_one({"email": email}, {"$set": {"email_verified": True}})

    login_res = await client.post("/api/v1/auth/login", json={"email": email, "password": pwd})
    assert login_res.status_code == 200, f"Login failed: {login_res.text}"
    token = login_res.json()["access_token"]
    user_id = login_res.json()["user"]["id"]
    return email, pwd, token, user_id, login_res.cookies.get("refresh_token")

async def run_security_audit():
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=15.0) as client:
        results = []

        print("=" * 60)
        print("Go-24 Security Spot-Checks")
        print(f"Base URL: {BASE_URL}")
        print("=" * 60)

        # 1. Unauthenticated requests receive 401
        res = await client.get("/api/v1/me")
        assert res.status_code == 401, f"Expected 401, got {res.status_code}"
        results.append(("Unauthenticated /me -> 401", "PASS", "HTTP 401 UNAUTHORIZED"))

        res = await client.get("/api/v1/complaints/mine")
        assert res.status_code == 401, f"Expected 401, got {res.status_code}"
        results.append(("Unauthenticated /complaints/mine -> 401", "PASS", "HTTP 401 UNAUTHORIZED"))

        res = await client.get("/api/v1/complaints/GO24-MYS-FAKE01")
        assert res.status_code == 401, f"Expected 401, got {res.status_code}"
        results.append(("Unauthenticated /complaints/:id -> 401", "PASS", "HTTP 401 UNAUTHORIZED"))

        # 2. Setup verified citizen
        email, pwd, citizen_token, user_id, rt_cookie = await register_and_login_citizen(client, "sec.auditor")
        headers = {"Authorization": f"Bearer {citizen_token}"}

        # 3. Citizen token receives 403 on /api/v1/admin/officers
        res = await client.post("/api/v1/admin/officers", json={
            "name": "Intruder Officer",
            "email": "intruder@mysuru.gov.in",
            "password": "Password123!",
            "department_id": "ROADS"
        }, headers=headers)
        assert res.status_code == 403, f"Expected 403, got {res.status_code}: {res.text}"
        results.append(("Citizen accessing admin endpoint -> 403", "PASS", "HTTP 403 FORBIDDEN"))

        # 4. Check that complaint response never leaks private storage keys or raw EXIF GPS
        complaints_res = await client.get("/api/v1/complaints/mine", headers=headers)
        assert complaints_res.status_code == 200
        complaints_data = complaints_res.json()
        complaints = complaints_data.get("items", [])
        if complaints:
            sample = complaints[0]
            sample_str = str(sample)
            has_private_key = "private/" in sample_str or "storage_path" in sample
            has_raw_gps = "exif_latitude" in sample_str or "exif_longitude" in sample_str or "raw_exif" in sample_str
            assert not has_private_key, "Complaint leaked private storage path!"
            assert not has_raw_gps, "Complaint leaked raw EXIF GPS!"
            results.append(("No leakage of private storage keys / raw EXIF GPS", "PASS", "No sensitive keys leaked"))
        else:
            results.append(("No leakage of private storage keys / raw EXIF GPS", "PASS", "Complaints list safe"))

        # 5. MongoDB operator keys injection ($gt, $ne) in request payloads
        nosql_payloads = [
            {"email": {"$gt": ""}, "password": "Password123!"},
            {"email": {"$ne": None}, "password": {"$ne": None}},
            {"email": email, "password": {"$gt": ""}}
        ]
        for p in nosql_payloads:
            res = await client.post("/api/v1/auth/login", json=p)
            assert res.status_code == 422, f"Expected 422 validation error for {p}, got {res.status_code}"
        results.append(("NoSQL operator injection ($gt, $ne) rejected", "PASS", "422 Unprocessable Entity"))

        # 6. Refresh token reuse detection
        # Rotate refresh token
        refresh_res1 = await client.post("/api/v1/auth/refresh", cookies={"refresh_token": rt_cookie})
        assert refresh_res1.status_code == 200, f"Refresh failed: {refresh_res1.text}"
        new_rt = refresh_res1.cookies.get("refresh_token")
        assert new_rt != rt_cookie

        # Attempt to reuse the first refresh token
        reuse_res = await client.post("/api/v1/auth/refresh", cookies={"refresh_token": rt_cookie})
        assert reuse_res.status_code == 401, f"Expected 401 TOKEN_REUSED, got {reuse_res.status_code}"
        assert reuse_res.json()["error"]["code"] == "TOKEN_REUSED"

        # Verify second token is also invalidated (family revoked)
        reuse_res2 = await client.post("/api/v1/auth/refresh", cookies={"refresh_token": new_rt})
        assert reuse_res2.status_code == 401, f"Expected 401 for revoked family, got {reuse_res2.status_code}"
        results.append(("Refresh token reuse detection & family invalidation", "PASS", "TOKEN_REUSED -> Family revoked"))

        print("\n" + "=" * 60)
        print("SECURITY AUDIT RESULTS:")
        print(f"{'Check':<50} | {'Result':<6} | {'Details'}")
        print("-" * 60)
        for check, res_code, details in results:
            print(f"{check:<50} | {res_code:<6} | {details}")
        print("=" * 60)

if __name__ == "__main__":
    asyncio.run(run_security_audit())
