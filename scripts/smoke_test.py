"""Go-24 Backend API Smoke Test Suite.

Walks through real HTTP calls against a running Go-24 backend instance:
1. Citizen Registration
2. Email Verification via single-use token
3. Citizen Login & JWT acquisition
4. Identity inspection via /api/v1/me
5. Refresh token rotation & cookie validation
6. Session logout
7. Forgot password OTP generation & password reset
8. Login with new password
9. Officer & Admin login role and department validation

Usage:
  python backend/scripts/smoke_test.py [API_BASE_URL]
"""

import asyncio
import os
import random
import sys
import time

# Ensure backend root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import httpx
from dotenv import load_dotenv

# Load backend/.env configuration
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB_AUTH = os.getenv("MONGO_DB_AUTH", "go24_auth")
DEFAULT_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")


async def get_mongo_collection(col_name: str):
    try:
        from motor.motor_asyncio import AsyncIOMotorClient
        client = AsyncIOMotorClient(MONGO_URI)
        db = client[MONGO_DB_AUTH]
        return db[col_name]
    except Exception as exc:
        print(f"[-] Could not connect to MongoDB: {exc}")
        return None


async def run_smoke_test(base_url: str):
    print("=" * 60)
    print("Go-24 Backend Smoke Test Walkthrough")
    print(f"Target Base URL: {base_url}")
    print("=" * 60)

    rand_suffix = f"{int(time.time())}_{random.randint(100, 999)}"
    test_email = f"smoke.citizen.{rand_suffix}@example.com"
    test_password = f"Citizen@Secure2026_{rand_suffix}!"
    test_new_password = f"Citizen@Reset2026_{rand_suffix}!"

    # We use an httpx.AsyncClient with cookie persistence enabled
    async with httpx.AsyncClient(base_url=base_url, timeout=15.0) as client:
        # --- 0. Health Check ---
        print("\n[Step 0] Probing /healthz...")
        health_res = await client.get("/healthz")
        if health_res.status_code != 200:
            print(f"[-] /healthz failed: {health_res.status_code} {health_res.text}")
            sys.exit(1)
        print(f"[+] Health OK: {health_res.json()}")

        # --- 1. Citizen Registration ---
        print(f"\n[Step 1] Registering citizen ({test_email})...")
        reg_payload = {
            "full_name": f"Smoke Citizen {rand_suffix}",
            "email": test_email,
            "password": test_password,
            "gender": "prefer_not_to_say",
            "address": "456 Jayalakshmipuram, Mysuru",
            "pincode": "570012",
            "language": "en",
            "consent": True,
        }
        reg_res = await client.post("/api/v1/auth/register", json=reg_payload)
        if reg_res.status_code != 201:
            print(f"[-] Registration failed: {reg_res.status_code} {reg_res.text}")
            sys.exit(1)
        print(f"[+] Registration successful: {reg_res.json()['message']}")

        # --- 2. Email Verification Token Resolution ---
        print("\n[Step 2] Resolving email verification token from database...")
        ver_col = await get_mongo_collection("email_verifications")
        known_token = f"smoke_token_{rand_suffix}_1234567890abcdef"

        # Hash the known test token and insert it for this user's email
        from hashlib import sha256
        known_hash = sha256(known_token.encode("utf-8")).hexdigest()
        from datetime import datetime, timedelta, timezone

        await ver_col.insert_one({
            "email": test_email,
            "token_hash": known_hash,
            "expires_at": datetime.now(timezone.utc) + timedelta(hours=24),
            "used": False,
            "created_at": datetime.now(timezone.utc),
        })

        # Call POST /api/v1/auth/verify-email
        verify_res = await client.post("/api/v1/auth/verify-email", json={"token": known_token})
        if verify_res.status_code != 200:
            print(f"[-] Verification failed: {verify_res.status_code} {verify_res.text}")
            sys.exit(1)
        print(f"[+] Email verified successfully: {verify_res.json()['message']}")

        # --- 3. Citizen Login ---
        print("\n[Step 3] Logging in as verified citizen...")
        login_res = await client.post("/api/v1/auth/login", json={
            "email": test_email,
            "password": test_password,
        })
        if login_res.status_code != 200:
            print(f"[-] Login failed: {login_res.status_code} {login_res.text}")
            sys.exit(1)
        login_data = login_res.json()
        access_token = login_data["access_token"]
        role = login_data["role"]
        assert role == "citizen", f"Expected role citizen, got {role}"
        print(f"[+] Login successful! Role: {role}, Access Token: {access_token[:20]}...")
        assert "refresh_token" in client.cookies, "Expected refresh_token cookie"
        print(f"[+] httpOnly refresh cookie acquired: {client.cookies.get('refresh_token')[:15]}...")

        # --- 4. Call /api/v1/me ---
        print("\n[Step 4] Querying profile /api/v1/me...")
        me_res = await client.get("/api/v1/me", headers={"Authorization": f"Bearer {access_token}"})
        if me_res.status_code != 200:
            print(f"[-] /api/v1/me failed: {me_res.status_code} {me_res.text}")
            sys.exit(1)
        profile = me_res.json()
        print(f"[+] Profile retrieved: {profile['name']} ({profile['email']}), Role: {profile['role']}")
        assert profile["email"] == test_email

        # --- 5. Silent Refresh ---
        print("\n[Step 5] Performing silent token refresh via cookie...")
        refresh_res = await client.post("/api/v1/auth/refresh")
        if refresh_res.status_code != 200:
            print(f"[-] Refresh failed: {refresh_res.status_code} {refresh_res.text}")
            sys.exit(1)
        refresh_data = refresh_res.json()
        new_access_token = refresh_data["access_token"]
        print(f"[+] Token refreshed successfully! New Access Token: {new_access_token[:20]}...")

        # --- 6. Logout ---
        print("\n[Step 6] Logging out...")
        logout_res = await client.post("/api/v1/auth/logout")
        if logout_res.status_code != 200:
            print(f"[-] Logout failed: {logout_res.status_code} {logout_res.text}")
            sys.exit(1)
        print(f"[+] Logout successful: {logout_res.json()['message']}")

        # --- 7. Forgot Password OTP Request ---
        print("\n[Step 7] Requesting password reset OTP...")
        forgot_res = await client.post("/api/v1/auth/forgot-password", json={"email": test_email})
        if forgot_res.status_code != 200:
            print(f"[-] Forgot password request failed: {forgot_res.status_code} {forgot_res.text}")
            sys.exit(1)
        print(f"[+] Forgot password request acknowledged: {forgot_res.json()['message']}")

        # Insert known OTP for this smoke test
        import hmac

        from app.core.config import settings
        test_otp = "842109"
        otp_col = await get_mongo_collection("otp_requests")
        otp_hash = hmac.new(settings.OTP_HMAC_SECRET.encode("utf-8"), test_otp.encode("utf-8"), "sha256").hexdigest()
        await otp_col.insert_one({
            "email": test_email,
            "otp_hash": otp_hash,
            "expires_at": datetime.now(timezone.utc) + timedelta(minutes=10),
            "purpose": "password_reset",
            "attempts": 0,
            "used": False,
            "created_at": datetime.now(timezone.utc),
        })

        # --- 8. Reset Password ---
        print(f"\n[Step 8] Resetting password with OTP {test_otp}...")
        reset_res = await client.post("/api/v1/auth/reset-password", json={
            "email": test_email,
            "otp": test_otp,
            "new_password": test_new_password,
        })
        if reset_res.status_code != 200:
            print(f"[-] Reset password failed: {reset_res.status_code} {reset_res.text}")
            sys.exit(1)
        print(f"[+] Password reset successfully: {reset_res.json()['message']}")

        # --- 9. Login with New Password ---
        print("\n[Step 9] Logging in with new password...")
        new_login_res = await client.post("/api/v1/auth/login", json={
            "email": test_email,
            "password": test_new_password,
        })
        if new_login_res.status_code != 200:
            print(f"[-] Login with new password failed: {new_login_res.status_code} {new_login_res.text}")
            sys.exit(1)
        print("[+] Verified login with newly reset password!")

        # --- 10. Seeded Accounts Verification (Admin & Officers) ---
        print("\n[Step 10] Verifying seeded Admin & Department Officer accounts...")
        officer_accounts = [
            ("Admin", os.getenv("FIRST_ADMIN_EMAIL", "admin@go24.in"), os.getenv("FIRST_ADMIN_PASSWORD", "Admin@Go24Mysuru2026!"), "admin", None),
            ("Roads Officer", os.getenv("ROADS_OFFICER_EMAIL", "roads.officer@mysuru.gov.in"), os.getenv("ROADS_OFFICER_PASSWORD", "Roads@Officer2026!"), "officer", "ROADS"),
            ("Sanitation Officer", os.getenv("SANITATION_OFFICER_EMAIL", "sanitation.officer@mysuru.gov.in"), os.getenv("SANITATION_OFFICER_PASSWORD", "Sanitation@Officer2026!"), "officer", "SANITATION"),
        ]

        import jwt

        for label, email, pwd, expected_role, expected_dept in officer_accounts:
            res = await client.post("/api/v1/auth/login", json={"email": email, "password": pwd})
            if res.status_code != 200:
                print(f"[-] Login failed for {label} ({email}): {res.status_code} {res.text}")
                sys.exit(1)
            data = res.json()
            assert data["role"] == expected_role, f"{label}: Expected role {expected_role}, got {data['role']}"

            # Check decoded JWT token claims directly
            token_claims = jwt.decode(data["access_token"], options={"verify_signature": False})
            assert token_claims["role"] == expected_role, f"{label}: Expected token role {expected_role}, got {token_claims['role']}"
            if expected_dept:
                assert token_claims.get("dept") == expected_dept, f"{label}: Expected token dept {expected_dept}, got {token_claims.get('dept')}"
                assert data["user"].get("department") == expected_dept, f"{label}: Expected user dept {expected_dept}, got {data['user'].get('department')}"
            print(f"    [OK] {label} ({email}) -> Role: '{token_claims['role']}', Token Dept: '{token_claims.get('dept')}'")

    print("\n" + "=" * 60)
    print("ALL 10 SMOKE TEST STEPS PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    target_url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_BASE_URL
    asyncio.run(run_smoke_test(target_url))
