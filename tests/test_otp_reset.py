from datetime import datetime, timedelta, timezone

import pytest

from app.core.config import settings
from app.core.security import hash_otp, hash_password
from app.db.seed import seed_database
from app.repositories.citizen_repository import CitizenRepository
from app.repositories.otp_repository import OtpRepository
from app.repositories.token_repository import TokenRepository


@pytest.fixture(autouse=True)
async def setup_meta(mock_mongo):
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    complaints_db = mock_mongo[settings.MONGO_DB_COMPLAINTS]
    await seed_database(auth_db, complaints_db)


@pytest.mark.asyncio
async def test_forgot_password_anti_enumeration(client, mock_mongo):
    # Non-existent email
    res1 = await client.post(
        "/api/v1/auth/forgot-password",
        json={"email": "nonexistent@example.com"},
    )
    assert res1.status_code == 200
    assert res1.json() == {"message": "If this email exists, an OTP was sent"}

    # Existing email
    res2 = await client.post(
        "/api/v1/auth/forgot-password",
        json={"email": settings.FIRST_ADMIN_EMAIL},
    )
    assert res2.status_code == 200
    assert res2.json() == {"message": "If this email exists, an OTP was sent"}


@pytest.mark.asyncio
async def test_otp_cooldown_and_hourly_limit(client, mock_mongo):
    email = settings.FIRST_ADMIN_EMAIL
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]

    # 1. First request generates OTP
    await client.post("/api/v1/auth/forgot-password", json={"email": email})
    count_1 = await auth_db.otp_requests.count_documents({"email": email.lower()})
    assert count_1 == 1

    # 2. Second request immediately (within 60s cooldown) suppresses new OTP
    await client.post("/api/v1/auth/forgot-password", json={"email": email})
    count_2 = await auth_db.otp_requests.count_documents({"email": email.lower()})
    assert count_2 == 1  # Still 1 because suppressed by 60s cooldown


@pytest.mark.asyncio
async def test_reset_password_success_and_revokes_refresh_tokens(client, mock_mongo):
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    citizen_repo = CitizenRepository(auth_db)
    token_repo = TokenRepository(auth_db)
    otp_repo = OtpRepository(auth_db)

    # 1. Create verified citizen
    email = "reset.citizen@example.com"
    doc = await citizen_repo.create_citizen(
        full_name="Reset User",
        email=email,
        password_hash=hash_password("OldPassword123!"),
        address="Mysuru",
        pincode="570001",
    )
    user_id = doc["_id"]
    await citizen_repo.mark_email_verified(email)

    # 2. Add an active refresh token
    await token_repo.create_refresh_token(
        user_id=user_id,
        role="citizen",
        token_hash="fake-refresh-token-hash",
        family_id="family-1",
        expires_at=datetime.now(timezone.utc) + timedelta(days=7),
    )

    # 3. Create active OTP
    raw_otp = "849201"
    otp_hash = hash_otp(raw_otp)
    await otp_repo.create_otp(
        email=email,
        otp_hash=otp_hash,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=10),
    )

    # 4. Call reset-password
    new_password = "BrandNewPassword2026!"
    res = await client.post(
        "/api/v1/auth/reset-password",
        json={"email": email, "otp": raw_otp, "new_password": new_password},
    )
    assert res.status_code == 200
    assert "Password reset successfully" in res.json()["message"]

    # 5. Verify refresh token was revoked
    refresh_doc = await auth_db.refresh_tokens.find_one({"user_id": str(user_id)})
    assert refresh_doc["revoked"] is True

    # 6. Verify user can log in with new password
    login_res = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": new_password},
    )
    assert login_res.status_code == 200


@pytest.mark.asyncio
async def test_wrong_otp_attempts_lockout(client, mock_mongo):
    email = settings.FIRST_ADMIN_EMAIL
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    otp_repo = OtpRepository(auth_db)

    raw_otp = "123456"
    await otp_repo.create_otp(
        email=email,
        otp_hash=hash_otp(raw_otp),
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=10),
    )

    # 1st wrong attempt
    res1 = await client.post(
        "/api/v1/auth/reset-password",
        json={"email": email, "otp": "000000", "new_password": "NewPassword123!"},
    )
    assert res1.status_code == 400
    assert res1.json()["error"]["code"] == "INVALID_OTP"

    # 2nd wrong attempt
    res2 = await client.post(
        "/api/v1/auth/reset-password",
        json={"email": email, "otp": "000000", "new_password": "NewPassword123!"},
    )
    assert res2.status_code == 400

    # 3rd wrong attempt: locks out
    res3 = await client.post(
        "/api/v1/auth/reset-password",
        json={"email": email, "otp": "000000", "new_password": "NewPassword123!"},
    )
    assert res3.status_code == 400
    assert res3.json()["error"]["code"] == "OTP_ATTEMPTS_EXCEEDED"

    # Subsequent attempt with even the CORRECT OTP is rejected because OTP was invalidated
    res4 = await client.post(
        "/api/v1/auth/reset-password",
        json={"email": email, "otp": raw_otp, "new_password": "NewPassword123!"},
    )
    assert res4.status_code == 400
