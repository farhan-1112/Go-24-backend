from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest

from app.core.config import settings
from app.db.seed import seed_database
from app.repositories.rate_limit_repository import RateLimitRepository
from app.services.rate_limiter import calculate_lockout_seconds


@pytest.fixture(autouse=True)
async def setup_meta(mock_mongo):
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    complaints_db = mock_mongo[settings.MONGO_DB_COMPLAINTS]
    await seed_database(auth_db, complaints_db)


def test_lockout_ladder_calculation():
    assert calculate_lockout_seconds(1) == 0
    assert calculate_lockout_seconds(3) == 0
    assert calculate_lockout_seconds(4) == 60
    assert calculate_lockout_seconds(5) == 60
    assert calculate_lockout_seconds(6) == 300
    assert calculate_lockout_seconds(7) == 300
    assert calculate_lockout_seconds(8) == 1800
    assert calculate_lockout_seconds(10) == 1800


@pytest.mark.asyncio
async def test_progressive_lockout_ladder_integration(client, mock_mongo):
    email = "officer.roads@mysuru.gov.in"
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    rate_repo = RateLimitRepository(auth_db)

    # 1 to 3 failed attempts: returns 401 INVALID_CREDENTIALS
    for i in range(1, 4):
        res = await client.post(
            "/api/v1/auth/login", json={"email": email, "password": "WrongPassword!"}
        )
        assert res.status_code == 401
        assert res.json()["error"]["code"] == "INVALID_CREDENTIALS"

    # 4th failure: triggers 1-minute lockout
    await client.post("/api/v1/auth/login", json={"email": email, "password": "WrongPassword!"})
    # Either 401 (if failure recorded on the 4th call) or immediate 429
    # The 5th attempt is strictly locked
    res_5 = await client.post(
        "/api/v1/auth/login", json={"email": email, "password": "WrongPassword!"}
    )
    assert res_5.status_code == 429
    assert res_5.json()["error"]["code"] == "TOO_MANY_ATTEMPTS"
    assert "Retry-After" in res_5.headers
    retry_after = int(res_5.headers["Retry-After"])
    assert 0 < retry_after <= 60

    # Simulate reaching 6 failures by updating the record directly
    _, _account_key = ("ip:testclient", f"account:{rate_repo.col}")
    # Manually simulate 6th failure locked for 5 minutes
    await auth_db.login_attempts.update_many(
        {},
        {
            "$set": {
                "count": 6,
                "locked_until": datetime.now(timezone.utc) + timedelta(seconds=300),
            }
        },
    )
    res_6 = await client.post(
        "/api/v1/auth/login", json={"email": email, "password": "WrongPassword!"}
    )
    assert res_6.status_code == 429
    retry_6 = int(res_6.headers["Retry-After"])
    assert 60 < retry_6 <= 300

    # Simulate 8 failures: 30 minutes lockout
    await auth_db.login_attempts.update_many(
        {},
        {
            "$set": {
                "count": 8,
                "locked_until": datetime.now(timezone.utc) + timedelta(seconds=1800),
            }
        },
    )
    res_8 = await client.post(
        "/api/v1/auth/login", json={"email": email, "password": "WrongPassword!"}
    )
    assert res_8.status_code == 429
    retry_8 = int(res_8.headers["Retry-After"])
    assert 300 < retry_8 <= 1800


@pytest.mark.asyncio
async def test_captcha_challenge_at_threshold(client, mock_mongo):
    email = settings.FIRST_ADMIN_EMAIL
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]

    from app.core.security import hash_token

    account_key = f"account:{hash_token(email.lower())}"

    # Pre-set account failure count to 3
    await auth_db.login_attempts.insert_one(
        {
            "key": account_key,
            "count": 3,
            "locked_until": None,
            "updated_at": datetime.now(timezone.utc),
        }
    )

    # In production mode (or when captcha verification is mocked to fail)
    with patch(
        "app.services.captcha_service.CaptchaService.verify", new_callable=AsyncMock
    ) as mock_verify:
        mock_verify.return_value = False
        res = await client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": settings.FIRST_ADMIN_PASSWORD, "captcha_token": None},
        )
        assert res.status_code == 400
        assert res.json()["error"]["code"] == "CAPTCHA_REQUIRED"


@pytest.mark.asyncio
async def test_login_success_resets_account_counter(client, mock_mongo):
    email = settings.FIRST_ADMIN_EMAIL
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]

    # 1. Simulate 2 failures
    await client.post("/api/v1/auth/login", json={"email": email, "password": "WrongPassword!"})
    await client.post("/api/v1/auth/login", json={"email": email, "password": "WrongPassword!"})

    # Account record should exist
    acc_record = await auth_db.login_attempts.find_one({"key": {"$regex": "^account:"}})
    assert acc_record is not None
    assert acc_record["count"] == 2

    # 2. Login with correct password
    login_res = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": settings.FIRST_ADMIN_PASSWORD},
    )
    assert login_res.status_code == 200

    # 3. Account counter should be cleared
    acc_record_after = await auth_db.login_attempts.find_one({"key": {"$regex": "^account:"}})
    assert acc_record_after is None
