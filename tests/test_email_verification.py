from datetime import datetime, timedelta, timezone

import pytest

from app.core.config import settings
from app.core.security import hash_token
from app.db.seed import seed_database
from app.repositories.citizen_repository import CitizenRepository
from app.repositories.token_repository import TokenRepository


@pytest.fixture(autouse=True)
async def setup_meta(mock_mongo):
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    complaints_db = mock_mongo[settings.MONGO_DB_COMPLAINTS]
    await seed_database(auth_db, complaints_db)


@pytest.mark.asyncio
async def test_email_verification_success(client, mock_mongo):
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    citizen_repo = CitizenRepository(auth_db)
    token_repo = TokenRepository(auth_db)

    # 1. Create unverified citizen
    email = "citizen.test@example.com"
    await citizen_repo.create_citizen(
        full_name="Test Citizen",
        email=email,
        password_hash="fakehash",
        address="KRS Road, Mysuru",
        pincode="570002",
    )

    # 2. Create verification token
    raw_token = "secure-random-email-verification-token-32bytes"
    token_hash = hash_token(raw_token)
    expires_at = datetime.now(timezone.utc) + timedelta(hours=24)
    await token_repo.create_email_verification(email, token_hash, expires_at)

    # 3. Call verify-email
    response = await client.post("/api/v1/auth/verify-email", json={"token": raw_token})
    assert response.status_code == 200
    assert response.json() == {"message": "Email verified successfully"}

    # 4. Verify citizen state in database
    citizen = await citizen_repo.get_by_email(email)
    assert citizen["email_verified"] is True

    # 5. Verify token marked as used
    token_doc = await token_repo.get_email_verification(token_hash)
    assert token_doc["used"] is True


@pytest.mark.asyncio
async def test_email_verification_already_used(client, mock_mongo):
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    token_repo = TokenRepository(auth_db)

    raw_token = "already-used-verification-token-32bytes"
    token_hash = hash_token(raw_token)
    await token_repo.create_email_verification(
        email="used@example.com",
        token_hash=token_hash,
        expires_at=datetime.now(timezone.utc) + timedelta(hours=24),
    )
    await token_repo.mark_email_verification_used(token_hash)

    response = await client.post("/api/v1/auth/verify-email", json={"token": raw_token})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_TOKEN"


@pytest.mark.asyncio
async def test_email_verification_expired(client, mock_mongo):
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    token_repo = TokenRepository(auth_db)

    raw_token = "expired-verification-token-32bytes"
    token_hash = hash_token(raw_token)
    # Expired 1 hour ago
    await token_repo.create_email_verification(
        email="expired@example.com",
        token_hash=token_hash,
        expires_at=datetime.now(timezone.utc) - timedelta(hours=1),
    )

    response = await client.post("/api/v1/auth/verify-email", json={"token": raw_token})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_TOKEN"


@pytest.mark.asyncio
async def test_email_verification_invalid_token(client):
    response = await client.post(
        "/api/v1/auth/verify-email",
        json={"token": "non-existent-token-that-is-long-enough"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_TOKEN"
