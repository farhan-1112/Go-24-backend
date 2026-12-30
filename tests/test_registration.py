import pytest

from app.core.config import settings
from app.core.security import verify_password
from app.db.seed import seed_database
from app.repositories.citizen_repository import CitizenRepository


@pytest.fixture(autouse=True)
async def setup_meta(mock_mongo):
    """Seed departments and service area for registration tests."""
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    complaints_db = mock_mongo[settings.MONGO_DB_COMPLAINTS]
    await seed_database(auth_db, complaints_db)


@pytest.mark.asyncio
async def test_register_citizen_success(client, mock_mongo):
    payload = {
        "full_name": "Asha K",
        "email": "asha.k@example.com",
        "password": "Password@Go24!",
        "gender": "female",
        "address": "123, 4th Cross, Udayagiri",
        "pincode": "570019",
        "language": "kn",
        "consent": True,
    }

    response = await client.post("/api/v1/auth/register", json=payload)
    assert response.status_code == 201
    assert response.json() == {"message": "Verification email sent"}

    # Verify citizen in database
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    citizen_repo = CitizenRepository(auth_db)
    citizen = await citizen_repo.get_by_email("asha.k@example.com")
    assert citizen is not None
    assert citizen["full_name"] == "Asha K"
    assert citizen["email_verified"] is False
    assert citizen["city"] == "Mysuru"
    assert citizen["language"] == "kn"
    assert citizen["consent"]["accepted"] is True
    assert citizen["consent"]["policy_version"] == "1.0"
    assert verify_password(citizen["password_hash"], "Password@Go24!")

    # Verify verification token stored hashed
    token_doc = await auth_db.email_verifications.find_one({"email": "asha.k@example.com"})
    assert token_doc is not None
    assert token_doc["used"] is False


@pytest.mark.asyncio
async def test_register_rejects_pincode_outside_service_area(client):
    payload = {
        "full_name": "Bengaluru Resident",
        "email": "blr@example.com",
        "password": "Password@Go24!",
        "address": "MG Road, Bengaluru",
        "pincode": "560001",  # Outside Mysuru
        "language": "en",
        "consent": True,
    }

    response = await client.post("/api/v1/auth/register", json=payload)
    assert response.status_code == 422
    data = response.json()
    assert data["error"]["code"] == "OUTSIDE_SERVICE_AREA"
    assert "Go-24 currently serves Mysuru only" in data["error"]["message"]


@pytest.mark.asyncio
async def test_register_password_complexity(client):
    # Missing special character
    payload = {
        "full_name": "Weak User",
        "email": "weak@example.com",
        "password": "WeakPassword1",
        "address": "Mysuru",
        "pincode": "570001",
        "consent": True,
    }
    response = await client.post("/api/v1/auth/register", json=payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


@pytest.mark.asyncio
async def test_register_rejects_extra_fields(client):
    payload = {
        "full_name": "Hacker User",
        "email": "hack@example.com",
        "password": "Password@Go24!",
        "address": "Mysuru",
        "pincode": "570001",
        "consent": True,
        "is_admin": True,  # Extra field forbidden
    }
    response = await client.post("/api/v1/auth/register", json=payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


@pytest.mark.asyncio
async def test_register_duplicate_email_anti_enumeration(client, mock_mongo):
    payload = {
        "full_name": "Existing Citizen",
        "email": "existing@example.com",
        "password": "Password@Go24!",
        "address": "Jayalakshmipuram, Mysuru",
        "pincode": "570012",
        "consent": True,
    }

    # First registration
    res1 = await client.post("/api/v1/auth/register", json=payload)
    assert res1.status_code == 201

    # Second registration with same email - returns identical generic message
    res2 = await client.post("/api/v1/auth/register", json=payload)
    assert res2.status_code == 201
    assert res2.json() == {"message": "Verification email sent"}

    # Database contains exactly 1 document
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    count = await auth_db.citizens.count_documents({"email": "existing@example.com"})
    assert count == 1
