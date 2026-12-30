import pytest

from app.core.config import settings
from app.core.security import decode_access_token, hash_password
from app.db.seed import seed_database
from app.repositories.citizen_repository import CitizenRepository


@pytest.fixture(autouse=True)
async def setup_meta(mock_mongo):
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    complaints_db = mock_mongo[settings.MONGO_DB_COMPLAINTS]
    await seed_database(auth_db, complaints_db)


@pytest.mark.asyncio
async def test_officer_login_success(client):
    response = await client.post(
        "/api/v1/auth/login",
        json={"email": settings.ROADS_OFFICER_EMAIL, "password": settings.ROADS_OFFICER_PASSWORD},
    )
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["role"] == "officer"
    assert data["user"]["email"] == settings.ROADS_OFFICER_EMAIL.lower()

    # Verify JWT claims
    claims = decode_access_token(data["access_token"])
    assert claims["role"] == "officer"
    assert claims["dept"] == "ROADS"
    assert "sub" in claims
    assert "iat" in claims
    assert "exp" in claims
    assert "jti" in claims

    # Verify cookie attributes
    cookie_header = response.headers.get("set-cookie")
    assert cookie_header is not None
    assert "refresh_token=" in cookie_header
    assert "HttpOnly" in cookie_header
    assert "Path=/api/v1/auth" in cookie_header


@pytest.mark.asyncio
async def test_admin_login_success(client):
    response = await client.post(
        "/api/v1/auth/login",
        json={"email": settings.FIRST_ADMIN_EMAIL, "password": settings.FIRST_ADMIN_PASSWORD},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["role"] == "admin"


@pytest.mark.asyncio
async def test_citizen_login_verified_success(client, mock_mongo):
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    citizen_repo = CitizenRepository(auth_db)
    await citizen_repo.create_citizen(
        full_name="Verified Citizen",
        email="verified@example.com",
        password_hash=hash_password("Password@Go24!"),
        address="KRS Road, Mysuru",
        pincode="570002",
    )
    await citizen_repo.mark_email_verified("verified@example.com")

    response = await client.post(
        "/api/v1/auth/login",
        json={"email": "verified@example.com", "password": "Password@Go24!"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["role"] == "citizen"

    claims = decode_access_token(data["access_token"])
    assert claims["role"] == "citizen"
    assert "dept" not in claims  # Officers only


@pytest.mark.asyncio
async def test_citizen_login_unverified_blocked(client, mock_mongo):
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    citizen_repo = CitizenRepository(auth_db)
    await citizen_repo.create_citizen(
        full_name="Unverified Citizen",
        email="unverified@example.com",
        password_hash=hash_password("Password@Go24!"),
        address="Jayalakshmipuram",
        pincode="570012",
    )
    # email_verified remains False

    response = await client.post(
        "/api/v1/auth/login",
        json={"email": "unverified@example.com", "password": "Password@Go24!"},
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "EMAIL_NOT_VERIFIED"


@pytest.mark.asyncio
async def test_login_invalid_password_generic_error(client):
    response = await client.post(
        "/api/v1/auth/login",
        json={"email": settings.ROADS_OFFICER_EMAIL, "password": "WrongPassword123!"},
    )
    assert response.status_code == 401
    data = response.json()
    assert data["error"]["code"] == "INVALID_CREDENTIALS"
    assert data["error"]["message"] == "Invalid email or password"


@pytest.mark.asyncio
async def test_login_non_existent_email_generic_error(client):
    response = await client.post(
        "/api/v1/auth/login",
        json={"email": "ghost@example.com", "password": "AnyPassword123!"},
    )
    assert response.status_code == 401
    data = response.json()
    assert data["error"]["code"] == "INVALID_CREDENTIALS"
    assert data["error"]["message"] == "Invalid email or password"


@pytest.mark.asyncio
async def test_citizen_login_cannot_spoof_role(client, mock_mongo):
    """Verifies that client-supplied 'role' in login payload is strictly ignored.

    Role is always derived from the database record, never from client input.
    """
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    citizen_repo = CitizenRepository(auth_db)
    await citizen_repo.create_citizen(
        full_name="Honest Citizen",
        email="honest.citizen@example.com",
        password_hash=hash_password("Password@Go24!"),
        address="KRS Road, Mysuru",
        pincode="570002",
    )
    await citizen_repo.mark_email_verified("honest.citizen@example.com")

    # Citizen attempts to claim role="officer" or role="admin" in login payload
    response = await client.post(
        "/api/v1/auth/login",
        json={
            "email": "honest.citizen@example.com",
            "password": "Password@Go24!",
            "role": "officer",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["role"] == "citizen"

    claims = decode_access_token(data["access_token"])
    assert claims["role"] == "citizen"
    assert "dept" not in claims

