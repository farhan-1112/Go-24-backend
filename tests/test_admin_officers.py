import pytest

from app.core.config import settings
from app.core.security import create_access_token
from app.db.seed import seed_database
from app.repositories.citizen_repository import CitizenRepository


@pytest.fixture(autouse=True)
async def setup_meta(mock_mongo):
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    complaints_db = mock_mongo[settings.MONGO_DB_COMPLAINTS]
    await seed_database(auth_db, complaints_db)


@pytest.mark.asyncio
async def test_admin_create_officer_success_and_login(client, mock_mongo):
    # 1. Login as Admin to get token
    admin_login = await client.post(
        "/api/v1/auth/login",
        json={"email": settings.FIRST_ADMIN_EMAIL, "password": settings.FIRST_ADMIN_PASSWORD},
    )
    assert admin_login.status_code == 200
    admin_token = admin_login.json()["access_token"]

    # 2. Admin creates a new Sanitation officer
    officer_payload = {
        "name": "Ravi Kumar",
        "email": "ravi.sanitation@mysuru.gov.in",
        "password": "Ravi@Sanitation2026!",
        "department_id": "SANITATION",
    }
    create_res = await client.post(
        "/api/v1/admin/officers",
        json=officer_payload,
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert create_res.status_code == 201
    created_data = create_res.json()
    assert created_data["name"] == "Ravi Kumar"
    assert created_data["email"] == "ravi.sanitation@mysuru.gov.in"
    assert created_data["department_id"] == "SANITATION"
    assert created_data["role"] == "officer"
    assert created_data["status"] == "active"

    # 3. Verify newly created officer can log in
    officer_login = await client.post(
        "/api/v1/auth/login",
        json={"email": officer_payload["email"], "password": officer_payload["password"]},
    )
    assert officer_login.status_code == 200
    assert officer_login.json()["role"] == "officer"


@pytest.mark.asyncio
async def test_admin_officers_forbidden_for_citizens(client, mock_mongo):
    # Create citizen token
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    citizen_repo = CitizenRepository(auth_db)
    citizen = await citizen_repo.create_citizen(
        full_name="Regular Citizen",
        email="citizen.rbac@example.com",
        password_hash="fakehash",
        address="Mysuru",
        pincode="570001",
    )
    citizen_token = create_access_token(subject=str(citizen["_id"]), role="citizen")

    res = await client.post(
        "/api/v1/admin/officers",
        json={
            "name": "Rogue Officer",
            "email": "rogue@example.com",
            "password": "Password123!",
            "department_id": "ROADS",
        },
        headers={"Authorization": f"Bearer {citizen_token}"},
    )
    assert res.status_code == 403
    assert res.json()["error"]["code"] == "FORBIDDEN"


@pytest.mark.asyncio
async def test_admin_officers_forbidden_for_non_admin_officers(client):
    # Officer login
    officer_login = await client.post(
        "/api/v1/auth/login",
        json={"email": settings.ROADS_OFFICER_EMAIL, "password": settings.ROADS_OFFICER_PASSWORD},
    )
    officer_token = officer_login.json()["access_token"]

    res = await client.post(
        "/api/v1/admin/officers",
        json={
            "name": "Second Officer",
            "email": "second@example.com",
            "password": "Password123!",
            "department_id": "ROADS",
        },
        headers={"Authorization": f"Bearer {officer_token}"},
    )
    assert res.status_code == 403
    assert res.json()["error"]["code"] == "FORBIDDEN"


@pytest.mark.asyncio
async def test_admin_officers_invalid_department(client):
    admin_login = await client.post(
        "/api/v1/auth/login",
        json={"email": settings.FIRST_ADMIN_EMAIL, "password": settings.FIRST_ADMIN_PASSWORD},
    )
    admin_token = admin_login.json()["access_token"]

    res = await client.post(
        "/api/v1/admin/officers",
        json={
            "name": "Invalid Dept Officer",
            "email": "invalid.dept@example.com",
            "password": "Password123!",
            "department_id": "NON_EXISTENT_DEPT",
        },
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "INVALID_DEPARTMENT"
