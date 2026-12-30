import pytest

from app.core.config import settings
from app.db.seed import seed_database


@pytest.fixture(autouse=True)
async def setup_meta(mock_mongo):
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    complaints_db = mock_mongo[settings.MONGO_DB_COMPLAINTS]
    await seed_database(auth_db, complaints_db)


@pytest.mark.asyncio
async def test_refresh_token_rotation_and_me(client):
    # 1. Login as officer
    login_res = await client.post(
        "/api/v1/auth/login",
        json={"email": settings.ROADS_OFFICER_EMAIL, "password": settings.ROADS_OFFICER_PASSWORD},
    )
    assert login_res.status_code == 200
    access_token_1 = login_res.json()["access_token"]
    cookie_header = login_res.headers.get("set-cookie")
    assert cookie_header is not None
    # Extract raw refresh token from cookie
    refresh_token_1 = cookie_header.split("refresh_token=")[1].split(";")[0]

    # 2. Test /me with initial access token
    me_res = await client.get("/api/v1/me", headers={"Authorization": f"Bearer {access_token_1}"})
    assert me_res.status_code == 200
    me_data = me_res.json()
    assert me_data["email"] == settings.ROADS_OFFICER_EMAIL.lower()
    assert me_data["role"] == "officer"
    assert me_data["department_id"] == "ROADS"

    # 3. Call refresh endpoint with cookie
    client.cookies.set("refresh_token", refresh_token_1, path="/api/v1/auth")
    refresh_res = await client.post("/api/v1/auth/refresh")
    assert refresh_res.status_code == 200
    access_token_2 = refresh_res.json()["access_token"]
    assert access_token_2 != access_token_1

    # Extract new refresh token
    new_cookie_header = refresh_res.headers.get("set-cookie")
    assert new_cookie_header is not None
    refresh_token_2 = new_cookie_header.split("refresh_token=")[1].split(";")[0]
    assert refresh_token_2 != refresh_token_1

    # 4. Token Reuse Detection: Attempt to reuse the first (rotated) refresh token
    client.cookies.set("refresh_token", refresh_token_1, path="/api/v1/auth")
    stolen_res = await client.post("/api/v1/auth/refresh")
    assert stolen_res.status_code == 401
    assert stolen_res.json()["error"]["code"] == "TOKEN_REUSED"

    # 5. Verify the entire family is now invalidated: even refresh_token_2 is now rejected
    client.cookies.set("refresh_token", refresh_token_2, path="/api/v1/auth")
    invalid_family_res = await client.post("/api/v1/auth/refresh")
    assert invalid_family_res.status_code == 401


@pytest.mark.asyncio
async def test_logout_revokes_token_and_clears_cookie(client):
    login_res = await client.post(
        "/api/v1/auth/login",
        json={"email": settings.ROADS_OFFICER_EMAIL, "password": settings.ROADS_OFFICER_PASSWORD},
    )
    cookie_header = login_res.headers.get("set-cookie")
    refresh_token = cookie_header.split("refresh_token=")[1].split(";")[0]

    client.cookies.set("refresh_token", refresh_token, path="/api/v1/auth")
    logout_res = await client.post("/api/v1/auth/logout")
    assert logout_res.status_code == 200
    assert logout_res.json() == {"message": "Logged out successfully"}

    # Attempt to refresh with logged-out token
    client.cookies.set("refresh_token", refresh_token, path="/api/v1/auth")
    refresh_res = await client.post("/api/v1/auth/refresh")
    assert refresh_res.status_code == 401


@pytest.mark.asyncio
async def test_me_unauthorized_without_token(client):
    res = await client.get("/api/v1/me")
    assert res.status_code == 401
    assert res.json()["error"]["code"] == "UNAUTHORIZED"
