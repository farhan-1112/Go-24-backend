import pytest


@pytest.mark.asyncio
async def test_openapi_schema_contains_all_endpoints(client):
    response = await client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    paths = schema.get("paths", {})

    expected_endpoints = [
        ("/healthz", "get"),
        ("/api/v1/auth/register", "post"),
        ("/api/v1/auth/verify-email", "post"),
        ("/api/v1/auth/login", "post"),
        ("/api/v1/auth/refresh", "post"),
        ("/api/v1/auth/logout", "post"),
        ("/api/v1/auth/forgot-password", "post"),
        ("/api/v1/auth/reset-password", "post"),
        ("/api/v1/me", "get"),
        ("/api/v1/admin/officers", "post"),
    ]

    for path, method in expected_endpoints:
        assert path in paths, f"Path '{path}' missing from OpenAPI schema"
        assert method in paths[path], (
            f"Method '{method.upper()}' for '{path}' missing from OpenAPI schema"
        )


@pytest.mark.asyncio
async def test_docs_page_loads(client):
    response = await client.get("/docs")
    assert response.status_code == 200
    assert "swagger-ui" in response.text.lower()
