"""Tests for bilingual Go-24 AI Civic Assistant (`POST /api/v1/assistant/chat`)."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from app.core.config import settings
from app.services.assistant_service import (
    AssistantService,
    _rate_buckets,
    check_rate_limit,
    detect_response_language,
    sanitize_links,
)


@pytest.fixture(autouse=True)
def _reset_rate_buckets():
    _rate_buckets.clear()
    yield
    _rate_buckets.clear()


async def test_assistant_status_endpoint(client):
    r = await client.get("/api/v1/assistant/status")
    assert r.status_code == 200
    body = r.json()
    assert body["languages"] == ["en", "kn"]
    assert "model" in body
    assert "configured" in body


async def test_missing_api_key_returns_honest_unavailable_en_and_kn(client, monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    monkeypatch.setattr(settings, "ASSISTANT_ENABLED", True)

    r_en = await client.post("/api/v1/assistant/chat", json={"message": "What is Go-24?", "language": "en"})
    assert r_en.status_code == 200
    d_en = r_en.json()
    assert d_en["status"] == "unavailable"
    assert d_en["error_code"] == "GEMINI_API_KEY_MISSING"
    assert d_en["language"] == "en"

    r_kn = await client.post(
        "/api/v1/assistant/chat",
        json={"message": "Go-24 ಎಂದರೇನು?", "language": "kn"},
    )
    assert r_kn.status_code == 200
    d_kn = r_kn.json()
    assert d_kn["status"] == "unavailable"
    assert d_kn["language"] == "kn"
    assert "Go-24 AI" in d_kn["reply"]


async def test_disabled_assistant_returns_disabled(client, monkeypatch):
    monkeypatch.setattr(settings, "ASSISTANT_ENABLED", False)
    r = await client.post("/api/v1/assistant/chat", json={"message": "Hello", "language": "en"})
    assert r.status_code == 200
    assert r.json()["status"] == "disabled"
    assert r.json()["error_code"] == "ASSISTANT_DISABLED"


async def test_input_validation_rejects_empty_and_oversize(client):
    r_empty = await client.post("/api/v1/assistant/chat", json={"message": "   ", "language": "en"})
    assert r_empty.status_code == 422

    r_big = await client.post(
        "/api/v1/assistant/chat",
        json={"message": "a" * (settings.ASSISTANT_MAX_MESSAGE_CHARS + 5), "language": "en"},
    )
    assert r_big.status_code == 422


def test_language_detection_and_mixed_text():
    assert detect_response_language("Where can I report a pothole?", "en") == "en"
    assert detect_response_language("ನನ್ನ ದೂರಿನ ಸ್ಥಿತಿ ಏನು?", "en") == "kn"
    assert detect_response_language("Kuvempunagar ನಲ್ಲಿ ಕಸದ ಸಮಸ್ಯೆ", "en") == "kn"
    assert detect_response_language("Track complaint", "kn") == "kn"


def test_sanitize_links_blocks_external_and_unverified_routes():
    links = [
        {"label": "Report", "href": "/citizen/complaints/new"},
        {"label": "Evil", "href": "https://evil.example.com"},
        {"label": "JS", "href": "javascript:alert(1)"},
        {"label": "Owned", "href": "/citizen/complaints/GO24-MYS-OWN111"},
        {"label": "Other", "href": "/citizen/complaints/GO24-MYS-OTHER9"},
    ]
    out = sanitize_links(links, {"GO24-MYS-OWN111"})
    hrefs = [x["href"] for x in out]
    assert hrefs == ["/citizen/complaints/new", "/citizen/complaints/GO24-MYS-OWN111"]


async def test_get_my_complaints_enforces_jwt_ownership_and_redacts_internals(complaints_database):
    now = datetime.now(timezone.utc)
    await complaints_database.complaints.insert_many(
        [
            {
                "tracking_id": "GO24-MYS-AAA111",
                "citizen_id": "cit-A",
                "category": "pothole",
                "department_code": "ROADS",
                "status": "in_progress",
                "locality": "Kuvempunagar",
                "pincode": "570023",
                "evidence": [{"trust": {"score": 40, "band": "low"}, "ai": {"category": "garbage"}}],
                "priority_assessment": {"score": 77},
                "created_at": now,
                "updated_at": now,
            },
            {
                "tracking_id": "GO24-MYS-BBB222",
                "citizen_id": "cit-B",
                "category": "garbage",
                "department_code": "SANITATION",
                "status": "submitted",
                "locality": "Udayagiri",
                "pincode": "570019",
                "created_at": now,
                "updated_at": now,
            },
        ]
    )

    svc = AssistantService(db=complaints_database, api_key="")

    # Unauthenticated request denied
    unauth = await svc.tool_get_my_complaints(user=None)
    assert unauth["authorized"] is False
    assert unauth["requires_login"] is True
    assert unauth["complaints"] == []

    # Citizen A sees only own complaint
    res_a = await svc.tool_get_my_complaints(user={"id": "cit-A", "role": "citizen"})
    assert res_a["count"] == 1
    item = res_a["complaints"][0]
    assert item["tracking_id"] == "GO24-MYS-AAA111"
    assert "evidence" not in item
    assert "priority_assessment" not in item
    assert "citizen_id" not in item

    # Citizen A explicitly asking for Citizen B's tracking ID gets 0 results!
    attack = await svc.tool_get_my_complaints(
        user={"id": "cit-A", "role": "citizen"}, tracking_id="GO24-MYS-BBB222"
    )
    assert attack["count"] == 0
    assert attack["complaints"] == []


async def test_find_area_issues_returns_anonymized_aggregates_only(complaints_database):
    await complaints_database.places.insert_one(
        {
            "name": "Kuvempunagar",
            "name_kn": "ಕುವೆಂಪುನಗರ",
            "location": {"type": "Point", "coordinates": [76.625, 12.288]},
        }
    )
    await complaints_database.complaints.insert_many(
        [
            {
                "tracking_id": "GO24-MYS-PRI001",
                "citizen_id": "secret-user-1",
                "citizen_email": "private@example.com",
                "category": "garbage",
                "status": "submitted",
                "locality": "Kuvempunagar",
                "location": {"type": "Point", "coordinates": [76.626, 12.289]},
            },
            {
                "tracking_id": "GO24-MYS-PRI002",
                "citizen_id": "secret-user-2",
                "category": "garbage",
                "status": "resolved",
                "locality": "Kuvempunagar",
                "location": {"type": "Point", "coordinates": [76.626, 12.289]},
            },
            {
                "tracking_id": "GO24-MYS-PRI003",
                "citizen_id": "secret-user-3",
                "category": "pothole",
                "status": "in_progress",
                "locality": "Kuvempunagar",
                "location": {"type": "Point", "coordinates": [76.626, 12.289]},
            },
        ]
    )

    svc = AssistantService(db=complaints_database, api_key="")
    # Unauthenticated visitor is blocked before querying MongoDB
    unauth = await svc.tool_find_area_issues(area_or_lat_lng="Kuvempunagar", category="garbage", status="unresolved", user=None)
    assert unauth["authorized"] is False
    assert unauth["requires_login"] is True
    assert unauth["found"] is False

    # Authenticated user receives anonymized aggregate counts only
    res = await svc.tool_find_area_issues(
        area_or_lat_lng="Kuvempunagar",
        category="garbage",
        status="unresolved",
        user={"id": "cit-A", "role": "citizen"},
    )
    assert res["found"] is True
    assert res["total_matching_reports"] == 1
    assert res["counts_by_category"] == {"garbage": 1}
    dumped = str(res)
    assert "private@example.com" not in dumped
    assert "secret-user" not in dumped
    assert "GO24-MYS-PRI001" not in dumped


async def test_reporting_guidance_uses_verified_routes(complaints_database):
    svc = AssistantService(db=complaints_database, api_key="")
    g = svc.tool_get_reporting_guidance(issue_type="pothole")
    assert g["routes"]["report_issue"] == "/citizen/complaints/new"
    assert g["routes"]["my_complaints"] == "/citizen/dashboard"


async def test_gemini_api_exception_fails_safely(complaints_database):
    svc = AssistantService(db=complaints_database, api_key="fake-test-key")
    with patch("google.genai.Client", side_effect=RuntimeError("sensitive-internal-error")):
        res = await svc.chat(message="Hello", language="en")
    assert res["status"] == "error"
    assert res["error_code"] == "GEMINI_API_ERROR"
    assert "sensitive-internal-error" not in res["reply"]


async def test_direct_navigation_intents_skip_llm(client):
    cases = [
        ("take me to register complaint page", "/citizen/complaints/new"),
        ("i want to resgisrter a complaint", "/citizen/complaints/new"),
        ("take me to the registration page", "/register"),
        ("take me to track complaint page", "/citizen/dashboard"),
        ("go to login page", "/login"),
    ]
    for msg, expected_route in cases:
        r = await client.post("/api/v1/assistant/chat", json={"message": msg, "language": "en"})
        assert r.status_code == 200
        d = r.json()
        assert d["status"] == "ok"
        assert d["action"] == "navigate"
        assert d["navigate_to"] == expected_route


def test_rate_limit_enforced():
    for _ in range(3):
        allowed, _ = check_rate_limit("user:test-1", max_per_hour=3)
        assert allowed is True
    allowed, retry_after = check_rate_limit("user:test-1", max_per_hour=3)
    assert allowed is False
    assert retry_after >= 1
