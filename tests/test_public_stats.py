from datetime import datetime, timedelta, timezone

import pytest

from app.core.config import settings
from app.services.public_stats_service import (
    public_stats_rate_limiter,
    reset_public_stats_cache,
)


def _make_complaint(
    idx: int,
    status: str = "submitted",
    response_days: float | None = None,
    rating: int | None = None,
):
    base_time = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=idx)
    history = [
        {
            "from": None,
            "to": "submitted",
            "by": f"cit-{idx}",
            "role": "citizen",
            "at": base_time,
        }
    ]
    if response_days is not None:
        history.append(
            {
                "from": "submitted",
                "to": "in_progress",
                "by": "off-1",
                "role": "officer",
                "at": base_time + timedelta(days=response_days),
            }
        )

    doc = {
        "tracking_id": f"GO24-MYS-{idx:06d}",
        "citizen_id": f"citizen-{idx}",
        "citizen_email": f"citizen{idx}@example.com",
        "category": "pothole" if idx % 2 == 0 else "garbage",
        "department_code": "ROADS" if idx % 2 == 0 else "SANITATION",
        "status": status,
        "location": {"type": "Point", "coordinates": [76.6394, 12.2958]},
        "created_at": base_time,
        "status_history": history,
    }
    if rating is not None:
        doc["feedback"] = {
            "rating": rating,
            "comment": "Private citizen comment should never leak",
        }
    return doc


@pytest.fixture(autouse=True)
def clean_stats_state():
    reset_public_stats_cache()
    public_stats_rate_limiter.reset()
    yield
    reset_public_stats_cache()
    public_stats_rate_limiter.reset()


@pytest.mark.asyncio
async def test_public_stats_hidden_below_threshold(client, complaints_database):
    # Insert 24 complaints (1 short of default PUBLIC_STATS_MIN_COMPLAINTS=25)
    docs = [_make_complaint(i, status="resolved", response_days=1.0, rating=5) for i in range(24)]
    await complaints_database.complaints.insert_many(docs)

    resp = await client.get("/api/v1/meta/public-stats")
    assert resp.status_code == 200
    data = resp.json()

    assert data == {
        "visible": False,
        "total_complaints": None,
        "resolved_complaints": None,
        "avg_first_response_days": None,
        "avg_rating": None,
        "rating_count": None,
    }


@pytest.mark.asyncio
async def test_public_stats_visible_without_feedback_when_below_feedback_min(
    client, complaints_database
):
    docs = []
    for i in range(25):
        status = "resolved" if i < 10 else ("closed" if i < 15 else "submitted")
        rating = 4 if i < 9 else None  # 9 ratings (< 10 threshold)
        resp_days = 2.0 if i < 20 else None
        docs.append(_make_complaint(i, status=status, response_days=resp_days, rating=rating))

    await complaints_database.complaints.insert_many(docs)

    resp = await client.get("/api/v1/meta/public-stats")
    assert resp.status_code == 200
    data = resp.json()

    assert data["visible"] is True
    assert data["total_complaints"] == 25
    assert data["resolved_complaints"] == 15
    assert data["avg_first_response_days"] == 2.0
    assert data["avg_rating"] is None
    assert data["rating_count"] is None


@pytest.mark.asyncio
async def test_public_stats_includes_ratings_and_omits_pii_above_all_thresholds(
    client, complaints_database
):
    docs = []
    for i in range(30):
        status = "closed" if i < 12 else "submitted"
        rating = 5 if i < 5 else (4 if i < 10 else None)  # 10 ratings (avg 4.5)
        resp_days = 1.0 if i % 2 == 0 else 3.0
        docs.append(_make_complaint(i, status=status, response_days=resp_days, rating=rating))

    await complaints_database.complaints.insert_many(docs)

    resp = await client.get("/api/v1/meta/public-stats")
    assert resp.status_code == 200
    assert "public, max-age=" in resp.headers.get("cache-control", "")

    data = resp.json()
    assert data == {
        "visible": True,
        "total_complaints": 30,
        "resolved_complaints": 12,
        "avg_first_response_days": 2.0,
        "avg_rating": 4.5,
        "rating_count": 10,
    }

    # Ensure strictly zero PII keys or private strings appear anywhere
    serialized = resp.text
    for forbidden in ["GO24-MYS-", "citizen-", "@example.com", "76.6394", "Private citizen comment"]:
        assert forbidden not in serialized


@pytest.mark.asyncio
async def test_public_stats_uses_ttl_cache_until_reset(client, complaints_database):
    docs = [_make_complaint(i) for i in range(25)]
    await complaints_database.complaints.insert_many(docs)

    first = await client.get("/api/v1/meta/public-stats")
    assert first.json()["total_complaints"] == 25

    # Add 5 more complaints; cached value remains 25 until cache reset
    await complaints_database.complaints.insert_many([_make_complaint(i) for i in range(25, 30)])
    cached = await client.get("/api/v1/meta/public-stats")
    assert cached.json()["total_complaints"] == 25

    reset_public_stats_cache()
    fresh = await client.get("/api/v1/meta/public-stats")
    assert fresh.json()["total_complaints"] == 30


@pytest.mark.asyncio
async def test_public_stats_rate_limit(client, monkeypatch):
    monkeypatch.setattr(public_stats_rate_limiter, "max_requests", 3)

    for _ in range(3):
        res = await client.get("/api/v1/meta/public-stats")
        assert res.status_code == 200

    blocked = await client.get("/api/v1/meta/public-stats")
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == "RATE_LIMITED"
    assert settings.PUBLIC_STATS_MIN_COMPLAINTS == 25
