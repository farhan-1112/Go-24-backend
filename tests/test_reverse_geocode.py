from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.config import settings
from app.core.place_normalization import (
    classify_osm_feature,
    expand_mysuru_variants,
    normalize_place_text,
)
from app.db.seed import MYSURU_PLACEHOLDER_PINCODES
from app.routers.meta import reverse_geocode_rate_limiter
from app.services.geofence_service import DEFAULT_MYSURU_POLYGON
from app.services.place_service import clear_place_caches


def _make_place_doc(
    osm_key: str,
    name: str,
    lat: float,
    lng: float,
    place_type: str = "locality",
    name_kn: str = "",
    pincode: str = "",
    locality: str = "",
    priority_weight: int = 100,
):
    variants, tokens = expand_mysuru_variants(name, name_kn=name_kn)
    return {
        "osm_key": osm_key,
        "osm_id": int(osm_key.split("/")[1]),
        "osm_type": osm_key.split("/")[0],
        "name": name,
        "name_kn": name_kn,
        "alt_names": [],
        "normalized_name": normalize_place_text(name),
        "variants": variants,
        "tokens": tokens,
        "type": place_type,
        "locality": locality or (name if place_type == "locality" else ""),
        "pincode": pincode,
        "location": {"type": "Point", "coordinates": [lng, lat]},
        "priority_weight": priority_weight,
        "source": "openstreetmap",
        "license": "ODbL-1.0",
    }


@pytest.fixture(autouse=True)
def reset_state():
    clear_place_caches()
    reverse_geocode_rate_limiter.reset()
    yield
    clear_place_caches()
    reverse_geocode_rate_limiter.reset()


async def _seed_service_area(complaints_database):
    await complaints_database.service_areas.insert_one(
        {
            "code": "mysuru",
            "name": "Mysuru City",
            "polygon": DEFAULT_MYSURU_POLYGON,
            "bounds": {"north": 12.3850, "south": 12.2300, "east": 76.7450, "west": 76.5700},
            "pincodes": MYSURU_PLACEHOLDER_PINCODES,
        }
    )


@pytest.mark.asyncio
async def test_reverse_geocode_outside_mysuru_returns_immediately_without_http(client, complaints_database):
    await _seed_service_area(complaints_database)

    with patch("app.services.place_service.httpx.AsyncClient") as mock_http:
        resp = await client.get("/api/v1/meta/reverse-geocode?lat=12.9716&lng=77.5946")

    assert resp.status_code == 200
    data = resp.json()
    assert data["inside_service_area"] is False
    assert data["geocode_status"] == "outside_bounds"
    assert data["locality"] == ""
    assert data["pincode"] == ""
    assert data["pincode_in_allow_list"] is False
    mock_http.assert_not_called()


@pytest.mark.asyncio
async def test_reverse_geocode_local_db_resolves_road_locality_and_allowlisted_pincode(
    client, complaints_database
):
    await _seed_service_area(complaints_database)
    await complaints_database.places.insert_many(
        [
            _make_place_doc(
                "node/1",
                "Saraswathipuram",
                lat=12.2990,
                lng=76.6320,
                place_type="locality",
                pincode="570009",
                priority_weight=100,
            ),
            _make_place_doc(
                "way/2",
                "5th Main Road",
                lat=12.2995,
                lng=76.6322,
                place_type="road",
                locality="Saraswathipuram",
                pincode="570009",
                priority_weight=70,
            ),
        ]
    )

    with patch("app.services.place_service.httpx.AsyncClient") as mock_http:
        resp = await client.get("/api/v1/meta/reverse-geocode?lat=12.2996&lng=76.6323")

    assert resp.status_code == 200
    data = resp.json()
    assert data["inside_service_area"] is True
    assert data["locality"] == "5th Main Road, Saraswathipuram"
    assert data["nearest_road"] == "5th Main Road"
    assert data["nearest_place"] == "Saraswathipuram"
    assert data["pincode"] == "570009"
    assert data["pincode_in_allow_list"] is True
    assert data["geocode_status"] == "ok"
    assert data["source"] == "osm_local"
    mock_http.assert_not_called()


@pytest.mark.asyncio
async def test_reverse_geocode_ignores_non_allowlisted_pincode(client, complaints_database):
    await _seed_service_area(complaints_database)
    await complaints_database.places.insert_one(
        _make_place_doc(
            "node/10",
            "Gokulam",
            lat=12.3230,
            lng=76.6320,
            place_type="locality",
            pincode="570099",  # Not in MYSURU_PLACEHOLDER_PINCODES allow-list
            priority_weight=100,
        )
    )

    resp = await client.get("/api/v1/meta/reverse-geocode?lat=12.3231&lng=76.6321")
    assert resp.status_code == 200
    data = resp.json()
    assert data["inside_service_area"] is True
    assert data["locality"] == "Gokulam"
    assert data["pincode"] == ""
    assert data["pincode_in_allow_list"] is False


@pytest.mark.asyncio
async def test_reverse_geocode_optional_nominatim_fallback_when_enabled(
    client, complaints_database, monkeypatch
):
    await _seed_service_area(complaints_database)
    monkeypatch.setattr(settings, "NOMINATIM_REVERSE_ENABLED", True)
    monkeypatch.setattr(settings, "GEOCODER_CONTACT_EMAIL", "team@go24.in")

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "address": {
            "road": "Kalidasa Road",
            "suburb": "Vijayanagar",
            "postcode": "570017",
        }
    }
    mock_client = AsyncMock()
    mock_client.__aenter__.return_value.get = AsyncMock(return_value=mock_resp)

    with patch("app.services.place_service.httpx.AsyncClient", return_value=mock_client):
        resp = await client.get("/api/v1/meta/reverse-geocode?lat=12.3301&lng=76.6152")

    assert resp.status_code == 200
    data = resp.json()
    assert data["inside_service_area"] is True
    assert data["locality"] == "Kalidasa Road, Vijayanagar"
    assert data["pincode"] == "570017"
    assert data["pincode_in_allow_list"] is True
    assert data["source"] == "nominatim_fallback"

    # Verify custom User-Agent containing contact email was sent
    call_kwargs = mock_client.__aenter__.return_value.get.call_args.kwargs
    assert "team@go24.in" in call_kwargs["headers"]["User-Agent"]

    # Repeat call should hit 1h cache cleanly without calling HTTP again
    mock_client.__aenter__.return_value.get.reset_mock()
    with patch("app.services.place_service.httpx.AsyncClient", return_value=mock_client):
        resp2 = await client.get("/api/v1/meta/reverse-geocode?lat=12.3301&lng=76.6152")
    assert resp2.status_code == 200
    assert resp2.json()["locality"] == "Kalidasa Road, Vijayanagar"
    mock_client.__aenter__.return_value.get.assert_not_called()


def test_classify_osm_feature_smoke():
    p_type, weight = classify_osm_feature({"place": "suburb", "name": "Udayagiri"})
    assert p_type == "locality"
    assert weight == 100
