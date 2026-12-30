from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.config import settings
from app.core.place_normalization import expand_mysuru_variants, normalize_place_text
from app.db.seed import MYSURU_PLACEHOLDER_PINCODES
from app.routers.meta import place_search_rate_limiter
from app.services.geofence_service import DEFAULT_MYSURU_POLYGON
from app.services.place_service import clear_place_caches


def _place(
    osm_key: str,
    name: str,
    lat: float,
    lng: float,
    place_type: str = "locality",
    name_kn: str = "",
    alt_names=None,
    pincode: str = "",
    locality: str = "",
    priority_weight: int = 100,
):
    alt_names = alt_names or []
    variants, tokens = expand_mysuru_variants(name, alt_names=alt_names, name_kn=name_kn)
    return {
        "osm_key": osm_key,
        "osm_id": int(osm_key.split("/")[1]),
        "osm_type": osm_key.split("/")[0],
        "name": name,
        "name_kn": name_kn,
        "alt_names": alt_names,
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
def reset_search_state():
    clear_place_caches()
    place_search_rate_limiter.reset()
    yield
    clear_place_caches()
    place_search_rate_limiter.reset()


async def _seed_data(complaints_database):
    await complaints_database.service_areas.insert_one(
        {
            "code": "mysuru",
            "name": "Mysuru City",
            "polygon": DEFAULT_MYSURU_POLYGON,
            "bounds": {"north": 12.3850, "south": 12.2300, "east": 76.7450, "west": 76.5700},
            "pincodes": MYSURU_PLACEHOLDER_PINCODES,
        }
    )
    await complaints_database.places.insert_many(
        [
            _place(
                "node/101",
                "Udayagiri",
                12.3264,
                76.6782,
                place_type="locality",
                name_kn="ಉದಯಗಿರಿ",
                pincode="570019",
                priority_weight=100,
            ),
            _place(
                "node/102",
                "Vani Vilas Mohalla",
                12.3235,
                76.6266,
                place_type="locality",
                alt_names=["V.V. Mohalla"],
                pincode="570002",
                priority_weight=100,
            ),
            _place(
                "node/103",
                "Kuvempunagar",
                12.2889,
                76.6297,
                place_type="locality",
                name_kn="ಕುವೆಂಪುನಗರ",
                pincode="570023",
                priority_weight=100,
            ),
            _place(
                "way/104",
                "Devaraja Market",
                12.3108,
                76.6524,
                place_type="market",
                name_kn="ದೇವರಾಜ ಮಾರುಕಟ್ಟೆ",
                pincode="570001",
                priority_weight=85,
            ),
            _place(
                "way/105",
                "Sayyaji Rao Road",
                12.3110,
                76.6530,
                place_type="road",
                priority_weight=70,
            ),
            _place(
                "way/106",
                "Sayyaji Rao Road",
                12.3175,
                76.6540,
                place_type="road",
                priority_weight=70,
            ),
            # Artificially outside polygon: query-time filter must NEVER return this
            _place(
                "node/999",
                "Nanjangud",
                12.1200,
                76.6800,
                place_type="locality",
                priority_weight=100,
            ),
        ]
    )


@pytest.mark.asyncio
async def test_service_area_endpoint_returns_boundary_and_zoom(client, complaints_database):
    await _seed_data(complaints_database)
    resp = await client.get("/api/v1/meta/service-area")
    assert resp.status_code == 200
    data = resp.json()
    assert data["default_zoom"] == 12
    assert isinstance(data["boundary"], list)
    assert len(data["boundary"]) >= 4
    # First point should be Leaflet [lat, lng] order inside/near Mysuru latitude (~12.2-12.4)
    assert 12.2 <= data["boundary"][0][0] <= 12.4
    assert 76.5 <= data["boundary"][0][1] <= 76.8
    assert "570001" in data["pincodes"]


@pytest.mark.asyncio
async def test_places_search_english_kannada_synonyms_and_typos_without_external_calls(
    client, complaints_database
):
    await _seed_data(complaints_database)

    with patch("app.services.place_service.httpx.AsyncClient") as mock_http:
        # Prefix English
        r1 = await client.get("/api/v1/meta/places/search?q=Uday")
        assert r1.status_code == 200
        assert r1.json()["places"][0]["name"] == "Udayagiri"
        assert r1.json()["places"][0]["pincode"] == "570019"

        # Kannada script
        r2 = await client.get("/api/v1/meta/places/search?q=ಉದಯ")
        assert r2.status_code == 200
        assert r2.json()["places"][0]["name"] == "Udayagiri"

        # Abbreviation/synonym ("VV Mohalla" -> "Vani Vilas Mohalla")
        r3 = await client.get("/api/v1/meta/places/search?q=VV%20Mohalla")
        assert r3.status_code == 200
        assert r3.json()["places"][0]["name"] == "Vani Vilas Mohalla"

        # Space-separated compound ("Kuvempu Nagar" -> "Kuvempunagar")
        r4 = await client.get("/api/v1/meta/places/search?q=Kuvempu%20Nagar")
        assert r4.status_code == 200
        assert r4.json()["places"][0]["name"] == "Kuvempunagar"

        # Typo ("Kuvempungr" -> "Kuvempunagar")
        r5 = await client.get("/api/v1/meta/places/search?q=Kuvempungr")
        assert r5.status_code == 200
        assert r5.json()["places"][0]["name"] == "Kuvempunagar"

        # Road segment deduplication ("Sayyaji Rao Road" appears twice, returned once)
        r6 = await client.get("/api/v1/meta/places/search?q=Sayyaji")
        assert r6.status_code == 200
        sayyaji_names = [p["name"] for p in r6.json()["places"] if p["name"] == "Sayyaji Rao Road"]
        assert len(sayyaji_names) == 1

    mock_http.assert_not_called()


@pytest.mark.asyncio
async def test_places_search_excludes_out_of_mysuru_and_sanitizes_injection(
    client, complaints_database
):
    await _seed_data(complaints_database)

    # Even though node/999 Nanjangud was manually inserted, query-time polygon check excludes it
    r1 = await client.get("/api/v1/meta/places/search?q=Nanjangud")
    assert r1.status_code == 200
    assert r1.json()["places"] == []
    assert r1.json()["outside_service_area_hint"] is True

    r2 = await client.get("/api/v1/meta/places/search?q=Bengaluru")
    assert r2.status_code == 200
    assert r2.json()["places"] == []
    assert r2.json()["outside_service_area_hint"] is True

    # Injection / control / short queries handled safely
    for bad in ["a", "$where", "{$ne:''}", "[a-z]+"]:
        resp = await client.get("/api/v1/meta/places/search", params={"q": bad})
        assert resp.status_code == 200
        assert resp.json()["places"] == []

    # Limit > 8 rejected by FastAPI validation
    resp_limit = await client.get("/api/v1/meta/places/search?q=Udayagiri&limit=20")
    assert resp_limit.status_code == 422


@pytest.mark.asyncio
async def test_places_search_optional_photon_fallback_filters_outside_polygon(
    client, complaints_database, monkeypatch
):
    await _seed_data(complaints_database)
    monkeypatch.setattr(settings, "PHOTON_ENABLED", True)
    monkeypatch.setattr(settings, "GEOCODER_CONTACT_EMAIL", "team@go24.in")

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [77.5946, 12.9716]},  # Bengaluru - must be dropped
                "properties": {"name": "Lalbagh Botanical Garden", "osm_type": "W", "osm_id": 1},
            },
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [76.6630, 12.2979]},  # Mysuru Zoo - inside
                "properties": {"name": "Mysuru Zoo", "osm_type": "W", "osm_id": 2, "postcode": "570010"},
            },
        ]
    }
    mock_client = AsyncMock()
    mock_client.__aenter__.return_value.get = AsyncMock(return_value=mock_resp)

    with patch("app.services.place_service.httpx.AsyncClient", return_value=mock_client):
        resp = await client.get("/api/v1/meta/places/search?q=Mysuru%20Zoo")

    assert resp.status_code == 200
    places = resp.json()["places"]
    assert len(places) == 1
    assert places[0]["name"] == "Mysuru Zoo"
    assert places[0]["source"] == "photon"


@pytest.mark.asyncio
async def test_places_search_rate_limit_enforced(client, complaints_database, monkeypatch):
    await _seed_data(complaints_database)
    monkeypatch.setattr(place_search_rate_limiter, "max_requests", 2)

    assert (await client.get("/api/v1/meta/places/search?q=Udayagiri")).status_code == 200
    assert (await client.get("/api/v1/meta/places/search?q=Udayagiri")).status_code == 200
    r3 = await client.get("/api/v1/meta/places/search?q=Udayagiri")
    assert r3.status_code == 429
    assert r3.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"


@pytest.mark.asyncio
async def test_complaint_pincode_allow_list_ignores_unlisted_5700_code(
    client, complaints_database
):
    from tests.image_fixtures import make_mysuru_jpeg
    from tests.test_complaints_api import create_verified_citizen

    await _seed_data(complaints_database)
    # Remove nearby places so server reverse lookup returns pincode="", exercising client fallback check
    await complaints_database.places.delete_many({})
    _, token = await create_verified_citizen(client, email="pin.check@example.com")
    photo_bytes = make_mysuru_jpeg()

    # 570099 starts with 5700 but is NOT in service_areas.pincodes -> must not be stored
    res_bad = await client.post(
        "/api/v1/complaints",
        data={
            "category": "pothole",
            "description": "Large pothole near junction.",
            "lat": "12.2850",
            "lng": "76.6350",
            "pincode": "570099",
        },
        files={"photo": ("p1.jpg", photo_bytes, "image/jpeg")},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert res_bad.status_code == 201
    doc_bad = await complaints_database.complaints.find_one(
        {"tracking_id": res_bad.json()["tracking_id"]}
    )
    assert doc_bad.get("pincode") == ""

    # 570001 IS in service_areas.pincodes allow-list -> stored cleanly
    photo_bytes_2 = make_mysuru_jpeg(color="red")
    res_good = await client.post(
        "/api/v1/complaints",
        data={
            "category": "pothole",
            "description": "Second pothole near palace circle.",
            "lat": "12.2855",
            "lng": "76.6355",
            "pincode": "570001",
        },
        files={"photo": ("p2.jpg", photo_bytes_2, "image/jpeg")},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert res_good.status_code == 201
    doc_good = await complaints_database.complaints.find_one(
        {"tracking_id": res_good.json()["tracking_id"]}
    )
    assert doc_good.get("pincode") == "570001"
