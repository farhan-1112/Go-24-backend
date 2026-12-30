from datetime import datetime, timezone

from shapely.geometry import shape

from app.core.place_normalization import (
    classify_osm_feature,
    expand_mysuru_variants,
    normalize_place_text,
)
from app.services.geofence_service import DEFAULT_MYSURU_POLYGON
from scripts.build_gazetteer import build_place_documents


def test_normalize_preserves_kannada_and_folds_latin():
    assert normalize_place_text("  V.V. Mohalla, Mysuru! ") == "v v mohalla mysuru"
    assert normalize_place_text("Café-Road") == "cafe road"
    assert normalize_place_text("ಕುವೆಂಪುನಗರ") == "ಕುವೆಂಪುನಗರ"
    assert normalize_place_text("Gokulam\x00\x07") == "gokulam"


def test_expand_mysuru_variants_covers_spelling_variants():
    variants, tokens = expand_mysuru_variants("Vani Vilas", name_kn="ವಾಣಿ ವಿಲಾಸ")
    assert "v v mohalla" in variants
    assert "vv mohalla" in variants
    assert "ವಾಣಿ ವಿಲಾಸ" in variants
    assert "ವಾಣಿ" in tokens
    assert "ವಿಲಾಸ" in tokens

    _, palace_tokens = expand_mysuru_variants("Mysore Palace", name_kn="ಮೈಸೂರು ಅರಮನೆ")
    assert "mysuru" in palace_tokens
    assert "palace" in palace_tokens


def test_classify_osm_feature():
    assert classify_osm_feature({"place": "suburb", "name": "Gokulam"}) == ("locality", 100)
    assert classify_osm_feature({"highway": "primary", "name": "Bannimantapa Road"}) == ("road", 70)
    assert classify_osm_feature({"amenity": "hospital", "name": "JSS Hospital"}) == ("hospital", 90)


def test_build_place_documents_filters_outside_polygon():
    poly = shape(DEFAULT_MYSURU_POLYGON)
    elements = [
        {
            "type": "node",
            "id": 1001,
            "lat": 12.3052,
            "lon": 76.6552,
            "tags": {"name": "Mysore Palace", "name:kn": "ಮೈಸೂರು ಅರಮನೆ", "historic": "castle"},
        },
        {
            "type": "node",
            "id": 2002,
            "lat": 12.9716,
            "lon": 77.5946,
            "tags": {"name": "Bengaluru", "place": "city"},
        },
    ]
    docs, stats = build_place_documents(elements, poly, datetime.now(timezone.utc))
    assert len(docs) == 1
    assert docs[0]["osm_key"] == "node/1001"
    assert docs[0]["source"] == "openstreetmap"
    assert docs[0]["license"] == "ODbL-1.0"
    assert stats["skipped_outside_polygon"] == 1
