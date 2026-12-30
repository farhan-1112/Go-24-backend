"""One-off OpenStreetMap gazetteer builder for Mysuru (Overpass API -> MongoDB `places`).

Usage:
    python -m scripts.build_gazetteer --dry-run
    python -m scripts.build_gazetteer
    python -m scripts.build_gazetteer --from-cache
    python -m scripts.build_gazetteer --refresh
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import pymongo
from shapely.geometry import Point, shape

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.core.place_normalization import (
    classify_osm_feature,
    expand_mysuru_variants,
    normalize_place_text,
)
from app.db.indexes import create_complaints_indexes
from app.db.mongo import close_mongo_connection, get_complaints_db
from app.services.geofence_service import DEFAULT_MYSURU_POLYGON

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("go24.gazetteer")

OVERPASS_ENDPOINT = "https://overpass-api.de/api/interpreter"
RAW_CACHE_PATH = Path(__file__).resolve().parent.parent / ".cache" / "overpass" / "mysuru_places_raw.json"
USER_AGENT = "Go24-Mysuru-Gazetteer-Builder/0.2 (contact: engineering@go24.in)"

# Single bounded Overpass query inside the existing Mysuru polygon bounding box:
# south=12.2300, west=76.5700, north=12.3850, east=76.7450
MYSURU_OVERPASS_QUERY = """
[out:json][timeout:90][bbox:12.23,76.57,12.385,76.745];
(
  nwr["place"]["name"];
  nwr["highway"]["name"];
  nwr["amenity"~"hospital|clinic|school|college|university|bus_station|marketplace|place_of_worship|police|townhall|library|post_office"]["name"];
  nwr["highway"="bus_stop"]["name"];
  nwr["railway"~"station|halt"]["name"];
  nwr["tourism"~"attraction|museum|zoo|viewpoint"]["name"];
  nwr["historic"]["name"];
  nwr["leisure"~"park|garden"]["name"];
  nwr["shop"="mall"]["name"];
  nwr["office"="government"]["name"];
  nwr["landuse"~"residential|commercial|retail"]["name"];
);
out center tags;
""".strip()


async def fetch_overpass_elements(use_cache: bool = True, refresh: bool = False) -> Dict[str, Any]:
    """Fetches raw Overpass JSON once or reads from gitignored local cache."""
    if use_cache and not refresh and RAW_CACHE_PATH.exists():
        logger.info("Loading cached Overpass response from %s", RAW_CACHE_PATH)
        with RAW_CACHE_PATH.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    logger.info("Querying Overpass API (%s) with single bounded Mysuru query...", OVERPASS_ENDPOINT)
    headers = {"User-Agent": USER_AGENT}
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            OVERPASS_ENDPOINT,
            data={"data": MYSURU_OVERPASS_QUERY},
            headers=headers,
        )
        resp.raise_for_status()
        payload = resp.json()

    RAW_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RAW_CACHE_PATH.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    logger.info("Saved raw Overpass extract (%d elements) to %s", len(payload.get("elements", [])), RAW_CACHE_PATH)
    return payload


def extract_coords(el: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    """Extracts (lat, lng) center coordinate from an OSM node, way, or relation element."""
    if "lat" in el and "lon" in el:
        return float(el["lat"]), float(el["lon"])
    center = el.get("center")
    if isinstance(center, dict) and "lat" in center and "lon" in center:
        return float(center["lat"]), float(center["lon"])
    return None


def extract_alt_names(tags: Dict[str, str], primary_name: str) -> List[str]:
    """Collects alternative/short/English names from OSM tags."""
    candidates: List[str] = []
    for key in ("name:en", "alt_name", "short_name", "old_name", "official_name", "loc_name"):
        raw = tags.get(key)
        if not raw:
            continue
        for part in raw.split(";"):
            val = part.strip()
            if val and val.lower() != primary_name.lower() and val not in candidates:
                candidates.append(val)
    return candidates


async def load_mysuru_polygon(db) -> Any:
    """Loads authoritative Mysuru boundary from service_areas or falls back to default."""
    area = await db.service_areas.find_one({"code": "mysuru"}) if db is not None else None
    poly_data = (area or {}).get("polygon") or DEFAULT_MYSURU_POLYGON
    return shape(poly_data)


def build_place_documents(
    elements: List[Dict[str, Any]],
    polygon_shape: Any,
    import_date: datetime,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Filters OSM elements by the Mysuru polygon and builds normalized MongoDB documents."""
    docs: List[Dict[str, Any]] = []
    stats = {
        "raw_elements": len(elements),
        "skipped_no_coords": 0,
        "skipped_no_name": 0,
        "skipped_outside_polygon": 0,
        "kept_inside_polygon": 0,
    }
    by_type: Dict[str, int] = {}

    for el in elements:
        tags = el.get("tags") or {}
        raw_name = (tags.get("name:en") or tags.get("name") or "").strip()
        if not raw_name:
            stats["skipped_no_name"] += 1
            continue

        coords = extract_coords(el)
        if coords is None:
            stats["skipped_no_coords"] += 1
            continue

        lat, lng = coords
        pt = Point(lng, lat)
        if not (polygon_shape.contains(pt) or polygon_shape.touches(pt)):
            stats["skipped_outside_polygon"] += 1
            continue

        osm_type = el.get("type", "node")
        osm_id = int(el["id"])
        osm_key = f"{osm_type}/{osm_id}"

        display_name = (tags.get("name:en") or tags.get("name") or raw_name).strip()
        # Keep local 'name' if 'name:en' was equal/absent; also store 'name' tag in alt_names if Kannada was in 'name'
        osm_default_name = (tags.get("name") or "").strip()
        name_kn = (tags.get("name:kn") or "").strip()
        if not name_kn and osm_default_name and any("\u0C80" <= c <= "\u0CFF" for c in osm_default_name):
            name_kn = osm_default_name

        alt_names = extract_alt_names(tags, display_name)
        if osm_default_name and osm_default_name.lower() != display_name.lower() and osm_default_name not in alt_names:
            alt_names.append(osm_default_name)

        place_type, weight = classify_osm_feature(tags)
        variants, tokens = expand_mysuru_variants(display_name, alt_names=alt_names, name_kn=name_kn)

        pincode = (tags.get("addr:postcode") or tags.get("postal_code") or "").strip()
        if not (len(pincode) == 6 and pincode.isdigit()):
            pincode = ""

        locality_hint = (
            tags.get("addr:suburb")
            or tags.get("addr:neighbourhood")
            or tags.get("addr:quarter")
            or (display_name if place_type == "locality" else "")
        ).strip()

        doc: Dict[str, Any] = {
            "osm_id": osm_id,
            "osm_type": osm_type,
            "osm_key": osm_key,
            "name": display_name,
            "name_kn": name_kn,
            "alt_names": alt_names,
            "normalized_name": normalize_place_text(display_name),
            "variants": variants,
            "tokens": tokens,
            "type": place_type,
            "locality": locality_hint,
            "pincode": pincode,
            "location": {
                "type": "Point",
                "coordinates": [round(lng, 6), round(lat, 6)],
            },
            "priority_weight": weight,
            "source": "openstreetmap",
            "license": "ODbL-1.0",
            "import_date": import_date,
        }
        docs.append(doc)
        stats["kept_inside_polygon"] += 1
        by_type[place_type] = by_type.get(place_type, 0) + 1

    for k, v in sorted(by_type.items()):
        stats[f"type_{k}"] = v

    return docs, stats


async def run_builder(dry_run: bool, from_cache: bool, refresh: bool) -> None:
    import_date = datetime.now(timezone.utc)
    payload = await fetch_overpass_elements(use_cache=True if from_cache or not refresh else False, refresh=refresh)

    db = None if dry_run else get_complaints_db()
    try:
        polygon_shape = await load_mysuru_polygon(db)
        docs, stats = build_place_documents(payload.get("elements", []), polygon_shape, import_date)

        print("\n=== Go-24 Mysuru Gazetteer Extract Summary ===")
        for k, v in stats.items():
            print(f"  {k}: {v}")

        with_kn = sum(1 for d in docs if d.get("name_kn"))
        with_pin = sum(1 for d in docs if d.get("pincode"))
        print(f"  with_kannada_name: {with_kn} ({(100 * with_kn / max(1, len(docs))):.1f}%)")
        print(f"  with_pincode: {with_pin} ({(100 * with_pin / max(1, len(docs))):.1f}%)")

        if dry_run:
            print("\nDry run enabled; no database writes performed.")
            return

        await create_complaints_indexes(db)
        ops = [
            pymongo.UpdateOne({"osm_key": d["osm_key"]}, {"$set": d}, upsert=True)
            for d in docs
        ]
        if ops:
            chunk_size = 500
            for idx in range(0, len(ops), chunk_size):
                await db.places.bulk_write(ops[idx : idx + chunk_size], ordered=False)

        await db.dataset_metadata.update_one(
            {"code": "osm_mysuru_places"},
            {
                "$set": {
                    "code": "osm_mysuru_places",
                    "source": "OpenStreetMap contributors",
                    "attribution": "© OpenStreetMap contributors",
                    "license": "ODbL-1.0",
                    "license_url": "https://www.openstreetmap.org/copyright",
                    "import_date": import_date,
                    "overpass_endpoint": OVERPASS_ENDPOINT,
                    "query": MYSURU_OVERPASS_QUERY,
                    "stats": stats,
                }
            },
            upsert=True,
        )
        print(f"\nUpserted {len(docs)} places into {db.name}.places cleanly.")
    finally:
        if not dry_run:
            await close_mongo_connection()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Mysuru OpenStreetMap place gazetteer.")
    parser.add_argument("--dry-run", action="store_true", help="Print counts without writing to MongoDB.")
    parser.add_argument("--from-cache", action="store_true", help="Read raw Overpass JSON from local cache.")
    parser.add_argument("--refresh", action="store_true", help="Force re-fetch from Overpass API.")
    args = parser.parse_args()

    asyncio.run(run_builder(dry_run=args.dry_run, from_cache=args.from_cache, refresh=args.refresh))


if __name__ == "__main__":
    main()
