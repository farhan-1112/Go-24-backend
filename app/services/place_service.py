import asyncio
import difflib
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.prepared import prep

from app.core.config import settings
from app.core.place_normalization import (
    expand_mysuru_variants,
    normalize_place_text,
    strip_control_chars,
)
from app.core.utils import haversine_distance_meters
from app.db.mongo import get_complaints_db
from app.repositories.service_area_repository import ServiceAreaRepository
from app.services.geofence_service import (
    DEFAULT_MYSURU_POLYGON,
    GeofenceService,
    get_geofence_service,
)

logger = logging.getLogger("go24.place_service")

_EARTH_RADIUS_METERS = 6371000.0
_CACHE_TTL_SECONDS = 3600
_MAX_CACHE_ENTRIES = 2048

_REVERSE_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_PHOTON_CACHE: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}

# Enforces Nominatim's strict max 1 req/s global rate limit when the optional fallback is enabled
_NOMINATIM_LOCK = asyncio.Lock()
_LAST_NOMINATIM_TS = 0.0

_MYSURU_DEFAULT_CENTER = (12.305656, 76.657120)
_MYSURU_DEFAULT_BBOX = (76.5700, 12.2300, 76.7450, 12.3850)  # min_lng, min_lat, max_lng, max_lat

_OUTSIDE_MYSURU_TERMS = {
    "bengaluru",
    "bangalore",
    "nanjangud",
    "nanjangudu",
    "mandya",
    "srirangapatna",
    "hunsur",
    "krishnarajasagara",
    "krs",
    "brindavan gardens",
    "madikeri",
    "kodagu",
    "chamarajanagar",
    "hassan",
    "mangaluru",
    "mangalore",
    "tumakuru",
    "tumkur",
    "ramanagara",
    "hootagalli",
    "bogadi",
}


def clear_place_caches() -> None:
    """Clears in-memory reverse-geocode and Photon fallback caches (used in tests)."""
    _REVERSE_CACHE.clear()
    _PHOTON_CACHE.clear()


def _prune_cache(cache: Dict[str, Any]) -> None:
    if len(cache) >= _MAX_CACHE_ENTRIES:
        oldest_key = next(iter(cache))
        cache.pop(oldest_key, None)


def _extract_lat_lng(doc: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    coords = (doc.get("location") or {}).get("coordinates") or []
    if len(coords) != 2:
        return None
    lng, lat = float(coords[0]), float(coords[1])
    return lat, lng


class PlaceService:
    """Mysuru-only place search and reverse-lookup service backed by OpenStreetMap places in MongoDB."""

    def __init__(
        self,
        geofence_service: Optional[GeofenceService] = None,
        service_area_repo: Optional[ServiceAreaRepository] = None,
        db: Any = None,
    ):
        self.geofence = geofence_service or get_geofence_service()
        self.service_area_repo = service_area_repo or ServiceAreaRepository(db=db)
        self._db = db

    def _get_db(self) -> Any:
        return self._db if self._db is not None else get_complaints_db()

    async def _get_prepared_polygon(self):
        area = await self.service_area_repo.get_by_code("mysuru")
        poly_geo = (
            (area.get("polygon") if area and area.get("polygon") else None)
            or DEFAULT_MYSURU_POLYGON
        )
        return prep(ShapelyPolygon((poly_geo.get("coordinates") or [[]])[0]))

    def _build_user_agent(self) -> str:
        email = settings.GEOCODER_CONTACT_EMAIL.strip()
        base = settings.GEOCODER_USER_AGENT.strip() or "Go24-Mysuru/0.2"
        if email:
            return f"{base} (+mailto:{email})"
        return base

    async def search_places(
        self,
        query: str,
        lat: Optional[float] = None,
        lng: Optional[float] = None,
        limit: int = 8,
    ) -> Dict[str, Any]:
        """Searches local OSM places inside Mysuru, ranking by match quality, place type, and proximity."""
        safe_limit = max(1, min(limit, 8))
        raw_clean = strip_control_chars(query or "").strip()
        norm_q = normalize_place_text(raw_clean)

        if len(norm_q) < 2 or len(raw_clean) > 100:
            return {
                "query": raw_clean,
                "places": [],
                "total": 0,
                "outside_service_area_hint": False,
            }

        # Reject/short-circuit raw NoSQL/operator characters that survive normalization
        if any(ch in raw_clean for ch in ("$", "{", "}")):
            return {
                "query": raw_clean,
                "places": [],
                "total": 0,
                "outside_service_area_hint": False,
            }

        # Exact queries naming outside cities/towns (e.g. "Bengaluru", "Nanjangud")
        # return a clear empty/not-in-Mysuru state rather than highway segments inside Mysuru.
        if norm_q in _OUTSIDE_MYSURU_TERMS:
            return {
                "query": raw_clean,
                "places": [],
                "total": 0,
                "outside_service_area_hint": True,
            }

        bias_lat, bias_lng = (
            (lat, lng)
            if lat is not None and lng is not None
            else _MYSURU_DEFAULT_CENTER
        )

        db = self._get_db()
        collection = db.places

        query_variants, query_tokens = expand_mysuru_variants(norm_q)
        raw_tokens = [t for t in norm_q.split(" ") if t]
        compact_q = norm_q.replace(" ", "")

        or_clauses: List[Dict[str, Any]] = []
        for var in query_variants[:6]:
            escaped_var = re.escape(var)
            or_clauses.append({"normalized_name": {"$regex": f"^{escaped_var}"}})
            or_clauses.append({"variants": {"$regex": f"^{escaped_var}"}})

        if len(raw_tokens) == 1:
            escaped_tok = re.escape(raw_tokens[0])
            or_clauses.append({"tokens": {"$regex": f"^{escaped_tok}"}})
        else:
            or_clauses.append(
                {
                    "$and": [
                        {"tokens": {"$regex": f"^{re.escape(tok)}"}}
                        for tok in raw_tokens[:5]
                    ]
                }
            )
            if len(compact_q) >= 4:
                or_clauses.append({"tokens": {"$regex": f"^{re.escape(compact_q)}"}})

        # Expand synonym multi-word variants as token AND clauses too
        for tok in query_tokens[:4]:
            if len(tok) >= 4 and tok not in raw_tokens:
                or_clauses.append({"tokens": {"$regex": f"^{re.escape(tok)}"}})

        candidates = (
            await collection.find({"$or": or_clauses})
            .sort([("priority_weight", -1)])
            .to_list(length=150)
        )

        fuzzy_mode = False
        if len(candidates) < 3 and len(norm_q) >= 4:
            fuzzy_mode = True
            seen_keys = {c.get("osm_key") for c in candidates}
            broad_clauses: List[Dict[str, Any]] = []
            for tok in raw_tokens[:3]:
                if len(tok) >= 2:
                    broad_clauses.append({"tokens": {"$regex": f"^{re.escape(tok[:2])}"}})
            if broad_clauses:
                broad_docs = (
                    await collection.find({"$or": broad_clauses})
                    .sort([("priority_weight", -1)])
                    .to_list(length=250)
                )
                for doc in broad_docs:
                    if doc.get("osm_key") not in seen_keys:
                        candidates.append(doc)
                        seen_keys.add(doc.get("osm_key"))

            if len(candidates) < 25:
                top_docs = (
                    await collection.find({"priority_weight": {"$gte": 75}})
                    .sort([("priority_weight", -1)])
                    .to_list(length=250)
                )
                for doc in top_docs:
                    if doc.get("osm_key") not in seen_keys:
                        candidates.append(doc)
                        seen_keys.add(doc.get("osm_key"))

        # Load authoritative polygon once per request to avoid N+1 DB lookups on every candidate
        prepared_poly = await self._get_prepared_polygon()

        scored_items: List[Tuple[float, Dict[str, Any]]] = []
        for doc in candidates:
            coords = _extract_lat_lng(doc)
            if not coords:
                continue
            p_lat, p_lng = coords
            if not prepared_poly.covers(Point(p_lng, p_lat)):
                continue

            score = self._score_candidate(
                doc=doc,
                norm_q=norm_q,
                compact_q=compact_q,
                query_variants=query_variants,
                raw_tokens=raw_tokens,
                bias_lat=bias_lat,
                bias_lng=bias_lng,
                allow_fuzzy=fuzzy_mode,
            )
            if score <= 0:
                continue

            dist_m = haversine_distance_meters((bias_lat, bias_lng), (p_lat, p_lng))
            scored_items.append(
                (
                    score,
                    {
                        "id": str(doc.get("osm_key") or doc.get("_id") or ""),
                        "name": doc.get("name") or "",
                        "name_kn": doc.get("name_kn") or "",
                        "type": doc.get("type") or "landmark",
                        "locality": doc.get("locality") or "",
                        "pincode": doc.get("pincode") or "",
                        "lat": p_lat,
                        "lng": p_lng,
                        "distance_meters": round(dist_m, 1),
                        "source": doc.get("source") or "openstreetmap",
                    },
                )
            )

        # Deduplicate road segments or repeated OSM entities keeping the highest-scored instance
        scored_items.sort(key=lambda item: item[0], reverse=True)
        deduped: List[Dict[str, Any]] = []
        seen_names = set()
        for _, item in scored_items:
            dedup_key = (normalize_place_text(item["name"]), item["type"])
            if dedup_key in seen_names:
                continue
            seen_names.add(dedup_key)
            deduped.append(item)
            if len(deduped) >= safe_limit:
                break

        if settings.PHOTON_ENABLED and len(deduped) < 3 and len(norm_q) >= 3:
            photon_hits = await self._search_photon_fallback(
                norm_q=norm_q,
                bias_lat=bias_lat,
                bias_lng=bias_lng,
                limit=safe_limit - len(deduped),
            )
            for hit in photon_hits:
                dedup_key = (normalize_place_text(hit["name"]), hit["type"])
                if dedup_key not in seen_names:
                    seen_names.add(dedup_key)
                    deduped.append(hit)
                    if len(deduped) >= safe_limit:
                        break

        outside_hint = len(deduped) == 0 and (
            norm_q in _OUTSIDE_MYSURU_TERMS
            or any(term == norm_q for term in _OUTSIDE_MYSURU_TERMS)
        )

        return {
            "query": raw_clean,
            "places": deduped,
            "total": len(deduped),
            "outside_service_area_hint": outside_hint,
        }

    def _score_candidate(
        self,
        doc: Dict[str, Any],
        norm_q: str,
        compact_q: str,
        query_variants: List[str],
        raw_tokens: List[str],
        bias_lat: float,
        bias_lng: float,
        allow_fuzzy: bool,
    ) -> float:
        norm_name = doc.get("normalized_name") or normalize_place_text(doc.get("name") or "")
        variants: List[str] = doc.get("variants") or []
        tokens: List[str] = doc.get("tokens") or []

        match_score = 0.0
        if norm_name == norm_q or norm_name in query_variants:
            match_score = 1000.0
        elif any(v == norm_q or v in query_variants for v in variants):
            match_score = 860.0
        elif norm_name.startswith(norm_q):
            match_score = 640.0
        elif any(v.startswith(qv) for v in variants for qv in query_variants):
            match_score = 500.0
        elif len(raw_tokens) > 1 and all(
            any(tok.startswith(qt) for tok in tokens) for qt in raw_tokens
        ):
            match_score = 380.0
        elif len(compact_q) >= 4 and any(tok.startswith(compact_q) for tok in tokens):
            match_score = 340.0
        elif any(tok.startswith(qt) for tok in tokens for qt in raw_tokens):
            match_score = 220.0
        elif norm_q in norm_name or any(norm_q in v for v in variants):
            match_score = 150.0
        elif allow_fuzzy:
            best_ratio = difflib.SequenceMatcher(None, norm_q, norm_name).ratio()
            for v in variants[:8]:
                ratio = difflib.SequenceMatcher(None, norm_q, v).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
            if best_ratio < 0.72:
                return 0.0
            match_score = 120.0 * best_ratio
        else:
            return 0.0

        coords = _extract_lat_lng(doc)
        if not coords:
            return 0.0
        dist_m = haversine_distance_meters((bias_lat, bias_lng), coords)
        priority = float(doc.get("priority_weight", 60))
        prox_penalty = min(dist_m / 400.0, 35.0)
        enrichment_bonus = (4.0 if doc.get("pincode") else 0.0) + (2.0 if doc.get("name_kn") else 0.0)

        return match_score + (priority * 2.0) + enrichment_bonus - prox_penalty

    async def _search_photon_fallback(
        self,
        norm_q: str,
        bias_lat: float,
        bias_lng: float,
        limit: int,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []

        cache_key = f"{norm_q}|{round(bias_lat, 3)}|{round(bias_lng, 3)}"
        now = time.monotonic()
        cached = _PHOTON_CACHE.get(cache_key)
        if cached and (now - cached[0]) < _CACHE_TTL_SECONDS:
            return list(cached[1])[:limit]

        min_lng, min_lat, max_lng, max_lat = _MYSURU_DEFAULT_BBOX
        params = {
            "q": norm_q,
            "bbox": f"{min_lng},{min_lat},{max_lng},{max_lat}",
            "lat": f"{bias_lat:.6f}",
            "lon": f"{bias_lng:.6f}",
            "limit": str(min(10, max(limit * 2, 5))),
            "lang": "en",
        }
        headers = {"User-Agent": self._build_user_agent()}

        results: List[Dict[str, Any]] = []
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(
                    f"{settings.PHOTON_BASE_URL.rstrip('/')}/api/",
                    params=params,
                    headers=headers,
                )
            if resp.status_code != 200:
                logger.warning("Photon fallback HTTP %s", resp.status_code)
                return []

            features = resp.json().get("features") or []
            for feat in features:
                geom = feat.get("geometry") or {}
                coords = geom.get("coordinates") or []
                props = feat.get("properties") or {}
                if geom.get("type") != "Point" or len(coords) != 2:
                    continue
                f_lng, f_lat = float(coords[0]), float(coords[1])
                if not await self.geofence.is_inside_mysuru(f_lat, f_lng):
                    continue
                name = (props.get("name") or props.get("street") or props.get("district") or "").strip()
                if not name:
                    continue
                postcode = str(props.get("postcode") or "").strip()
                if not (len(postcode) == 6 and postcode.isdigit()):
                    postcode = ""
                dist_m = haversine_distance_meters((bias_lat, bias_lng), (f_lat, f_lng))
                results.append(
                    {
                        "id": f"photon:{props.get('osm_type', 'N')}/{props.get('osm_id', len(results))}",
                        "name": name,
                        "name_kn": "",
                        "type": str(props.get("osm_value") or "landmark"),
                        "locality": str(props.get("district") or props.get("suburb") or ""),
                        "pincode": postcode,
                        "lat": f_lat,
                        "lng": f_lng,
                        "distance_meters": round(dist_m, 1),
                        "source": "photon",
                    }
                )
                if len(results) >= limit:
                    break

            _prune_cache(_PHOTON_CACHE)
            _PHOTON_CACHE[cache_key] = (now, results)
        except Exception as exc:
            logger.warning("Photon fallback failed: %s", exc)
            return []

        return results

    async def reverse_geocode(self, lat: float, lng: float) -> Dict[str, Any]:
        """Resolves a coordinate inside Mysuru to the nearest locality, road, and allow-listed pincode."""
        if not await self.geofence.is_inside_mysuru(lat, lng):
            return {
                "inside_service_area": False,
                "locality": "",
                "city": "Mysuru",
                "pincode": "",
                "pincode_in_allow_list": False,
                "geocode_status": "outside_bounds",
                "nearest_place": None,
                "nearest_road": None,
                "source": "geofence",
            }

        cache_key = f"{round(lat, 5)}:{round(lng, 5)}"
        now = time.monotonic()
        cached = _REVERSE_CACHE.get(cache_key)
        if cached and (now - cached[0]) < _CACHE_TTL_SECONDS:
            return dict(cached[1])

        db = self._get_db()
        collection = db.places

        candidates: List[Dict[str, Any]] = []
        try:
            candidates = await collection.find(
                {
                    "location": {
                        "$geoWithin": {
                            "$centerSphere": [[lng, lat], 2500.0 / _EARTH_RADIUS_METERS]
                        }
                    }
                }
            ).to_list(length=300)
        except Exception:
            # mongomock-motor does not implement $geoWithin/$centerSphere
            candidates = await collection.find({}).to_list(length=5000)

        prepared_poly = await self._get_prepared_polygon()

        with_dist: List[Tuple[float, Dict[str, Any]]] = []
        for doc in candidates:
            coords = _extract_lat_lng(doc)
            if not coords:
                continue
            p_lat, p_lng = coords
            if not prepared_poly.covers(Point(p_lng, p_lat)):
                continue
            dist = haversine_distance_meters((lat, lng), (p_lat, p_lng))
            if dist <= 2500.0:
                with_dist.append((dist, doc))

        with_dist.sort(key=lambda pair: pair[0])

        nearest_locality_doc: Optional[Dict[str, Any]] = None
        nearest_road_doc: Optional[Dict[str, Any]] = None
        nearest_landmark_doc: Optional[Dict[str, Any]] = None
        candidate_pincode = ""

        for dist, doc in with_dist:
            p_type = doc.get("type") or ""
            if p_type == "locality" and dist <= 2000.0 and nearest_locality_doc is None:
                nearest_locality_doc = doc
            elif p_type == "road" and dist <= 250.0 and nearest_road_doc is None:
                nearest_road_doc = doc
            elif p_type != "road" and dist <= 500.0 and nearest_landmark_doc is None:
                nearest_landmark_doc = doc

            if not candidate_pincode and dist <= 1500.0 and doc.get("pincode"):
                candidate_pincode = str(doc.get("pincode")).strip()

        # Fallback to addr:suburb hint stored on nearby non-locality nodes if no locality node within 2km
        locality_name = ""
        if nearest_locality_doc is not None:
            locality_name = (nearest_locality_doc.get("name") or "").strip()
        else:
            for dist, doc in with_dist:
                if dist <= 1500.0 and doc.get("locality"):
                    locality_name = str(doc.get("locality")).strip()
                    break

        road_name = (nearest_road_doc.get("name") or "").strip() if nearest_road_doc else ""
        landmark_name = (
            (nearest_landmark_doc.get("name") or "").strip() if nearest_landmark_doc else ""
        )

        if road_name and locality_name:
            if locality_name.lower() in road_name.lower():
                formatted_locality = road_name
            else:
                formatted_locality = f"{road_name}, {locality_name}"
        elif road_name:
            formatted_locality = road_name
        elif locality_name:
            formatted_locality = locality_name
        elif landmark_name:
            formatted_locality = landmark_name
        elif with_dist:
            formatted_locality = (with_dist[0][1].get("name") or "").strip()
        else:
            formatted_locality = ""

        resolved_pincode = ""
        pincode_valid = False
        if candidate_pincode:
            if await self.service_area_repo.is_pincode_allowed(candidate_pincode):
                resolved_pincode = candidate_pincode
                pincode_valid = True

        source = "osm_local"
        if settings.NOMINATIM_REVERSE_ENABLED and (not formatted_locality or not resolved_pincode):
            nom_res = await self._reverse_nominatim_fallback(lat, lng)
            if nom_res:
                if not formatted_locality and nom_res.get("locality"):
                    formatted_locality = nom_res["locality"]
                if not resolved_pincode and nom_res.get("pincode"):
                    if await self.service_area_repo.is_pincode_allowed(nom_res["pincode"]):
                        resolved_pincode = nom_res["pincode"]
                        pincode_valid = True
                source = "nominatim_fallback"

        result = {
            "inside_service_area": True,
            "locality": formatted_locality,
            "city": "Mysuru",
            "pincode": resolved_pincode,
            "pincode_in_allow_list": pincode_valid,
            "geocode_status": "ok" if formatted_locality else "no_local_match",
            "nearest_place": locality_name or landmark_name or None,
            "nearest_road": road_name or None,
            "source": source,
        }

        _prune_cache(_REVERSE_CACHE)
        _REVERSE_CACHE[cache_key] = (now, result)
        return dict(result)

    async def _reverse_nominatim_fallback(
        self, lat: float, lng: float
    ) -> Optional[Dict[str, str]]:
        """Rate-limited (<= 1 req/s globally) Nominatim reverse lookup, disabled by default."""
        global _LAST_NOMINATIM_TS
        if not settings.GEOCODER_CONTACT_EMAIL.strip():
            logger.warning("NOMINATIM_REVERSE_ENABLED is true but GEOCODER_CONTACT_EMAIL is empty; skipping.")
            return None

        headers = {"User-Agent": self._build_user_agent()}
        params = {
            "format": "jsonv2",
            "lat": f"{lat:.6f}",
            "lon": f"{lng:.6f}",
            "zoom": "18",
            "addressdetails": "1",
        }

        try:
            async with _NOMINATIM_LOCK:
                elapsed = time.monotonic() - _LAST_NOMINATIM_TS
                if elapsed < 1.05:
                    await asyncio.sleep(1.05 - elapsed)
                _LAST_NOMINATIM_TS = time.monotonic()
                async with httpx.AsyncClient(timeout=4.0) as client:
                    resp = await client.get(
                        f"{settings.NOMINATIM_BASE_URL.rstrip('/')}/reverse",
                        params=params,
                        headers=headers,
                    )

            if resp.status_code != 200:
                logger.warning("Nominatim reverse fallback HTTP %s", resp.status_code)
                return None

            addr = resp.json().get("address") or {}
            road = (addr.get("road") or "").strip()
            suburb = (
                addr.get("suburb")
                or addr.get("neighbourhood")
                or addr.get("quarter")
                or addr.get("city_district")
                or ""
            ).strip()
            loc = f"{road}, {suburb}" if road and suburb and suburb.lower() not in road.lower() else (road or suburb)
            postcode = str(addr.get("postcode") or "").strip()
            if not (len(postcode) == 6 and postcode.isdigit()):
                postcode = ""
            return {"locality": loc, "pincode": postcode}
        except Exception as exc:
            logger.warning("Nominatim reverse fallback error: %s", exc)
            return None
