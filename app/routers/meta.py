from typing import Optional

from fastapi import APIRouter, Depends, Query, Request, Response
from shapely.geometry import Polygon as ShapelyPolygon

from app.core.config import settings
from app.core.errors import RateLimitException
from app.core.rate_limit import SlidingWindowRateLimiter
from app.models.meta import (
    PlaceSearchResponse,
    PublicStatsResponse,
    ReverseGeocodeResponse,
    ServiceAreaResponse,
)
from app.repositories.service_area_repository import ServiceAreaRepository
from app.services.geofence_service import (
    DEFAULT_MYSURU_POLYGON,
    GeofenceService,
    get_geofence_service,
)
from app.services.place_service import PlaceService
from app.services.public_stats_service import (
    PublicStatsService,
    public_stats_rate_limiter,
)

router = APIRouter(prefix="/api/v1/meta", tags=["Metadata"])

place_search_rate_limiter = SlidingWindowRateLimiter(
    max_requests=settings.PLACE_SEARCH_RATE_LIMIT_PER_MIN,
    window_seconds=60,
)
reverse_geocode_rate_limiter = SlidingWindowRateLimiter(
    max_requests=settings.REVERSE_GEOCODE_RATE_LIMIT_PER_MIN,
    window_seconds=60,
)


def get_service_area_repo() -> ServiceAreaRepository:
    return ServiceAreaRepository()


def get_place_service() -> PlaceService:
    return PlaceService()


def _to_leaflet_boundary(polygon_geojson: dict) -> list[list[float]]:
    """Converts GeoJSON [lng, lat] exterior ring into simplified Leaflet [lat, lng] ring."""
    ring = (polygon_geojson.get("coordinates") or [[]])[0]
    if len(ring) < 4:
        return []
    poly = ShapelyPolygon(ring)
    simplified = poly.simplify(0.0005, preserve_topology=True)
    return [[round(c[1], 5), round(c[0], 5)] for c in simplified.exterior.coords]


@router.get("/service-area", response_model=ServiceAreaResponse)
async def get_service_area_metadata(
    service_area_repo: ServiceAreaRepository = Depends(get_service_area_repo),
):
    """Returns the Mysuru service area bounds, center, simplified Leaflet boundary, and pincode allow-list."""
    area = await service_area_repo.get_by_code("mysuru")
    bounds = (
        area.get("bounds")
        if area and area.get("bounds")
        else {
            "north": 12.3850,
            "south": 12.2300,
            "east": 76.7450,
            "west": 76.5700,
        }
    )
    polygon = (area.get("polygon") if area and area.get("polygon") else None) or DEFAULT_MYSURU_POLYGON
    pincodes = area.get("pincodes", []) if area else []

    center_lat = (bounds.get("north", 12.3850) + bounds.get("south", 12.2300)) / 2.0
    center_lng = (bounds.get("east", 76.7450) + bounds.get("west", 76.5700)) / 2.0

    return ServiceAreaResponse(
        code=area.get("code", "mysuru") if area else "mysuru",
        name=area.get("name", "Mysuru City") if area else "Mysuru City",
        center={"lat": round(center_lat, 6), "lng": round(center_lng, 6)},
        bounds=bounds,
        default_zoom=12,
        boundary=_to_leaflet_boundary(polygon),
        pincodes=pincodes,
    )


@router.get("/places/search", response_model=PlaceSearchResponse)
async def search_mysuru_places(
    request: Request,
    q: str = Query(..., min_length=1, max_length=100, description="Place search query"),
    lat: Optional[float] = Query(None, ge=-90.0, le=90.0, description="Optional bias latitude"),
    lng: Optional[float] = Query(None, ge=-180.0, le=180.0, description="Optional bias longitude"),
    limit: int = Query(8, ge=1, le=8, description="Max suggestions (capped at 8)"),
    place_service: PlaceService = Depends(get_place_service),
) -> PlaceSearchResponse:
    """Searches Mysuru OSM places stored in MongoDB without invoking external autocomplete APIs."""
    client_ip = request.client.host if request.client else "unknown"
    if not place_search_rate_limiter.is_allowed(client_ip):
        raise RateLimitException(
            retry_after=60,
            code="RATE_LIMIT_EXCEEDED",
            message="Too many place search requests. Please try again shortly.",
        )

    result = await place_service.search_places(query=q, lat=lat, lng=lng, limit=limit)
    return PlaceSearchResponse(**result)


@router.get("/reverse-geocode", response_model=ReverseGeocodeResponse)
async def reverse_geocode_coordinate(
    request: Request,
    lat: float = Query(..., ge=-90.0, le=90.0, description="Latitude"),
    lng: float = Query(..., ge=-180.0, le=180.0, description="Longitude"),
    place_service: PlaceService = Depends(get_place_service),
    geofence_service: GeofenceService = Depends(get_geofence_service),
) -> ReverseGeocodeResponse:
    """Reverse-looks up a coordinate inside Mysuru using the local OSM gazetteer."""
    client_ip = request.client.host if request.client else "unknown"
    if not reverse_geocode_rate_limiter.is_allowed(client_ip):
        raise RateLimitException(
            retry_after=60,
            code="RATE_LIMIT_EXCEEDED",
            message="Too many reverse lookup requests. Please try again shortly.",
        )

    is_inside = await geofence_service.is_inside_mysuru(lat, lng)
    if not is_inside:
        return ReverseGeocodeResponse(
            inside_service_area=False,
            locality="",
            city="Mysuru",
            pincode="",
            pincode_in_allow_list=False,
            geocode_status="outside_bounds",
            source="geofence",
        )

    geo = await place_service.reverse_geocode(lat, lng)
    return ReverseGeocodeResponse(**geo)


def get_public_stats_service() -> PublicStatsService:
    return PublicStatsService()


@router.get("/public-stats", response_model=PublicStatsResponse)
async def get_public_stats(
    request: Request,
    response: Response,
    stats_service: PublicStatsService = Depends(get_public_stats_service),
) -> PublicStatsResponse:
    """Returns threshold-gated, anonymized aggregate platform statistics for the public landing page."""
    client_ip = request.client.host if request.client else "unknown"
    public_stats_rate_limiter.check(client_ip)

    result = await stats_service.get_public_stats()
    ttl = max(0, settings.PUBLIC_STATS_CACHE_TTL_SECONDS)
    response.headers["Cache-Control"] = f"public, max-age={ttl}"
    return result
