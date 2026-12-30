import logging
from typing import Any, Optional

from shapely.geometry import Point, shape

from app.repositories.service_area_repository import ServiceAreaRepository

logger = logging.getLogger("go24.geofence")

# Rough fallback polygon for Mysuru City if not yet loaded from DB
# [lng, lat] GeoJSON ordering
DEFAULT_MYSURU_POLYGON = {
    "type": "Polygon",
    "coordinates": [
        [
            [76.5700, 12.3000],
            [76.5900, 12.3700],
            [76.6400, 12.3850],
            [76.7200, 12.3700],
            [76.7450, 12.3100],
            [76.7300, 12.2400],
            [76.6500, 12.2300],
            [76.5800, 12.2500],
            [76.5700, 12.3000],
        ]
    ],
}


class GeofenceService:
    """Manages spatial boundary containment for the Mysuru municipal service area."""

    def __init__(self, service_area_repo: Optional[ServiceAreaRepository] = None):
        self._repo = service_area_repo if service_area_repo is not None else ServiceAreaRepository()
        self._polygon_shape = None
        self._cached_version = None

    async def _load_polygon(self) -> Any:
        try:
            area_doc = await self._repo.get_by_code("mysuru")
            polygon_data = area_doc.get("polygon") if area_doc else None
            if polygon_data and polygon_data.get("coordinates"):
                return shape(polygon_data)
        except Exception as exc:
            logger.warning("Could not load polygon from database; using fallback: %s", exc)

        return shape(DEFAULT_MYSURU_POLYGON)

    async def is_inside_mysuru(self, lat: float, lng: float) -> bool:
        """Evaluates whether given (lat, lng) point is contained inside the Mysuru boundary.

        Note: GeoJSON coordinates are [longitude, latitude].
        """
        if self._polygon_shape is None:
            self._polygon_shape = await self._load_polygon()

        # Point in Shapely uses (x, y) = (lng, lat)
        pt = Point(lng, lat)
        return bool(self._polygon_shape.contains(pt) or self._polygon_shape.touches(pt))

    async def refresh_polygon(self) -> None:
        """Forces a reload of the service area boundary from the database."""
        self._polygon_shape = await self._load_polygon()


_geofence_instance = None


def get_geofence_service() -> GeofenceService:
    global _geofence_instance
    if _geofence_instance is None:
        _geofence_instance = GeofenceService()
    return _geofence_instance
