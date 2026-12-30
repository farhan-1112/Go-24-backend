import pytest

from app.core.utils import haversine_distance_meters
from app.services.geofence_service import GeofenceService


@pytest.mark.asyncio
async def test_geofence_inside_and_outside_mysuru():
    service = GeofenceService()

    # 1. Point inside central Mysuru (Kuvempunagar: 12.2850, 76.6350)
    assert await service.is_inside_mysuru(12.2850, 76.6350) is True

    # 2. Point inside Mysuru Palace (12.3052, 76.6552)
    assert await service.is_inside_mysuru(12.3052, 76.6552) is True

    # 3. Point outside: Bengaluru (12.9716, 77.5946)
    assert await service.is_inside_mysuru(12.9716, 77.5946) is False

    # 4. Point outside: Mandya (12.5238, 76.8986)
    assert await service.is_inside_mysuru(12.5238, 76.8986) is False

    # 5. Boundary coordinate (should be valid)
    assert await service.is_inside_mysuru(12.3000, 76.5700) is True

    # 6. Swapped coordinates (lat, lng swapped: 76.6350, 12.2850) is outside
    assert await service.is_inside_mysuru(76.6350, 12.2850) is False


def test_haversine_distance():
    # Same point should be 0 meters
    p1 = (12.3052, 76.6552)
    assert haversine_distance_meters(p1, p1) == 0.0

    # Symmetry
    p2 = (12.2850, 76.6350)
    d1 = haversine_distance_meters(p1, p2)
    d2 = haversine_distance_meters(p2, p1)
    assert abs(d1 - d2) < 0.001
    assert 2000.0 < d1 < 4000.0  # Approx 3 km apart
