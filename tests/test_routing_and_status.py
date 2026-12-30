import pytest

from app.db.seed import seed_database
from app.services.routing_service import RoutingService
from app.services.status_workflow import validate_status_transition


@pytest.fixture(autouse=True)
async def seed_env(auth_database, complaints_database):
    await seed_database(auth_database, complaints_database)


@pytest.mark.asyncio
async def test_routing_service(complaints_database):
    routing = RoutingService()

    # Pothole routes to ROADS
    roads = await routing.route_complaint("pothole")
    assert roads["code"] == "ROADS"

    # Garbage routes to SANITATION
    sanitation = await routing.route_complaint("garbage")
    assert sanitation["code"] == "SANITATION"

    # Unknown category falls back to ADMIN_UNASSIGNED
    unassigned = await routing.route_complaint("stray_cattle")
    assert unassigned["code"] == "ADMIN_UNASSIGNED"


def test_status_workflow_transitions():
    # Valid transitions
    ok, err = validate_status_transition("submitted", "under_review")
    assert ok is True and err is None

    ok, err = validate_status_transition("under_review", "in_progress")
    assert ok is True and err is None

    ok, err = validate_status_transition("in_progress", "resolved")
    assert ok is True and err is None

    ok, err = validate_status_transition("resolved", "reopened")
    assert ok is True and err is None

    ok, err = validate_status_transition("reopened", "under_review")
    assert ok is True and err is None

    # Invalid transitions
    ok, err = validate_status_transition("submitted", "resolved")
    assert ok is False
    assert "Invalid transition" in err

    ok, err = validate_status_transition("closed", "in_progress")
    assert ok is False

    # Rejection requires reason
    ok, err = validate_status_transition("submitted", "rejected", note="")
    assert ok is False
    assert "requires an explanatory note" in err

    ok, err = validate_status_transition("submitted", "rejected", note="Duplicate report")
    assert ok is True
