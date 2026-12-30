import asyncio
import logging
from typing import Optional

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.config import settings
from app.core.logging import setup_logging
from app.core.security import hash_password
from app.db.indexes import init_indexes
from app.db.mongo import get_auth_db, get_complaints_db
from app.repositories.department_repository import DepartmentRepository
from app.repositories.officer_repository import OfficerRepository
from app.repositories.service_area_repository import ServiceAreaRepository

logger = logging.getLogger("go24.seed")

# WARNING: This placeholder pincode list must be verified against official data before launch.
# Sourced from standard Mysuru postal division pin codes (570001 - 570030).
MYSURU_PLACEHOLDER_PINCODES = [f"5700{i:02d}" for i in range(1, 31)]


async def seed_database(
    auth_db: Optional[AsyncIOMotorDatabase] = None,
    complaints_db: Optional[AsyncIOMotorDatabase] = None,
) -> None:
    """Idempotently seeds admin, initial department officers, departments and service areas."""
    auth_database = auth_db if auth_db is not None else get_auth_db()
    complaints_database = complaints_db if complaints_db is not None else get_complaints_db()

    # Ensure indexes exist
    await init_indexes(auth_database, complaints_database)

    dept_repo = DepartmentRepository(complaints_database)
    service_area_repo = ServiceAreaRepository(complaints_database)
    officer_repo = OfficerRepository(auth_database)

    # 1. Seed Departments
    logger.info("Seeding departments...")
    await dept_repo.upsert_department(
        code="ROADS",
        name="Roads & Potholes (Mysuru)",
        categories=["pothole"],
        email=settings.ROADS_OFFICER_EMAIL,
        active=True,
    )
    await dept_repo.upsert_department(
        code="SANITATION",
        name="Garbage Collection (Mysuru)",
        categories=["garbage"],
        email=settings.SANITATION_OFFICER_EMAIL,
        active=True,
    )
    await dept_repo.upsert_department(
        code="ADMIN_UNASSIGNED",
        name="Unassigned Civic Inquiries",
        categories=["any"],
        email=settings.ADMIN_FALLBACK_EMAIL,
        active=True,
    )

    # 2. Seed Service Area (Mysuru)
    logger.info("Seeding Mysuru service area...")
    # Sourced from approximate Mysuru corporation bounds
    mysuru_bounds = {
        "north": 12.3850,
        "south": 12.2300,
        "east": 76.7450,
        "west": 76.5700,
    }
    # PLACEHOLDER: This polygon is an approximate bounding polygon for central Mysuru City.
    # It MUST be replaced with official survey GeoJSON boundary data before municipal launch.
    # Coordinates are [longitude, latitude] per GeoJSON standard.
    mysuru_polygon = {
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
    await service_area_repo.upsert_service_area(
        code="mysuru",
        name="Mysuru City",
        pincodes=MYSURU_PLACEHOLDER_PINCODES,
        polygon=mysuru_polygon,
        bounds=mysuru_bounds,
    )

    # 3. Seed First Admin Account
    admin_email = settings.FIRST_ADMIN_EMAIL.lower()
    existing_admin = await officer_repo.get_by_email(admin_email)
    admin_id = None
    if not existing_admin:
        logger.info("Creating initial admin account (%s)...", admin_email)
        admin_doc = await officer_repo.create_officer(
            name="System Administrator",
            email=admin_email,
            password_hash=hash_password(settings.FIRST_ADMIN_PASSWORD),
            department_id="ADMIN_UNASSIGNED",
            role="admin",
        )
        admin_id = admin_doc["_id"]
    else:
        admin_id = str(existing_admin["_id"])
        logger.info("Admin account (%s) already exists.", admin_email)

    # 4. Seed Roads Officer
    roads_email = settings.ROADS_OFFICER_EMAIL.lower()
    existing_roads = await officer_repo.get_by_email(roads_email)
    if not existing_roads:
        logger.info("Creating Roads Officer account (%s)...", roads_email)
        await officer_repo.create_officer(
            name="Mysuru Roads Officer",
            email=roads_email,
            password_hash=hash_password(settings.ROADS_OFFICER_PASSWORD),
            department_id="ROADS",
            role="officer",
            created_by=admin_id,
        )
    else:
        logger.info("Roads Officer account (%s) already exists.", roads_email)

    # 5. Seed Sanitation Officer
    sanitation_email = settings.SANITATION_OFFICER_EMAIL.lower()
    existing_sanitation = await officer_repo.get_by_email(sanitation_email)
    if not existing_sanitation:
        logger.info("Creating Sanitation Officer account (%s)...", sanitation_email)
        await officer_repo.create_officer(
            name="Mysuru Sanitation Officer",
            email=sanitation_email,
            password_hash=hash_password(settings.SANITATION_OFFICER_PASSWORD),
            department_id="SANITATION",
            role="officer",
            created_by=admin_id,
        )
    else:
        logger.info("Sanitation Officer account (%s) already exists.", sanitation_email)

    logger.info("Database seeding completed successfully.")


async def main() -> None:
    setup_logging()
    await seed_database()


if __name__ == "__main__":
    asyncio.run(main())
