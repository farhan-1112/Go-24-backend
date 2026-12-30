import pytest

from app.core.config import settings
from app.core.security import verify_password
from app.db.seed import MYSURU_PLACEHOLDER_PINCODES, seed_database
from app.repositories.department_repository import DepartmentRepository
from app.repositories.officer_repository import OfficerRepository
from app.repositories.service_area_repository import ServiceAreaRepository


@pytest.mark.asyncio
async def test_seed_database_on_empty_db(mock_mongo):
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    complaints_db = mock_mongo[settings.MONGO_DB_COMPLAINTS]

    # Run seed script
    await seed_database(auth_db, complaints_db)

    # 1. Verify Admin
    officer_repo = OfficerRepository(auth_db)
    admin = await officer_repo.get_by_email(settings.FIRST_ADMIN_EMAIL)
    assert admin is not None
    assert admin["role"] == "admin"
    assert verify_password(admin["password_hash"], settings.FIRST_ADMIN_PASSWORD)

    # 2. Verify Officers
    roads_officer = await officer_repo.get_by_email(settings.ROADS_OFFICER_EMAIL)
    assert roads_officer is not None
    assert roads_officer["role"] == "officer"
    assert roads_officer["department_id"] == "ROADS"
    assert verify_password(roads_officer["password_hash"], settings.ROADS_OFFICER_PASSWORD)

    sanitation_officer = await officer_repo.get_by_email(settings.SANITATION_OFFICER_EMAIL)
    assert sanitation_officer is not None
    assert sanitation_officer["role"] == "officer"
    assert sanitation_officer["department_id"] == "SANITATION"

    # 3. Verify Departments
    dept_repo = DepartmentRepository(complaints_db)
    depts = await dept_repo.list_active()
    codes = {d["code"] for d in depts}
    assert "ROADS" in codes
    assert "SANITATION" in codes
    assert "ADMIN_UNASSIGNED" in codes

    # 4. Verify Service Area and Pincodes
    service_area_repo = ServiceAreaRepository(complaints_db)
    area = await service_area_repo.get_by_code("mysuru")
    assert area is not None
    assert set(area["pincodes"]) == set(MYSURU_PLACEHOLDER_PINCODES)
    assert await service_area_repo.is_pincode_allowed("570001")
    assert not await service_area_repo.is_pincode_allowed("560001")  # Bengaluru pincode

    # 5. Verify Idempotency - second run must not raise errors
    await seed_database(auth_db, complaints_db)
    admin_count = await auth_db.officers.count_documents(
        {"email": settings.FIRST_ADMIN_EMAIL.lower()}
    )
    assert admin_count == 1
