from datetime import datetime, timezone

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import settings
from app.core.security import create_access_token
from app.db.seed import seed_database
from app.main import create_app


@pytest.fixture
def app_instance(mock_mongo):
    return create_app()


@pytest.fixture
async def admin_client(app_instance, mock_mongo):
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    complaints_db = mock_mongo[settings.MONGO_DB_COMPLAINTS]
    await seed_database(auth_db, complaints_db)

    admin = await auth_db.officers.find_one({"role": "admin"})
    token = create_access_token(
        subject=str(admin["_id"]),
        role="admin",
        dept=admin.get("department_id", "ADMIN"),
    )

    transport = ASGITransport(app=app_instance)
    async with AsyncClient(
        transport=transport,
        base_url="http://testserver",
        headers={"Authorization": f"Bearer {token}"},
    ) as client:
        yield client, admin


@pytest.fixture
async def roads_officer_client(app_instance, mock_mongo):
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]
    complaints_db = mock_mongo[settings.MONGO_DB_COMPLAINTS]
    await seed_database(auth_db, complaints_db)

    officer = await auth_db.officers.find_one({"role": "officer", "department_id": "ROADS"})
    token = create_access_token(
        subject=str(officer["_id"]),
        role="officer",
        dept="ROADS",
    )

    transport = ASGITransport(app=app_instance)
    async with AsyncClient(
        transport=transport,
        base_url="http://testserver",
        headers={"Authorization": f"Bearer {token}"},
    ) as client:
        yield client, officer


@pytest.mark.asyncio
async def test_admin_officers_lifecycle(admin_client, mock_mongo):
    client, admin = admin_client
    auth_db = mock_mongo[settings.MONGO_DB_AUTH]

    # 1. List officers
    res = await client.get("/api/v1/admin/officers")
    assert res.status_code == 200
    data = res.json()
    assert "items" in data
    assert data["total"] >= 3  # Admin, Roads, Sanitation

    # 2. Create a new officer
    create_payload = {
        "name": "New Sanitation Inspector",
        "email": "inspector.sanitation@mysuru.gov.in",
        "password": "SecurePassword123!",
        "department_id": "SANITATION",
    }
    create_res = await client.post("/api/v1/admin/officers", json=create_payload)
    assert create_res.status_code == 201
    created_id = create_res.json()["id"]

    # 3. Guard: Admin cannot disable themselves
    self_disable_res = await client.patch(
        f"/api/v1/admin/officers/{admin['_id']}/status",
        json={"status": "disabled"},
    )
    assert self_disable_res.status_code == 403
    assert self_disable_res.json()["error"]["code"] == "CANNOT_DISABLE_SELF"

    # 4. Disable newly created officer
    disable_res = await client.patch(
        f"/api/v1/admin/officers/{created_id}/status",
        json={"status": "disabled"},
    )
    assert disable_res.status_code == 200
    assert disable_res.json()["status"] == "disabled"

    # Verify status in database
    from bson import ObjectId

    doc = await auth_db.officers.find_one({"_id": ObjectId(created_id)})
    assert doc["status"] == "disabled"

    # 5. Re-enable officer
    enable_res = await client.patch(
        f"/api/v1/admin/officers/{created_id}/status",
        json={"status": "active"},
    )
    assert enable_res.status_code == 200
    assert enable_res.json()["status"] == "active"

    # 6. Change department
    dept_res = await client.patch(
        f"/api/v1/admin/officers/{created_id}/department",
        json={"department_id": "ROADS"},
    )
    assert dept_res.status_code == 200
    assert dept_res.json()["department_id"] == "ROADS"


@pytest.mark.asyncio
async def test_admin_departments_management(admin_client):
    client, _ = admin_client

    # 1. List departments
    list_res = await client.get("/api/v1/admin/departments")
    assert list_res.status_code == 200
    depts = list_res.json()["items"]
    codes = {d["code"] for d in depts}
    assert "ROADS" in codes
    assert "SANITATION" in codes
    assert "ADMIN_UNASSIGNED" in codes

    # 2. Update department details
    upd_res = await client.patch(
        "/api/v1/admin/departments/ROADS",
        json={"name": "Roads & Bridges Division (MCC)", "email": "roads.updated@mysuru.gov.in"},
    )
    assert upd_res.status_code == 200
    assert upd_res.json()["department"]["name"] == "Roads & Bridges Division (MCC)"

    # 3. Guard: Cannot deactivate ADMIN_UNASSIGNED
    deact_res = await client.patch(
        "/api/v1/admin/departments/ADMIN_UNASSIGNED",
        json={"active": False},
    )
    assert deact_res.status_code == 422
    assert deact_res.json()["error"]["code"] == "CANNOT_DEACTIVATE_FALLBACK_DEPARTMENT"


@pytest.mark.asyncio
async def test_admin_complaints_and_reassignment(admin_client, mock_mongo):
    client, _ = admin_client
    complaints_db = mock_mongo[settings.MONGO_DB_COMPLAINTS]

    now = datetime.now(timezone.utc)
    # Create an unassigned complaint in db
    complaint_doc = {
        "tracking_id": "GO24-MYS-UN1234",
        "citizen_id": "0123456789abcdef01234567",
        "category": "other",
        "department_code": "ADMIN_UNASSIGNED",
        "description": "Fallen tree branch on 3rd cross road",
        "location": {"type": "Point", "coordinates": [76.65, 12.30]},
        "locality": "Kuvempunagar",
        "pincode": "570023",
        "status": "submitted",
        "severity": "medium",
        "severity_rank": 2,
        "category_mismatch": False,
        "upvotes": 0,
        "evidence": [{"key_public": "public/test.jpg", "trust_band": "high", "flags": []}],
        "status_history": [
            {"from": None, "to": "submitted", "by": "citizen", "role": "citizen", "note": "Filed", "at": now}
        ],
        "created_at": now,
        "updated_at": now,
    }
    await complaints_db.complaints.insert_one(complaint_doc)

    # 1. Query unassigned queue
    list_res = await client.get("/api/v1/admin/complaints?unassigned_only=true")
    assert list_res.status_code == 200
    items = list_res.json()["items"]
    assert any(c["tracking_id"] == "GO24-MYS-UN1234" for c in items)

    # 2. Reassign to ROADS
    reassign_res = await client.patch(
        "/api/v1/admin/complaints/GO24-MYS-UN1234/reassign",
        json={"new_department_code": "ROADS", "note": "Forwarding road obstacle to Roads division"},
    )
    assert reassign_res.status_code == 200
    assert reassign_res.json()["department_code"] == "ROADS"

    # Verify updated record and status_history
    updated = await complaints_db.complaints.find_one({"tracking_id": "GO24-MYS-UN1234"})
    assert updated["department_code"] == "ROADS"
    assert len(updated["status_history"]) == 2
    assert "ADMIN_UNASSIGNED" in updated["status_history"][-1]["from"]
    assert "ROADS" in updated["status_history"][-1]["to"]


@pytest.mark.asyncio
async def test_forward_to_other_agency(roads_officer_client, mock_mongo):
    client, _ = roads_officer_client
    complaints_db = mock_mongo[settings.MONGO_DB_COMPLAINTS]

    now = datetime.now(timezone.utc)
    # Create an in_progress road complaint
    complaint_doc = {
        "tracking_id": "GO24-MYS-RO9876",
        "citizen_id": "0123456789abcdef01234567",
        "category": "pothole",
        "department_code": "ROADS",
        "description": "Highway junction pothole",
        "location": {"type": "Point", "coordinates": [76.65, 12.30]},
        "locality": "Hebbal",
        "pincode": "570016",
        "status": "in_progress",
        "severity": "high",
        "severity_rank": 3,
        "category_mismatch": False,
        "upvotes": 1,
        "evidence": [{"key_public": "public/test.jpg", "trust_band": "high", "flags": []}],
        "status_history": [
            {"from": "submitted", "to": "in_progress", "by": "Officer", "role": "officer", "note": "", "at": now}
        ],
        "created_at": now,
        "updated_at": now,
    }
    await complaints_db.complaints.insert_one(complaint_doc)

    # 1. Forwarding without agency_name fails
    fail_res = await client.patch(
        "/api/v1/officer/complaints/GO24-MYS-RO9876/status",
        json={"to_status": "forwarded", "note": "Not under MCC jurisdiction"},
    )
    assert fail_res.status_code == 422
    assert fail_res.json()["error"]["code"] == "AGENCY_REQUIRED"

    # 2. Forwarding with agency_name succeeds
    success_res = await client.patch(
        "/api/v1/officer/complaints/GO24-MYS-RO9876/status",
        json={
            "to_status": "forwarded",
            "agency_name": "National Highways Authority of India (NHAI)",
            "note": "Ring road section belongs to NHAI",
        },
    )
    assert success_res.status_code == 200
    assert success_res.json()["status"] == "forwarded"

    # Verify jurisdiction stored in DB
    updated = await complaints_db.complaints.find_one({"tracking_id": "GO24-MYS-RO9876"})
    assert updated["status"] == "forwarded"
    assert updated["jurisdiction"] == "National Highways Authority of India (NHAI)"


@pytest.mark.asyncio
async def test_admin_audit_logs_and_stats(admin_client):
    client, _ = admin_client

    # 1. Query audit logs
    audit_res = await client.get("/api/v1/admin/audit-logs")
    assert audit_res.status_code == 200
    logs = audit_res.json()
    assert "items" in logs
    assert "total" in logs

    # 2. Query admin KPI stats
    stats_res = await client.get("/api/v1/admin/stats")
    assert stats_res.status_code == 200
    stats = stats_res.json()
    assert "total_complaints" in stats
    assert "unassigned_complaints" in stats
    assert "status_counts" in stats
    assert "department_counts" in stats
    assert "active_officers" in stats


@pytest.mark.asyncio
async def test_admin_routes_forbidden_for_officers_and_citizens(roads_officer_client):
    client, _ = roads_officer_client

    # Regular officer attempting to list all departments
    res = await client.get("/api/v1/admin/departments")
    assert res.status_code == 403
    assert res.json()["error"]["code"] == "FORBIDDEN"

    # Regular officer attempting to list audit logs
    audit_res = await client.get("/api/v1/admin/audit-logs")
    assert audit_res.status_code == 403
