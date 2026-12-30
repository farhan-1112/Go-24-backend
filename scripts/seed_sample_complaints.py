"""
Seed script: Generates 18 realistic sample complaints for officer portal testing.
Strictly idempotent and runs ONLY when APP_ENV=dev.
Covers:
- Both ROADS and SANITATION departments
- Multiple statuses: submitted, in_progress, resolved, rejected
- Boundary dates: near midnight IST (23:45 IST, 00:15 IST) and >7 days old (aging/SLA test)
- Varied trust scores & bands: high, medium, low
- Evidence flags: CLEAN, NO_EXIF, OUTSIDE_MYSURU_EXIF, DUPLICATE_IMAGE, STALE_TIMESTAMP
- Mysuru neighborhoods: Gokulam, Kuvempunagar, Vijayanagar, Saraswathipuram, etc.
"""
import asyncio
import os
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

from dotenv import load_dotenv
from motor.motor_asyncio import AsyncIOMotorClient

# Load backend environment
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app.core.config import settings  # noqa: E402

# 18 Deterministic Sample Complaints
SAMPLE_COMPLAINTS: List[Dict[str, Any]] = [
    # --- ROADS DEPARTMENT ---
    {
        "tracking_id": "GO24-MYS-ROD001",
        "category": "pothole",
        "department_code": "ROADS",
        "description": "Deep dangerous pothole near Nirmithi Kendra circle",
        "locality": "Gokulam 3rd Stage",
        "pincode": "570002",
        "lat": 12.3275,
        "lng": 76.6340,
        "status": "submitted",
        "trust_score": 90,
        "trust_band": "high",
        "flags": [],
        "days_ago": 1,
        "ist_hour": 10,
        "ist_minute": 30,
    },
    {
        "tracking_id": "GO24-MYS-ROD002",
        "category": "pothole",
        "department_code": "ROADS",
        "description": "Asphalt caved in after recent water pipe laying work",
        "locality": "Vijayanagar 2nd Stage",
        "pincode": "570017",
        "lat": 12.3350,
        "lng": 76.6120,
        "status": "in_progress",
        "trust_score": 75,
        "trust_band": "high",
        "flags": [],
        "days_ago": 3,
        "ist_hour": 15,
        "ist_minute": 45,
    },
    {
        "tracking_id": "GO24-MYS-ROD003",
        "category": "pothole",
        "department_code": "ROADS",
        "description": "Large trench dug across road left unbarricaded",
        "locality": "Kuvempunagar",
        "pincode": "570023",
        "lat": 12.2850,
        "lng": 76.6270,
        "status": "submitted",
        "trust_score": 45,
        "trust_band": "medium",
        "flags": ["NO_EXIF"],
        "days_ago": 0,
        "ist_hour": 23,
        "ist_minute": 45,  # 15 mins before midnight IST
    },
    {
        "tracking_id": "GO24-MYS-ROD004",
        "category": "pothole",
        "department_code": "ROADS",
        "description": "Craters right at railway underbridge causing traffic jams",
        "locality": "KRS Road",
        "pincode": "570005",
        "lat": 12.3420,
        "lng": 76.6200,
        "status": "submitted",
        "trust_score": 30,
        "trust_band": "low",
        "flags": ["OUTSIDE_MYSURU_EXIF"],
        "days_ago": 8,  # >7 days old (overdue / aging)
        "ist_hour": 9,
        "ist_minute": 15,
    },
    {
        "tracking_id": "GO24-MYS-ROD005",
        "category": "pothole",
        "department_code": "ROADS",
        "description": "Multiple potholes in front of Marimallappa College",
        "locality": "Saraswathipuram",
        "pincode": "570009",
        "lat": 12.3050,
        "lng": 76.6350,
        "status": "resolved",
        "trust_score": 85,
        "trust_band": "high",
        "flags": [],
        "days_ago": 5,
        "ist_hour": 11,
        "ist_minute": 0,
    },
    {
        "tracking_id": "GO24-MYS-ROD006",
        "category": "pothole",
        "department_code": "ROADS",
        "description": "Damaged median curb dislodged into right driving lane",
        "locality": "Chamaraja Double Road",
        "pincode": "570004",
        "lat": 12.2980,
        "lng": 76.6450,
        "status": "rejected",
        "trust_score": 25,
        "trust_band": "low",
        "flags": ["DUPLICATE_IMAGE"],
        "days_ago": 2,
        "ist_hour": 14,
        "ist_minute": 10,
    },
    {
        "tracking_id": "GO24-MYS-ROD007",
        "category": "pothole",
        "department_code": "ROADS",
        "description": "Fresh pothole cluster near Kalidasa Road junction",
        "locality": "Jayalakshmipuram",
        "pincode": "570012",
        "lat": 12.3210,
        "lng": 76.6310,
        "status": "submitted",
        "trust_score": 80,
        "trust_band": "high",
        "flags": [],
        "days_ago": 0,
        "ist_hour": 0,
        "ist_minute": 15,  # 15 mins after midnight IST
    },
    {
        "tracking_id": "GO24-MYS-ROD008",
        "category": "pothole",
        "department_code": "ROADS",
        "description": "Sunken storm drain cover in middle of lane",
        "locality": "Devaraja Mohalla",
        "pincode": "570001",
        "lat": 12.3080,
        "lng": 76.6530,
        "status": "in_progress",
        "trust_score": 60,
        "trust_band": "medium",
        "flags": ["STALE_TIMESTAMP"],
        "days_ago": 10,  # 10 days old
        "ist_hour": 16,
        "ist_minute": 20,
    },
    {
        "tracking_id": "GO24-MYS-ROD009",
        "category": "pothole",
        "department_code": "ROADS",
        "description": "Rough patch unpaved since 2 months",
        "locality": "Hebbal 1st Stage",
        "pincode": "570016",
        "lat": 12.3580,
        "lng": 76.6020,
        "status": "submitted",
        "trust_score": 85,
        "trust_band": "high",
        "flags": [],
        "days_ago": 4,
        "ist_hour": 12,
        "ist_minute": 40,
    },

    # --- SANITATION DEPARTMENT ---
    {
        "tracking_id": "GO24-MYS-SAN001",
        "category": "garbage",
        "department_code": "SANITATION",
        "description": "Overflowing black spot near vegetable market entrance",
        "locality": "Devaraja Market",
        "pincode": "570001",
        "lat": 12.3090,
        "lng": 76.6510,
        "status": "submitted",
        "trust_score": 90,
        "trust_band": "high",
        "flags": [],
        "days_ago": 0,
        "ist_hour": 8,
        "ist_minute": 30,
    },
    {
        "tracking_id": "GO24-MYS-SAN002",
        "category": "garbage",
        "department_code": "SANITATION",
        "description": "Commercial waste dumped by roadside eatery overnight",
        "locality": "Gokulam 2nd Stage",
        "pincode": "570002",
        "lat": 12.3310,
        "lng": 76.6290,
        "status": "in_progress",
        "trust_score": 75,
        "trust_band": "high",
        "flags": [],
        "days_ago": 2,
        "ist_hour": 7,
        "ist_minute": 15,
    },
    {
        "tracking_id": "GO24-MYS-SAN003",
        "category": "garbage",
        "department_code": "SANITATION",
        "description": "Garden waste and tree branches blocking pedestrian footpath",
        "locality": "Saraswathipuram 5th Main",
        "pincode": "570009",
        "lat": 12.3010,
        "lng": 76.6370,
        "status": "submitted",
        "trust_score": 50,
        "trust_band": "medium",
        "flags": ["NO_EXIF"],
        "days_ago": 9,  # >7 days old
        "ist_hour": 17,
        "ist_minute": 50,
    },
    {
        "tracking_id": "GO24-MYS-SAN004",
        "category": "garbage",
        "department_code": "SANITATION",
        "description": "Open garbage bin overturned and scattered by stray cattle",
        "locality": "Kuvempunagar M-Block",
        "pincode": "570023",
        "lat": 12.2810,
        "lng": 76.6210,
        "status": "resolved",
        "trust_score": 85,
        "trust_band": "high",
        "flags": [],
        "days_ago": 6,
        "ist_hour": 14,
        "ist_minute": 0,
    },
    {
        "tracking_id": "GO24-MYS-SAN005",
        "category": "garbage",
        "department_code": "SANITATION",
        "description": "Plastic and construction debris dumped in open vacant site",
        "locality": "Vijayanagar 3rd Stage",
        "pincode": "570017",
        "lat": 12.3390,
        "lng": 76.6080,
        "status": "submitted",
        "trust_score": 25,
        "trust_band": "low",
        "flags": ["DUPLICATE_IMAGE"],
        "days_ago": 0,
        "ist_hour": 23,
        "ist_minute": 50,  # 10 mins before midnight IST
    },
    {
        "tracking_id": "GO24-MYS-SAN006",
        "category": "garbage",
        "department_code": "SANITATION",
        "description": "Stagnant drainage and solid waste clogging roadside gutter",
        "locality": "Lashkar Mohalla",
        "pincode": "570001",
        "lat": 12.3160,
        "lng": 76.6570,
        "status": "rejected",
        "trust_score": 30,
        "trust_band": "low",
        "flags": ["OUTSIDE_MYSURU_EXIF"],
        "days_ago": 3,
        "ist_hour": 11,
        "ist_minute": 30,
    },
    {
        "tracking_id": "GO24-MYS-SAN007",
        "category": "garbage",
        "department_code": "SANITATION",
        "description": "Uncollected domestic garbage pile attracting flies and odor",
        "locality": "Bannimantap",
        "pincode": "570015",
        "lat": 12.3350,
        "lng": 76.6540,
        "status": "submitted",
        "trust_score": 75,
        "trust_band": "high",
        "flags": [],
        "days_ago": 0,
        "ist_hour": 0,
        "ist_minute": 25,  # 25 mins after midnight IST
    },
    {
        "tracking_id": "GO24-MYS-SAN008",
        "category": "garbage",
        "department_code": "SANITATION",
        "description": "Catering waste dumped near park perimeter wall",
        "locality": "Jayalakshmipuram",
        "pincode": "570012",
        "lat": 12.3240,
        "lng": 76.6330,
        "status": "in_progress",
        "trust_score": 60,
        "trust_band": "medium",
        "flags": ["STALE_TIMESTAMP"],
        "days_ago": 12,  # 12 days old
        "ist_hour": 18,
        "ist_minute": 15,
    },
    {
        "tracking_id": "GO24-MYS-SAN009",
        "category": "garbage",
        "department_code": "SANITATION",
        "description": "Disposed coconut shells and dry litter accumulating along pavement",
        "locality": "Ramakrishnanagar",
        "pincode": "570022",
        "lat": 12.2790,
        "lng": 76.6180,
        "status": "submitted",
        "trust_score": 85,
        "trust_band": "high",
        "flags": [],
        "days_ago": 1,
        "ist_hour": 13,
        "ist_minute": 0,
    },
]


def ist_to_utc(days_ago: int, ist_hour: int, ist_minute: int) -> datetime:
    """Calculates UTC datetime from IST offsets."""
    ist_tz = timezone(timedelta(hours=5, minutes=30))
    now_ist = datetime.now(ist_tz)
    target_date = (now_ist - timedelta(days=days_ago)).date()
    target_ist = datetime(
        year=target_date.year,
        month=target_date.month,
        day=target_date.day,
        hour=ist_hour,
        minute=ist_minute,
        second=0,
        tzinfo=ist_tz,
    )
    return target_ist.astimezone(timezone.utc)


async def seed_sample_complaints():
    if settings.APP_ENV != "dev":
        sys.exit(f"CRITICAL ERROR: seed_sample_complaints is strictly dev-only (current APP_ENV={settings.APP_ENV}). Aborting.")

    mongo_uri = os.getenv("MONGO_URI", settings.MONGO_URI)
    db_name = os.getenv("MONGO_DB_COMPLAINTS", settings.MONGO_DB_COMPLAINTS)
    auth_db_name = os.getenv("MONGO_DB_AUTH", settings.MONGO_DB_AUTH)

    client = AsyncIOMotorClient(mongo_uri)
    complaints_db = client[db_name]
    auth_db = client[auth_db_name]

    from app.core.security import hash_password

    # Find a test citizen or create one
    citizen = await auth_db.citizens.find_one({"email": "sample.citizen@example.com"})
    pwd = hash_password("Password123!")
    if not citizen:
        insert_cit = await auth_db.citizens.insert_one({
            "full_name": "Mysuru Sample Citizen",
            "email": "sample.citizen@example.com",
            "password_hash": pwd,
            "address": "Chamundi Vihar Layout, Mysuru",
            "pincode": "570010",
            "language": "kn",
            "status": "active",
            "email_verified": True,
            "created_at": datetime.now(timezone.utc),
        })
        citizen_id = str(insert_cit.inserted_id)
    else:
        await auth_db.citizens.update_one(
            {"_id": citizen["_id"]},
            {"$set": {"status": "active", "email_verified": True, "password_hash": pwd}},
        )
        citizen_id = str(citizen["_id"])

    print("=" * 60)
    print(f"Seeding 18 Sample Complaints into '{db_name}.complaints'...")
    print(f"Target Citizen ID: {citizen_id}")
    print("=" * 60)

    inserted_count = 0
    updated_count = 0

    for item in SAMPLE_COMPLAINTS:
        created_at_utc = ist_to_utc(item["days_ago"], item["ist_hour"], item["ist_minute"])
        updated_at_utc = created_at_utc + timedelta(hours=1)

        # Build realistic status history
        history = [
            {
                "from": None,
                "to": "submitted",
                "by": citizen_id,
                "role": "citizen",
                "note": "Complaint filed with photo evidence",
                "at": created_at_utc,
            }
        ]
        if item["status"] in ("in_progress", "resolved", "rejected"):
            history.append({
                "from": "submitted",
                "to": item["status"],
                "by": "officer_system_id",
                "role": "officer",
                "note": f"Status updated to {item['status']}",
                "at": updated_at_utc,
            })

        evidence_doc = {
            "key_private": f"private/seed/{item['tracking_id']}_orig.jpg",
            "key_public": f"public/seed/{item['tracking_id']}_clean.jpg",
            "sha256": f"seed_sha256_{item['tracking_id'].lower()}",
            "phash": f"seed_phash_{item['tracking_id'].lower()}",
            "mime_type": "image/jpeg",
            "file_size": 2048576,
            "width": 1920,
            "height": 1080,
            "trust_score": item["trust_score"],
            "trust_band": item["trust_band"],
            "flags": item["flags"],
            "checks": {
                "format_valid": True,
                "mime_type": "image/jpeg",
                "has_exif": "NO_EXIF" not in item["flags"],
                "exif_gps_mysuru": "OUTSIDE_MYSURU_EXIF" not in item["flags"],
                "gps_match_pin": True,
                "timestamp_recent": "STALE_TIMESTAMP" not in item["flags"],
                "not_edited": True,
                "is_duplicate_hash": False,
                "is_duplicate_phash": "DUPLICATE_IMAGE" in item["flags"],
            },
            "created_at": created_at_utc,
        }

        doc = {
            "tracking_id": item["tracking_id"],
            "citizen_id": citizen_id,
            "category": item["category"],
            "department_code": item["department_code"],
            "ward_id": None,
            "jurisdiction": None,
            "description": item["description"],
            "location": {
                "type": "Point",
                "coordinates": [item["lng"], item["lat"]],
            },
            "locality": item["locality"],
            "pincode": item["pincode"],
            "status": item["status"],
            "priority": "high" if item["trust_band"] == "high" else "normal",
            "severity": "pending",
            "category_mismatch": False,
            "duplicate_of": None,
            "upvotes": 0,
            "evidence": [evidence_doc],
            "after_evidence": [],
            "status_history": history,
            "messages": [],
            "feedback": None,
            "is_seed": True,
            "created_at": created_at_utc,
            "updated_at": updated_at_utc,
        }

        # Idempotent upsert by tracking_id
        res = await complaints_db.complaints.update_one(
            {"tracking_id": item["tracking_id"]},
            {"$set": doc},
            upsert=True,
        )
        if res.upserted_id is not None:
            inserted_count += 1
        else:
            updated_count += 1

    print(f"[+] Seeding complete: {inserted_count} inserted, {updated_count} updated (Total: {len(SAMPLE_COMPLAINTS)}).")


if __name__ == "__main__":
    asyncio.run(seed_sample_complaints())
