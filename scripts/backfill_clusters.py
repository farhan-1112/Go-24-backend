"""Idempotent backfill script to cluster existing complaints into master_complaints.

Usage:
    python backend/scripts/backfill_clusters.py
"""

from __future__ import annotations

import asyncio
import sys
from collections import Counter
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.db.mongo import close_mongo_connection, get_complaints_db  # noqa: E402
from app.services.clustering.master_complaint_service import MasterComplaintService  # noqa: E402


async def main() -> None:
    db = get_complaints_db()
    svc = MasterComplaintService(db=db)
    cursor = db["complaints"].find(
        {"$or": [{"master_complaint_id": {"$exists": False}}, {"master_complaint_id": None}]},
        {"tracking_id": 1},
    ).sort("created_at", 1)
    pending = await cursor.to_list(length=5000)

    counts = Counter()
    errors = 0
    for row in pending:
        tid = row["tracking_id"]
        try:
            res = await svc.process_complaint(tid)
            counts[res.get("outcome", "unknown")] += 1
        except Exception as exc:
            errors += 1
            print(f"ERROR {tid}: {exc}")

    print(f"Backfill complete: scanned={len(pending)} outcomes={dict(counts)} errors={errors}")
    await close_mongo_connection()


if __name__ == "__main__":
    asyncio.run(main())
