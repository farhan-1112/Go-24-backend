import asyncio
import logging
import sys
from pathlib import Path

# Add backend directory to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.db.mongo import get_complaints_db

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("recompute_upvotes")


async def recompute_upvotes() -> None:
    """Audits and synchronizes complaint upvote counters from complaint_upvotes."""
    db = get_complaints_db()
    upvotes_col = db["complaint_upvotes"]
    complaints_col = db["complaints"]

    # Aggregate counts per complaint_id
    pipeline = [
        {"$group": {"_id": "$complaint_id", "count": {"$sum": 1}}},
    ]

    cursor = upvotes_col.aggregate(pipeline)
    total_updated = 0
    upvoted_ids = set()

    async for doc in cursor:
        complaint_id = doc["_id"]
        count = doc["count"]
        upvoted_ids.add(complaint_id)

        await complaints_col.update_one(
            {"tracking_id": complaint_id},
            {"$set": {"upvotes": count}},
        )
        total_updated += 1

    # Reset any complaints not in upvoted_ids that currently have upvotes > 0
    res = await complaints_col.update_many(
        {"tracking_id": {"$nin": list(upvoted_ids)}, "upvotes": {"$gt": 0}},
        {"$set": {"upvotes": 0}},
    )

    logger.info(
        f"Recompute complete. Synchronized {total_updated} upvoted complaints, reset {res.modified_count} complaints to 0."
    )


if __name__ == "__main__":
    asyncio.run(recompute_upvotes())
