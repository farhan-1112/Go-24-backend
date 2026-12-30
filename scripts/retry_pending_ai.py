import asyncio
import logging
import sys
from pathlib import Path

# Add backend directory to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.db.mongo import get_complaints_db
from app.services.ai_pipeline_service import AIPipelineService

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("retry_pending_ai")


async def retry_pending_ai(limit: int = 50) -> None:
    """Scans and re-executes AI analysis on pending or failed complaints."""
    db = get_complaints_db()
    col = db["complaints"]
    pipeline = AIPipelineService()

    query = {
        "$or": [
            {"evidence.0.ai": None},
            {"evidence.0.ai.status": {"$in": ["pending", "failed"]}},
        ]
    }

    cursor = col.find(query).limit(limit)
    total_found = 0
    total_reprocessed = 0

    async for doc in cursor:
        total_found += 1
        tracking_id = doc["tracking_id"]
        logger.info(f"Retrying AI analysis for complaint: {tracking_id}")
        try:
            res = await pipeline.run_ai_analysis_task(tracking_id)
            if res and res.get("evidence", [{}])[0].get("ai", {}).get("status") == "completed":
                total_reprocessed += 1
        except Exception as exc:
            logger.error(f"Error analyzing {tracking_id}: {exc}")

    logger.info(
        f"Batch retry completed. Found: {total_found}, Successfully reprocessed: {total_reprocessed}"
    )


if __name__ == "__main__":
    max_items = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    asyncio.run(retry_pending_ai(max_items))
