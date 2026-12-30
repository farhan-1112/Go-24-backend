from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.db.mongo import get_auth_db


class RateLimitRepository:
    """Manages login attempt counters in go24_auth.login_attempts with TTL."""

    def __init__(self, db: Optional[AsyncIOMotorDatabase] = None):
        self._db = db

    @property
    def col(self):
        db = self._db if self._db is not None else get_auth_db()
        return db.login_attempts

    async def get_record(self, key: str) -> Optional[Dict[str, Any]]:
        return await self.col.find_one({"key": key})

    async def record_failure(self, key: str, lock_seconds: int = 0) -> int:
        now = datetime.now(timezone.utc)
        locked_until = now + timedelta(seconds=lock_seconds) if lock_seconds > 0 else None

        update_doc: Dict[str, Any] = {
            "$inc": {"count": 1},
            "$set": {"updated_at": now},
        }
        if locked_until is not None:
            update_doc["$set"]["locked_until"] = locked_until

        res = await self.col.find_one_and_update(
            {"key": key},
            update_doc,
            upsert=True,
            return_document=True,
        )
        return res["count"] if res else 1

    async def reset_key(self, key: str) -> None:
        await self.col.delete_one({"key": key})
