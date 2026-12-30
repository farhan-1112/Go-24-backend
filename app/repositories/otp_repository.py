from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.db.mongo import get_auth_db


class OtpRepository:
    def __init__(self, db: Optional[AsyncIOMotorDatabase] = None):
        self._db = db

    @property
    def col(self):
        db = self._db if self._db is not None else get_auth_db()
        return db.otp_requests

    async def create_otp(
        self,
        email: str,
        otp_hash: str,
        expires_at: datetime,
        purpose: str = "password_reset",
    ) -> Dict[str, Any]:
        doc = {
            "email": email.strip().lower(),
            "otp_hash": otp_hash,
            "purpose": purpose,
            "expires_at": expires_at,
            "attempts": 0,
            "used": False,
            "created_at": datetime.now(timezone.utc),
        }
        res = await self.col.insert_one(doc)
        doc["_id"] = res.inserted_id
        return doc

    async def get_recent_requests(self, email: str, since: datetime) -> List[Dict[str, Any]]:
        cursor = self.col.find(
            {
                "email": email.strip().lower(),
                "created_at": {"$gte": since},
            }
        ).sort("created_at", -1)
        return await cursor.to_list(length=100)

    async def get_latest_active_otp(
        self, email: str, purpose: str = "password_reset"
    ) -> Optional[Dict[str, Any]]:
        cursor = (
            self.col.find(
                {
                    "email": email.strip().lower(),
                    "purpose": purpose,
                    "used": False,
                }
            )
            .sort("created_at", -1)
            .limit(1)
        )
        items = await cursor.to_list(length=1)
        return items[0] if items else None

    async def increment_attempts(self, otp_id: ObjectId) -> int:
        res = await self.col.find_one_and_update(
            {"_id": otp_id},
            {"$inc": {"attempts": 1}},
            return_document=True,
        )
        return res["attempts"] if res else 3

    async def mark_used(self, otp_id: ObjectId) -> None:
        await self.col.update_one(
            {"_id": otp_id},
            {"$set": {"used": True}},
        )
