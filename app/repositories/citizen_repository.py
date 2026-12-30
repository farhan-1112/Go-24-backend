from datetime import datetime, timezone
from typing import Any, Dict, Optional

from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.db.mongo import get_auth_db


class CitizenRepository:
    def __init__(self, db: Optional[AsyncIOMotorDatabase] = None):
        self._db = db

    @property
    def col(self):
        db = self._db if self._db is not None else get_auth_db()
        return db.citizens

    async def get_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        return await self.col.find_one({"email": email.strip().lower()})

    async def get_by_id(self, citizen_id: str) -> Optional[Dict[str, Any]]:
        try:
            oid = ObjectId(citizen_id)
        except Exception:
            return None
        return await self.col.find_one({"_id": oid})

    async def create_citizen(
        self,
        full_name: str,
        email: str,
        password_hash: str,
        address: str,
        pincode: str,
        gender: Optional[str] = None,
        language: str = "en",
        policy_version: str = "1.0",
    ) -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        doc = {
            "full_name": full_name.strip(),
            "email": email.strip().lower(),
            "password_hash": password_hash,
            "gender": gender,
            "address": address.strip(),
            "pincode": pincode.strip(),
            "city": "Mysuru",
            "language": language,
            "email_verified": False,
            "consent": {
                "accepted": True,
                "at": now,
                "policy_version": policy_version,
            },
            "status": "active",
            "created_at": now,
        }
        res = await self.col.insert_one(doc)
        doc["_id"] = str(res.inserted_id)
        return doc

    async def mark_email_verified(self, email: str) -> bool:
        res = await self.col.update_one(
            {"email": email.strip().lower()},
            {"$set": {"email_verified": True}},
        )
        return res.modified_count > 0

    async def update_password(self, email: str, new_hash: str) -> bool:
        res = await self.col.update_one(
            {"email": email.strip().lower()},
            {"$set": {"password_hash": new_hash}},
        )
        return res.modified_count > 0
