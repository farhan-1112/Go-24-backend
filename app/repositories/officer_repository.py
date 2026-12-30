from datetime import datetime, timezone
from typing import Any, Dict, Optional

from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.db.mongo import get_auth_db


class OfficerRepository:
    def __init__(self, db: Optional[AsyncIOMotorDatabase] = None):
        self._db = db

    @property
    def col(self):
        db = self._db if self._db is not None else get_auth_db()
        return db.officers

    async def get_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        return await self.col.find_one({"email": email.strip().lower()})

    async def get_by_id(self, officer_id: str) -> Optional[Dict[str, Any]]:
        try:
            oid = ObjectId(officer_id)
        except Exception:
            return None
        return await self.col.find_one({"_id": oid})

    async def create_officer(
        self,
        name: str,
        email: str,
        password_hash: str,
        department_id: str,
        role: str = "officer",
        created_by: Optional[str] = None,
    ) -> Dict[str, Any]:
        doc = {
            "name": name.strip(),
            "email": email.strip().lower(),
            "password_hash": password_hash,
            "department_id": department_id.upper(),
            "role": role,
            "status": "active",
            "created_by": ObjectId(created_by) if created_by else None,
            "created_at": datetime.now(timezone.utc),
        }
        res = await self.col.insert_one(doc)
        doc["_id"] = str(res.inserted_id)
        return doc

    async def update_password(self, email: str, new_hash: str) -> bool:
        res = await self.col.update_one(
            {"email": email.strip().lower()},
            {"$set": {"password_hash": new_hash}},
        )
        return res.modified_count > 0

    async def list_officers(
        self,
        department_id: Optional[str] = None,
        status: Optional[str] = None,
        role: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> Dict[str, Any]:
        query: Dict[str, Any] = {}
        if department_id:
            query["department_id"] = department_id.upper()
        if status:
            query["status"] = status.lower()
        if role:
            query["role"] = role.lower()

        total = await self.col.count_documents(query)
        skip = (max(1, page) - 1) * page_size
        cursor = self.col.find(query).sort("created_at", -1).skip(skip).limit(page_size)

        items = []
        async for doc in cursor:
            items.append({
                "id": str(doc["_id"]),
                "name": doc["name"],
                "email": doc["email"],
                "department_id": doc.get("department_id", ""),
                "role": doc["role"],
                "status": doc.get("status", "active"),
                "created_at": doc.get("created_at"),
            })

        return {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
        }

    async def update_status(self, officer_id: str, new_status: str) -> bool:
        try:
            oid = ObjectId(officer_id)
        except Exception:
            return False
        res = await self.col.update_one(
            {"_id": oid},
            {"$set": {"status": new_status.lower()}},
        )
        return res.modified_count > 0

    async def update_department(self, officer_id: str, new_dept: str) -> bool:
        try:
            oid = ObjectId(officer_id)
        except Exception:
            return False
        res = await self.col.update_one(
            {"_id": oid},
            {"$set": {"department_id": new_dept.upper()}},
        )
        return res.modified_count > 0

    async def count_active_admins(self) -> int:
        return await self.col.count_documents({"role": "admin", "status": "active"})
