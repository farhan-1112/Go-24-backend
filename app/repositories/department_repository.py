from typing import Any, Dict, List, Optional

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.db.mongo import get_complaints_db


class DepartmentRepository:
    def __init__(self, db: Optional[AsyncIOMotorDatabase] = None):
        self._db = db

    @property
    def col(self):
        db = self._db if self._db is not None else get_complaints_db()
        return db.departments

    async def get_by_code(self, code: str) -> Optional[Dict[str, Any]]:
        return await self.col.find_one({"code": code.upper()})

    async def get_by_category(self, category: str) -> Optional[Dict[str, Any]]:
        """Finds an active department configured to handle the given complaint category."""
        return await self.col.find_one({"categories": category.lower(), "active": True})

    async def list_active(self) -> List[Dict[str, Any]]:
        cursor = self.col.find({"active": True})
        return await cursor.to_list(length=100)

    async def list_all(self) -> List[Dict[str, Any]]:
        cursor = self.col.find().sort("code", 1)
        return await cursor.to_list(length=100)

    async def update_department(
        self,
        code: str,
        name: Optional[str] = None,
        email: Optional[str] = None,
        active: Optional[bool] = None,
    ) -> bool:
        update_fields: Dict[str, Any] = {}
        if name is not None:
            update_fields["name"] = name.strip()
        if email is not None:
            update_fields["email"] = email.strip().lower()
        if active is not None:
            update_fields["active"] = active

        if not update_fields:
            return False

        res = await self.col.update_one(
            {"code": code.upper()},
            {"$set": update_fields},
        )
        return res.modified_count > 0

    async def upsert_department(
        self,
        code: str,
        name: str,
        categories: List[str],
        email: str,
        service_area: str = "mysuru",
        active: bool = True,
    ) -> None:
        await self.col.update_one(
            {"code": code.upper()},
            {
                "$set": {
                    "code": code.upper(),
                    "name": name,
                    "categories": categories,
                    "email": email.lower(),
                    "service_area": service_area,
                    "active": active,
                }
            },
            upsert=True,
        )
