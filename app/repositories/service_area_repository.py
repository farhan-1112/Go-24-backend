from typing import Any, Dict, List, Optional

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.db.mongo import get_complaints_db


class ServiceAreaRepository:
    def __init__(self, db: Optional[AsyncIOMotorDatabase] = None):
        self._db = db

    @property
    def col(self):
        db = self._db if self._db is not None else get_complaints_db()
        return db.service_areas

    async def get_by_code(self, code: str = "mysuru") -> Optional[Dict[str, Any]]:
        return await self.col.find_one({"code": code.lower()})

    async def is_pincode_allowed(self, pincode: str, service_area_code: str = "mysuru") -> bool:
        area = await self.get_by_code(service_area_code)
        if not area or "pincodes" not in area:
            return False
        return pincode.strip() in area["pincodes"]

    async def upsert_service_area(
        self,
        code: str,
        name: str,
        pincodes: List[str],
        polygon: Optional[Dict[str, Any]] = None,
        bounds: Optional[Dict[str, float]] = None,
    ) -> None:
        await self.col.update_one(
            {"code": code.lower()},
            {
                "$set": {
                    "code": code.lower(),
                    "name": name,
                    "pincodes": [p.strip() for p in pincodes],
                    "polygon": polygon or {},
                    "bounds": bounds or {},
                }
            },
            upsert=True,
        )
