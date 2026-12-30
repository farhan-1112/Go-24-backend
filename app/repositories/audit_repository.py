from datetime import datetime, timezone
from typing import Any, Dict, Optional

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.db.mongo import get_auth_db


class AuditRepository:
    def __init__(self, db: Optional[AsyncIOMotorDatabase] = None):
        self._db = db

    @property
    def col(self):
        db = self._db if self._db is not None else get_auth_db()
        return db.audit_logs

    async def log_event(
        self,
        actor_id: str,
        actor_role: str,
        action: str,
        target_type: str,
        actor_email: Optional[str] = None,
        target_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        ip_address: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Records an immutable audit trail entry."""
        doc = {
            "actor_id": str(actor_id),
            "actor_role": str(actor_role),
            "actor_email": actor_email.strip().lower() if actor_email else None,
            "action": action.upper(),
            "target_type": target_type.lower(),
            "target_id": str(target_id) if target_id else None,
            "details": details or {},
            "ip_address": ip_address,
            "created_at": datetime.now(timezone.utc),
        }
        res = await self.col.insert_one(doc)
        doc["_id"] = str(res.inserted_id)
        return doc

    async def list_events(
        self,
        actor_id: Optional[str] = None,
        action: Optional[str] = None,
        target_id: Optional[str] = None,
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        page: int = 1,
        page_size: int = 50,
    ) -> Dict[str, Any]:
        query: Dict[str, Any] = {}
        if actor_id:
            query["actor_id"] = actor_id
        if action:
            query["action"] = action.upper()
        if target_id:
            query["target_id"] = target_id
        if date_from or date_to:
            time_filter: Dict[str, Any] = {}
            if date_from:
                time_filter["$gte"] = date_from
            if date_to:
                time_filter["$lte"] = date_to
            query["created_at"] = time_filter

        total = await self.col.count_documents(query)
        skip = (max(1, page) - 1) * page_size
        cursor = self.col.find(query).sort("created_at", -1).skip(skip).limit(page_size)

        items = []
        async for doc in cursor:
            doc["id"] = str(doc.pop("_id"))
            items.append(doc)

        return {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
        }
