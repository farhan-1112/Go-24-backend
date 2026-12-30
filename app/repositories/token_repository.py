from datetime import datetime, timezone
from typing import Any, Dict, Optional

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.db.mongo import get_auth_db


class TokenRepository:
    def __init__(self, db: Optional[AsyncIOMotorDatabase] = None):
        self._db = db

    @property
    def auth_db(self):
        return self._db if self._db is not None else get_auth_db()

    # --- Email Verification Tokens ---
    @property
    def verifications_col(self):
        return self.auth_db.email_verifications

    async def create_email_verification(
        self, email: str, token_hash: str, expires_at: datetime
    ) -> None:
        await self.verifications_col.insert_one(
            {
                "email": email.strip().lower(),
                "token_hash": token_hash,
                "expires_at": expires_at,
                "used": False,
                "created_at": datetime.now(timezone.utc),
            }
        )

    async def get_email_verification(self, token_hash: str) -> Optional[Dict[str, Any]]:
        return await self.verifications_col.find_one({"token_hash": token_hash})

    async def mark_email_verification_used(self, token_hash: str) -> bool:
        res = await self.verifications_col.update_one(
            {"token_hash": token_hash, "used": False},
            {"$set": {"used": True}},
        )
        return res.modified_count > 0

    # --- Refresh Tokens ---
    @property
    def refresh_col(self):
        return self.auth_db.refresh_tokens

    async def create_refresh_token(
        self,
        user_id: str,
        role: str,
        token_hash: str,
        family_id: str,
        expires_at: datetime,
    ) -> None:
        await self.refresh_col.insert_one(
            {
                "user_id": str(user_id),
                "role": role,
                "token_hash": token_hash,
                "family_id": family_id,
                "expires_at": expires_at,
                "revoked": False,
                "created_at": datetime.now(timezone.utc),
            }
        )

    async def get_refresh_token(self, token_hash: str) -> Optional[Dict[str, Any]]:
        return await self.refresh_col.find_one({"token_hash": token_hash})

    async def revoke_refresh_token(self, token_hash: str) -> bool:
        res = await self.refresh_col.update_one(
            {"token_hash": token_hash},
            {"$set": {"revoked": True}},
        )
        return res.modified_count > 0

    async def revoke_token_family(self, family_id: str) -> int:
        """Revokes all tokens associated with a family when reuse/compromise is detected."""
        res = await self.refresh_col.update_many(
            {"family_id": family_id},
            {"$set": {"revoked": True}},
        )
        return res.modified_count

    async def revoke_all_user_tokens(self, user_id: str) -> int:
        """Revokes all refresh tokens belonging to a user (e.g. after password reset)."""
        res = await self.refresh_col.update_many(
            {"user_id": str(user_id)},
            {"$set": {"revoked": True}},
        )
        return res.modified_count
