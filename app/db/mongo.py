from datetime import timezone
from typing import Any, Dict, Optional

import certifi
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from app.core.config import settings

_mongo_client: Optional[AsyncIOMotorClient] = None


def _build_client_kwargs(mongo_uri: str) -> Dict[str, Any]:
    """Use certifi's CA bundle for TLS/Atlas URIs so proxy SSL_CERT_FILE overrides don't break DB connections."""
    lower = mongo_uri.lower()
    if mongo_uri.startswith("mongodb+srv://") or "tls=true" in lower or "ssl=true" in lower:
        return {"tlsCAFile": certifi.where()}
    return {}


def get_mongo_client() -> AsyncIOMotorClient:
    global _mongo_client
    if _mongo_client is None:
        _mongo_client = AsyncIOMotorClient(
            settings.MONGO_URI,
            tz_aware=True,
            tzinfo=timezone.utc,
            **_build_client_kwargs(settings.MONGO_URI),
        )
    return _mongo_client


def set_mongo_client(client: AsyncIOMotorClient) -> None:
    """Allows test fixtures to inject an in-memory or custom mock client."""
    global _mongo_client
    _mongo_client = client


def get_auth_db() -> AsyncIOMotorDatabase:
    """Returns a handle to the segregated authentication database."""
    client = get_mongo_client()
    return client[settings.MONGO_DB_AUTH]


def get_complaints_db() -> AsyncIOMotorDatabase:
    """Returns a handle to the complaints & metadata database."""
    client = get_mongo_client()
    return client[settings.MONGO_DB_COMPLAINTS]


async def close_mongo_connection() -> None:
    global _mongo_client
    if _mongo_client is not None:
        _mongo_client.close()
        _mongo_client = None
