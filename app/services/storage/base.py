import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Literal


class StorageService(ABC):
    """Abstract interface for storing raw original evidence and public sanitized copies."""

    @staticmethod
    def generate_key(area: Literal["private", "public"], ext: str = "jpg") -> str:
        """Generates random UUID storage keys in format: {area}/{yyyy}/{mm}/{uuid4}.{ext}"""
        now = datetime.now(timezone.utc)
        clean_ext = ext.lstrip(".").lower() or "jpg"
        unique_id = uuid.uuid4().hex
        return f"{area}/{now.year:04d}/{now.month:02d}/{unique_id}.{clean_ext}"

    @abstractmethod
    async def save_file(
        self, content: bytes, area: Literal["private", "public"], ext: str = "jpg"
    ) -> str:
        """Stores binary bytes and returns the canonical storage key."""
        pass

    @abstractmethod
    async def get_file(self, key: str) -> bytes:
        """Retrieves binary bytes for a given storage key."""
        pass

    @abstractmethod
    def get_url(self, key: str) -> str:
        """Returns a URL to access the public file.

        For S3: 15-minute presigned URL.
        For Local: Authenticated backend streaming URL.
        """
        pass

    @abstractmethod
    async def delete_file(self, key: str) -> bool:
        """Deletes a file by storage key."""
        pass
