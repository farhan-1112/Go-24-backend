import asyncio
import os
from pathlib import Path
from typing import Literal

from app.core.config import settings
from app.services.storage.base import StorageService
from app.services.storage.signing import build_signed_media_url


class LocalStorageService(StorageService):
    """Local disk storage provider writing files outside public web roots."""

    def __init__(self, base_dir: str = settings.STORAGE_LOCAL_DIR):
        self.base_dir = Path(base_dir).resolve()
        # Ensure directories exist
        (self.base_dir / "private").mkdir(parents=True, exist_ok=True)
        (self.base_dir / "public").mkdir(parents=True, exist_ok=True)

    def _resolve_path(self, key: str) -> Path:
        """Resolves key to absolute Path and protects against directory traversal attacks."""
        clean_key = os.path.normpath(key).lstrip("/\\")
        target_path = (self.base_dir / clean_key).resolve()
        if not str(target_path).startswith(str(self.base_dir)):
            raise ValueError(f"Path traversal detected for storage key: {key}")
        return target_path

    async def save_file(
        self, content: bytes, area: Literal["private", "public"], ext: str = "jpg"
    ) -> str:
        key = self.generate_key(area, ext)
        target_path = self._resolve_path(key)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        def _write():
            with open(target_path, "wb") as f:
                f.write(content)

        await asyncio.to_thread(_write)
        return key

    async def get_file(self, key: str) -> bytes:
        target_path = self._resolve_path(key)
        if not target_path.is_file():
            raise FileNotFoundError(f"Storage file not found: {key}")

        def _read():
            with open(target_path, "rb") as f:
                return f.read()

        return await asyncio.to_thread(_read)

    def get_url(self, key: str) -> str:
        """Returns a same-origin HMAC-signed delivery URL."""
        return build_signed_media_url(key)

    async def delete_file(self, key: str) -> bool:
        target_path = self._resolve_path(key)

        def _delete():
            if target_path.is_file():
                target_path.unlink()
                return True
            return False

        return await asyncio.to_thread(_delete)
