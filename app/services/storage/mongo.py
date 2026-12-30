import asyncio
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal, Optional

from bson import Binary

from app.core.config import settings
from app.db.mongo import get_complaints_db
from app.services.storage.base import StorageService
from app.services.storage.signing import build_signed_media_url, normalize_media_key

logger = logging.getLogger("go24.storage.mongo")

_EXT_TO_MIME = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
}


class MongoStorageService(StorageService):
    """Stores private and public evidence binary payloads directly in MongoDB.

    Falls back to legacy local disk directories on read so previously uploaded
    files remain accessible and are lazily copied into MongoDB.
    """

    def __init__(self, fallback_local_dir: Optional[str] = settings.STORAGE_LOCAL_DIR):
        self._fallback_dirs: List[Path] = []
        candidates: List[Path] = []
        if fallback_local_dir:
            candidates.append(Path(fallback_local_dir).resolve())
        repo_root = Path(__file__).resolve().parents[4]
        candidates.append((repo_root / "backend" / "storage").resolve())
        candidates.append((repo_root / "storage").resolve())

        seen = set()
        for path in candidates:
            s = str(path)
            if s not in seen:
                seen.add(s)
                self._fallback_dirs.append(path)

    def _infer_mime_type(self, key: str) -> str:
        ext = key.rsplit(".", 1)[-1].lower() if "." in key else "jpg"
        return _EXT_TO_MIME.get(ext, "application/octet-stream")

    async def save_file(
        self, content: bytes, area: Literal["private", "public"], ext: str = "jpg"
    ) -> str:
        key = self.generate_key(area, ext)
        await self.put_file(key=key, content=content, area=area)
        return key

    async def put_file(
        self,
        key: str,
        content: bytes,
        area: Optional[Literal["private", "public"]] = None,
    ) -> str:
        """Stores bytes under an explicit canonical key (used by save_file and migration)."""
        clean_key = normalize_media_key(key)
        resolved_area = area or ("private" if clean_key.startswith("private/") else "public")
        db = get_complaints_db()
        await db.media_files.update_one(
            {"key": clean_key},
            {
                "$set": {
                    "key": clean_key,
                    "area": resolved_area,
                    "mime_type": self._infer_mime_type(clean_key),
                    "size_bytes": len(content),
                    "data": Binary(content),
                    "updated_at": datetime.now(timezone.utc),
                },
                "$setOnInsert": {"created_at": datetime.now(timezone.utc)},
            },
            upsert=True,
        )
        return clean_key

    def _find_legacy_disk_file(self, clean_key: str) -> Optional[Path]:
        rel_key = os.path.normpath(clean_key).lstrip("/\\")
        for base_dir in self._fallback_dirs:
            if not base_dir.is_dir():
                continue
            target = (base_dir / rel_key).resolve()
            if not str(target).startswith(str(base_dir)):
                raise ValueError(f"Path traversal detected for storage key: {clean_key}")
            if target.is_file():
                return target
        return None

    async def get_file(self, key: str) -> bytes:
        clean_key = normalize_media_key(key)
        db = get_complaints_db()
        doc = await db.media_files.find_one({"key": clean_key})
        if doc and doc.get("data") is not None:
            return bytes(doc["data"])

        legacy_path = self._find_legacy_disk_file(clean_key)
        if legacy_path is not None:
            content = await asyncio.to_thread(legacy_path.read_bytes)
            try:
                await self.put_file(key=clean_key, content=content)
            except Exception as exc:
                logger.warning("Could not backfill legacy disk media %s into MongoDB: %s", clean_key, exc)
            return content

        raise FileNotFoundError(f"Storage file not found: {key}")

    def get_url(self, key: str) -> str:
        return build_signed_media_url(key)

    async def delete_file(self, key: str) -> bool:
        clean_key = normalize_media_key(key)
        db = get_complaints_db()
        res = await db.media_files.delete_one({"key": clean_key})
        deleted = res.deleted_count > 0

        legacy_path = self._find_legacy_disk_file(clean_key)
        if legacy_path is not None:
            await asyncio.to_thread(legacy_path.unlink)
            deleted = True

        return deleted
