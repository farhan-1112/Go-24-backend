"""Idempotent migration script to copy local disk complaint media into MongoDB.

Prefetches existing `media_files` keys in one query, prioritizes files referenced
by existing complaint documents, and then syncs remaining disk media files under
`backend/storage` and `<repo>/storage`.
"""

import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import settings
from app.db.indexes import init_indexes
from app.db.mongo import close_mongo_connection, get_auth_db, get_complaints_db
from app.services.storage.mongo import MongoStorageService

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("go24.migrate_media")


async def migrate_local_media_to_mongo() -> dict[str, int]:
    """Copies disk files under public/ or private/ into MongoDB media_files."""
    auth_db = get_auth_db()
    complaints_db = get_complaints_db()
    await init_indexes(auth_db, complaints_db)

    storage = MongoStorageService(fallback_local_dir=settings.STORAGE_LOCAL_DIR)

    # Single query to know which keys are already persisted in MongoDB
    existing_docs = await complaints_db.media_files.find({}, {"key": 1, "_id": 0}).to_list(
        length=None
    )
    existing_keys = {doc["key"] for doc in existing_docs if doc.get("key")}

    # Collect keys actively referenced by complaints so they are synced first
    referenced_keys: set[str] = set()
    complaint_cursor = complaints_db.complaints.find(
        {}, {"evidence.key_public": 1, "evidence.key_original": 1, "after_evidence.key_public": 1}
    )
    async for doc in complaint_cursor:
        for ev in doc.get("evidence") or []:
            if ev.get("key_public"):
                referenced_keys.add(ev["key_public"])
            if ev.get("key_original"):
                referenced_keys.add(ev["key_original"])
        for aft in doc.get("after_evidence") or []:
            if aft.get("key_public"):
                referenced_keys.add(aft["key_public"])

    logger.info(
        "Found %d existing media_files docs and %d keys referenced by complaints",
        len(existing_keys),
        len(referenced_keys),
    )

    stats = {
        "scanned": 0,
        "migrated": 0,
        "migrated_referenced": 0,
        "skipped_existing": 0,
    }

    disk_entries: list[tuple[bool, str, str, Path]] = []
    seen_disk_keys: set[str] = set()
    for base_dir in storage._fallback_dirs:
        if not base_dir.is_dir():
            continue
        for area in ("public", "private"):
            area_dir = base_dir / area
            if not area_dir.is_dir():
                continue
            for file_path in area_dir.rglob("*"):
                if not file_path.is_file():
                    continue
                rel_key = file_path.relative_to(base_dir).as_posix()
                if rel_key in seen_disk_keys:
                    continue
                seen_disk_keys.add(rel_key)
                stats["scanned"] += 1
                if rel_key in existing_keys:
                    stats["skipped_existing"] += 1
                    continue
                is_ref = rel_key in referenced_keys
                disk_entries.append((not is_ref, area, rel_key, file_path))

    # Sync referenced complaint photos first, then remaining unreferenced files
    disk_entries.sort(key=lambda item: item[0])

    for idx, (not_ref, area, rel_key, file_path) in enumerate(disk_entries, 1):
        content = file_path.read_bytes()
        await storage.put_file(key=rel_key, content=content, area=area)
        stats["migrated"] += 1
        if not not_ref:
            stats["migrated_referenced"] += 1
        if idx % 25 == 0 or idx == len(disk_entries):
            logger.info("Uploaded %d / %d missing media files to MongoDB...", idx, len(disk_entries))

    await close_mongo_connection()
    return stats


if __name__ == "__main__":
    summary = asyncio.run(migrate_local_media_to_mongo())
    logger.info(
        "Media migration complete: scanned=%d migrated=%d (referenced=%d) skipped_existing=%d",
        summary["scanned"],
        summary["migrated"],
        summary["migrated_referenced"],
        summary["skipped_existing"],
    )
