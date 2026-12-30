"""Safe, auditable migration script for complaints.citizen_id_1_idempotency_key_1.

Legacy live Atlas index uses ``sparse: True`` (non-unique). Target index:
    key: [("citizen_id", 1), ("idempotency_key", 1)]
    unique: True
    partialFilterExpression: {"idempotency_key": {"$type": "string"}}

Usage:
    python scripts/migrate_idempotency_index.py --dry-run        # default, read-only
    python scripts/migrate_idempotency_index.py --test-isolated  # verifies on isolated collection
    python scripts/migrate_idempotency_index.py --apply          # ONLY after explicit approval
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any, Dict

import pymongo
from pymongo.errors import DuplicateKeyError

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.core.config import settings  # noqa: E402
from app.db.mongo import close_mongo_connection, get_complaints_db  # noqa: E402

INDEX_NAME = "citizen_id_1_idempotency_key_1"
INDEX_KEYS = [("citizen_id", pymongo.ASCENDING), ("idempotency_key", pymongo.ASCENDING)]
TARGET_OPTIONS = {
    "name": INDEX_NAME,
    "unique": True,
    "partialFilterExpression": {"idempotency_key": {"$type": "string"}},
}


async def inspect_collection(col: Any) -> Dict[str, Any]:
    idxs = await col.index_information()
    current = idxs.get(INDEX_NAME)
    total = await col.count_documents({})
    missing = await col.count_documents({"idempotency_key": {"$exists": False}})
    nulls = await col.count_documents({"idempotency_key": None})
    strings = await col.count_documents({"idempotency_key": {"$type": "string"}})
    empty = await col.count_documents({"idempotency_key": ""})
    dups = await col.aggregate(
        [
            {"$match": {"idempotency_key": {"$type": "string"}}},
            {
                "$group": {
                    "_id": {"citizen_id": "$citizen_id", "idempotency_key": "$idempotency_key"},
                    "count": {"$sum": 1},
                }
            },
            {"$match": {"count": {"$gt": 1}}},
        ]
    ).to_list(length=100)
    is_target = bool(
        current
        and current.get("unique") is True
        and current.get("partialFilterExpression") == {"idempotency_key": {"$type": "string"}}
    )
    return {
        "current_index": current,
        "already_target": is_target,
        "total": total,
        "missing": missing,
        "nulls": nulls,
        "strings": strings,
        "empty": empty,
        "duplicate_pairs": len(dups),
        "safe_to_migrate": len(dups) == 0,
    }


async def run_isolated_test() -> int:
    """Tests migration + duplicate rejection + null/missing tolerance on an isolated real temp collection."""
    import uuid

    from app.db.mongo import get_mongo_client

    tmp_name = f"_tmp_idempotency_mig_{uuid.uuid4().hex[:8]}"
    client = get_mongo_client()
    db = client[settings.MONGO_DB_COMPLAINTS]
    col = db[tmp_name]
    try:
        # Seed legacy sparse non-unique index & realistic documents
        await col.create_index(INDEX_KEYS, name=INDEX_NAME, sparse=True)
        await col.insert_many(
            [
                {"citizen_id": "c1", "idempotency_key": "k1"},
                {"citizen_id": "c1", "idempotency_key": "k2"},
                {"citizen_id": "c2"},  # missing
                {"citizen_id": "c2", "idempotency_key": None},  # null
                {"citizen_id": "c2", "idempotency_key": None},  # second null (allowed by partial index)
                {"citizen_id": "c2"},  # second missing (allowed by partial index)
            ]
        )

        before = await inspect_collection(col)
        print(f"[ISOLATED] Before: already_target={before['already_target']} dups={before['duplicate_pairs']}")
        assert before["safe_to_migrate"] is True

        # Drop legacy index & create target unique partial index
        await col.drop_index(INDEX_NAME)
        await col.create_index(INDEX_KEYS, **TARGET_OPTIONS)

        after = await inspect_collection(col)
        print(f"[ISOLATED] After:  already_target={after['already_target']} index={after['current_index']}")
        assert after["already_target"] is True

        # Confirm duplicate (citizen_id, string key) is rejected
        dup_blocked = False
        try:
            await col.insert_one({"citizen_id": "c1", "idempotency_key": "k1"})
        except DuplicateKeyError:
            dup_blocked = True
        assert dup_blocked, "Expected DuplicateKeyError on duplicate (citizen_id, idempotency_key)"

        # Confirm additional missing/null documents are still allowed
        await col.insert_one({"citizen_id": "c2", "idempotency_key": None})
        await col.insert_one({"citizen_id": "c4"})

        print("[ISOLATED] PASS: Real MongoDB engine preserves missing/null docs and blocks duplicate string keys.")
        return 0
    finally:
        await col.drop()
        await close_mongo_connection()


async def main() -> int:
    parser = argparse.ArgumentParser(description="Safe migration for complaints idempotency index.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Read-only inspection (default).")
    mode.add_argument("--test-isolated", action="store_true", help="Test migration in isolated mock DB.")
    mode.add_argument("--apply", action="store_true", help="Execute migration on configured MONGO_URI.")
    args = parser.parse_args()

    if args.test_isolated:
        return await run_isolated_test()

    db = get_complaints_db()
    col = db.complaints
    try:
        report = await inspect_collection(col)
        print("=== Idempotency Index Inspection ===")
        for k, v in report.items():
            print(f"  {k}: {v}")

        if not args.apply:
            print("\n[DRY-RUN] No live index modified. Pass --apply only with explicit authorization.")
            print("[ROLLBACK PLAN] To revert: db.complaints.drop_index('" + INDEX_NAME + "');")
            print("  db.complaints.create_index([('citizen_id', 1), ('idempotency_key', 1)], name='" + INDEX_NAME + "', sparse=True)")
            return 0

        if report["already_target"]:
            print("\n[APPLY] Index already matches target definition. Nothing to do.")
            return 0
        if not report["safe_to_migrate"]:
            print("\n[ABORT] Duplicate (citizen_id, idempotency_key) pairs exist. Resolve duplicates first.")
            return 2

        await col.drop_index(INDEX_NAME)
        await col.create_index(INDEX_KEYS, **TARGET_OPTIONS)
        post = await inspect_collection(col)
        print(f"\n[APPLY] Migrated. already_target={post['already_target']} index={post['current_index']}")
        return 0 if post["already_target"] else 1
    finally:
        await close_mongo_connection()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
