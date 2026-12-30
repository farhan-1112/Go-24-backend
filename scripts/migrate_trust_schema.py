"""Idempotent migration script: backfills canonical nested `evidence[i].trust`
objects for any legacy complaint documents storing flat `trust_score`/`trust_band`.

Usage:
    python scripts/migrate_trust_schema.py --dry-run
    python scripts/migrate_trust_schema.py --apply
"""

import argparse
import sys
from pathlib import Path

import certifi
import pymongo

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings  # noqa: E402
from app.services.evidence_service import compute_trust_band  # noqa: E402


def migrate_complaints_collection(col, apply_changes: bool = False) -> dict:
    """Finds documents with flat evidence trust fields and normalizes them into nested `trust`."""
    scanned = 0
    already_nested = 0
    needs_migration = 0
    updated = 0

    for doc in col.find({}, {"tracking_id": 1, "evidence": 1}):
        scanned += 1
        ev_list = doc.get("evidence") or []
        if not ev_list:
            continue

        changed = False
        new_ev_list = []
        for ev in ev_list:
            if not isinstance(ev, dict):
                new_ev_list.append(ev)
                continue

            if isinstance(ev.get("trust"), dict) and "score" in ev["trust"]:
                # Ensure band conforms to canonical thresholds if needed
                score = ev["trust"].get("score")
                if isinstance(score, (int, float)):
                    expected_band = compute_trust_band(int(score))
                    if ev["trust"].get("band") != expected_band:
                        ev["trust"]["band"] = expected_band
                        changed = True
                already_nested += 1
                new_ev_list.append(ev)
                continue

            # Legacy flat format -> construct nested trust dict while preserving existing checks
            score = ev.get("trust_score")
            if score is None and ev.get("trust_band") is None:
                new_ev_list.append(ev)
                continue

            norm_score = int(score) if isinstance(score, (int, float)) else 50
            norm_band = compute_trust_band(norm_score) if isinstance(score, (int, float)) else (ev.get("trust_band") or "medium")
            ev_copy = dict(ev)
            ev_copy["trust"] = {
                "score": norm_score,
                "band": norm_band,
                "flags": list(ev.get("flags", [])),
                "breakdown": dict(ev.get("breakdown", {})) if isinstance(ev.get("breakdown"), dict) else {},
            }
            changed = True
            new_ev_list.append(ev_copy)

        if changed:
            needs_migration += 1
            if apply_changes:
                col.update_one({"_id": doc["_id"]}, {"$set": {"evidence": new_ev_list}})
                updated += 1

    return {
        "scanned": scanned,
        "already_nested_items": already_nested,
        "docs_needing_migration": needs_migration,
        "docs_updated": updated,
    }


def main():
    parser = argparse.ArgumentParser(description="Backfill nested evidence.trust schema.")
    parser.add_argument("--apply", action="store_true", help="Write changes to MongoDB (default is dry-run)")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without modifying MongoDB")
    args = parser.parse_args()

    client_kwargs = {"serverSelectionTimeoutMS": 8000}
    if settings.MONGO_URI.startswith("mongodb+srv://") or "mongodb.net" in settings.MONGO_URI:
        client_kwargs["tlsCAFile"] = certifi.where()

    client = pymongo.MongoClient(settings.MONGO_URI, **client_kwargs)
    col = client[settings.MONGO_DB_COMPLAINTS]["complaints"]
    stats = migrate_complaints_collection(col, apply_changes=bool(args.apply and not args.dry_run))
    print(stats)


if __name__ == "__main__":
    main()
