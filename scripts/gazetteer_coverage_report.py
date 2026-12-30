"""Coverage measurement script for the Mysuru `places` gazetteer collection."""

import asyncio
import os
import re
import sys
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.core.place_normalization import normalize_place_text
from app.db.mongo import close_mongo_connection, get_complaints_db

# Canonical Mysuru localities and landmarks required to audit real OSM completeness
REQUIRED_CHECKLIST: List[Tuple[str, str]] = [
    ("Udayagiri", "locality"),
    ("Gokulam", "locality"),
    ("V.V. Mohalla", "locality"),
    ("Saraswathipuram", "locality"),
    ("Kuvempunagar", "locality"),
    ("Vijayanagar", "locality"),
    ("Jayalakshmipuram", "locality"),
    ("Nazarbad", "locality"),
    ("Bannimantap", "locality"),
    ("Chamundipuram", "locality"),
    ("Subbarayanakere", "locality/park"),
    ("Devaraja Market", "market"),
    ("Metagalli", "locality"),
    ("Siddarthanagar", "locality"),
    ("Lakshmipuram", "locality"),
    ("Hebbal", "locality"),
    ("Yadavagiri", "locality"),
    ("Rajarajeshwari Nagar", "locality"),
    ("Ittigegud", "locality"),
    ("Mandi Mohalla", "locality"),
    ("Agrahara", "locality"),
    ("K.R. Circle", "landmark"),
    ("Mysuru Palace", "landmark"),
    ("Chamundi Hill", "landmark/base"),
    ("Railway Station", "railway_station"),
    ("KSRTC Bus Stand", "bus_stop"),
    ("JSS Hospital", "hospital"),
    ("Maharaja's College", "school"),
    ("Brindavan Gardens", "outside_expected"),
]


async def run_report() -> None:
    db = get_complaints_db()
    try:
        total = await db.places.count_documents({})
        print("=" * 68)
        print("Go-24 Mysuru Gazetteer Coverage Report")
        print("=" * 68)
        print(f"Total places in DB: {total}")

        if total == 0:
            print("WARNING: places collection is empty. Run build_gazetteer.py first.")
            return

        pipeline = [
            {"$group": {"_id": "$type", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}},
        ]
        type_rows = await db.places.aggregate(pipeline).to_list(length=50)
        print("\nCounts by type:")
        for row in type_rows:
            print(f"  {row['_id'] or 'unknown':18s}: {row['count']}")

        kn_count = await db.places.count_documents({"name_kn": {"$ne": ""}})
        pin_count = await db.places.count_documents({"pincode": {"$ne": ""}})
        print(f"\nWith Kannada name (name_kn): {kn_count} / {total} ({100 * kn_count / total:.1f}%)")
        print(f"With postcode tag (pincode): {pin_count} / {total} ({100 * pin_count / total:.1f}%)")

        meta = await db.dataset_metadata.find_one({"code": "osm_mysuru_places"})
        if meta:
            print(f"Import date: {meta.get('import_date')} | Source: {meta.get('attribution')} ({meta.get('license')})")

        print("\nChecklist Coverage (inside Mysuru polygon):")
        found_count = 0
        missing: List[str] = []

        for label, note in REQUIRED_CHECKLIST:
            norm = normalize_place_text(label)
            tokens = [t for t in norm.split(" ") if t]
            first_tok = re.escape(tokens[0]) if tokens else re.escape(norm)
            word_boundary_re = re.compile(rf"(?:^|\s){re.escape(norm)}(?:\s|$)", re.IGNORECASE)

            candidates = (
                await db.places.find(
                    {
                        "$or": [
                            {"normalized_name": {"$regex": word_boundary_re}},
                            {"variants": norm},
                            {"variants": {"$regex": word_boundary_re}},
                            {"tokens": first_tok},
                        ]
                    }
                )
                .sort("priority_weight", -1)
                .limit(50)
                .to_list(length=50)
            )

            best_match: Dict | None = None
            for cand in candidates:
                cand_variants = list(cand.get("variants", [])) + [cand.get("normalized_name", "")]
                if any(norm == v or word_boundary_re.search(v) for v in cand_variants if v):
                    best_match = cand
                    break

            if best_match is None and len(tokens) > 1:
                for cand in candidates:
                    cand_tokens = set(cand.get("tokens", []))
                    if all(tok in cand_tokens for tok in tokens):
                        best_match = cand
                        break

            if best_match:
                found_count += 1
                kn = best_match.get("name_kn") or "-"
                print(
                    f"  [FOUND]   {label:24s} -> {best_match['name']} ({best_match['type']}) | kn: {kn}"
                )
            else:
                missing.append(f"{label} ({note})")
                print(f"  [MISSING] {label:24s} ({note})")

        print(f"\nChecklist summary: {found_count}/{len(REQUIRED_CHECKLIST)} matched.")
        if missing:
            print("Missing entries:")
            for item in missing:
                print(f"  - {item}")
    finally:
        await close_mongo_connection()


if __name__ == "__main__":
    asyncio.run(run_report())
