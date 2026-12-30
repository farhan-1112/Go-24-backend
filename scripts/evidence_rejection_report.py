"""Aggregated privacy-safe report of pre-create evidence rejections.

Usage:
    python scripts/evidence_rejection_report.py --days 7
"""

import argparse
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable

import certifi
import pymongo

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.core.config import settings  # noqa: E402
from app.core.utils import haversine_distance_meters  # noqa: E402


def _distance_bucket(doc: Dict[str, Any]) -> str:
    pin_lat = doc.get("pin_lat")
    pin_lng = doc.get("pin_lng")
    b_lat = doc.get("browser_lat")
    b_lng = doc.get("browser_lng")
    if pin_lat is None or pin_lng is None or b_lat is None or b_lng is None:
        return "no_browser_gps"
    dist = haversine_distance_meters((pin_lat, pin_lng), (b_lat, b_lng))
    if dist <= 100:
        return "<=100m"
    if dist <= 500:
        return "101-500m"
    if dist <= 1000:
        return "501-1000m"
    return ">1000m"


def summarize_rejections(docs: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes aggregated, non-PII summary statistics from rejection records."""
    reason_counts: Counter[str] = Counter()
    daily_counts: Counter[str] = Counter()
    version_counts: Counter[str] = Counter()
    software_counts: Counter[str] = Counter()
    distance_counts: Counter[str] = Counter()
    total = 0

    for doc in docs:
        total += 1
        reason_counts[str(doc.get("reason_code") or "UNKNOWN")] += 1
        version_counts[str(doc.get("rules_version") or "unknown")] += 1
        distance_counts[_distance_bucket(doc)] += 1

        sw = (doc.get("exif_software") or "").strip()
        if sw:
            software_counts[sw[:48]] += 1

        created = doc.get("created_at")
        if isinstance(created, datetime):
            daily_counts[created.strftime("%Y-%m-%d")] += 1

    return {
        "total": total,
        "by_reason": dict(reason_counts.most_common()),
        "by_day": dict(sorted(daily_counts.items())),
        "by_rules_version": dict(version_counts.most_common()),
        "by_distance_bucket": dict(distance_counts.most_common()),
        "top_software_tags": dict(software_counts.most_common(10)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Go-24 Evidence Rejection Summary (non-PII)")
    parser.add_argument("--days", type=int, default=7, help="Lookback window in days (default: 7)")
    args = parser.parse_args()

    kwargs: Dict[str, Any] = {"serverSelectionTimeoutMS": 5000}
    if settings.MONGO_URI.startswith("mongodb+srv://") or "mongodb.net" in settings.MONGO_URI:
        kwargs["tlsCAFile"] = certifi.where()

    client = pymongo.MongoClient(settings.MONGO_URI, **kwargs)
    db = client[settings.MONGO_DB_COMPLAINTS]
    cutoff = datetime.now(timezone.utc) - timedelta(days=max(1, args.days))

    cursor = db.evidence_rejections.find(
        {"created_at": {"$gte": cutoff}},
        {
            "_id": 0,
            "reason_code": 1,
            "rules_version": 1,
            "exif_software": 1,
            "pin_lat": 1,
            "pin_lng": 1,
            "browser_lat": 1,
            "browser_lng": 1,
            "created_at": 1,
        },
    )
    summary = summarize_rejections(cursor)
    client.close()

    print(f"Go-24 Evidence Rejection Report (last {args.days} days)")
    print(f"Total Rejections: {summary['total']}")
    print("By Reason Code:")
    for code, cnt in summary["by_reason"].items():
        print(f"  - {code}: {cnt}")
    print("By Day (UTC):")
    for day, cnt in summary["by_day"].items():
        print(f"  - {day}: {cnt}")
    print("By Distance Bucket (browser vs pin):")
    for bucket, cnt in summary["by_distance_bucket"].items():
        print(f"  - {bucket}: {cnt}")
    if summary["top_software_tags"]:
        print("Top Software Tags:")
        for sw, cnt in summary["top_software_tags"].items():
            print(f"  - {sw}: {cnt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
