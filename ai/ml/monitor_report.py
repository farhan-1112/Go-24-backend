"""Read-only monitoring report summarizing live AI vision predictions, confidence
distributions, skips/failures, mismatch rates, and officer feedback agreement.
"""

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

ML_ROOT = Path(__file__).resolve().parent
REPO_ROOT = ML_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


CONFIDENCE_BUCKETS = [
    ("0.0-0.5", 0.0, 0.5),
    ("0.5-0.6", 0.5, 0.6),
    ("0.6-0.7", 0.6, 0.7),
    ("0.7-0.8", 0.7, 0.8),
    ("0.8-0.9", 0.8, 0.9),
    ("0.9-1.0", 0.9, 1.00001),
]


def _bucket_for_conf(conf: Optional[float]) -> Optional[str]:
    if conf is None:
        return None
    val = float(conf)
    for label, lo, hi in CONFIDENCE_BUCKETS:
        if lo <= val < hi:
            return label
    return None


def compute_monitoring_metrics(
    complaints: Iterable[Dict[str, Any]],
    feedback_docs: Iterable[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregates AI prediction health and officer agreement metrics in memory."""
    status_counts: Counter = Counter()
    skip_reasons: Counter = Counter()
    fail_reasons: Counter = Counter()
    predicted_classes: Counter = Counter()
    conf_histogram: Dict[str, int] = {label: 0 for label, _, _ in CONFIDENCE_BUCKETS}

    completed_total = 0
    mismatch_flagged = 0
    total_complaints = 0

    for doc in complaints:
        total_complaints += 1
        ev_list = doc.get("evidence") or []
        ai = (ev_list[0].get("ai") if ev_list else None) or {}
        st = ai.get("status") or "pending"
        status_counts[st] += 1

        if st == "skipped":
            reason = str(ai.get("error") or "unspecified")[:80]
            skip_reasons[reason] += 1
        elif st == "failed":
            reason = str(ai.get("error") or "unspecified")[:80]
            fail_reasons[reason] += 1
        elif st == "completed":
            completed_total += 1
            pred = str(ai.get("category") or "unknown")
            predicted_classes[pred] += 1
            bucket = _bucket_for_conf(ai.get("category_confidence"))
            if bucket:
                conf_histogram[bucket] += 1
            if doc.get("category_mismatch") is True:
                mismatch_flagged += 1

    mismatch_rate = round(mismatch_flagged / completed_total, 4) if completed_total else 0.0

    # Officer feedback aggregation
    total_feedback = 0
    agreed_total = 0
    by_predicted: Dict[str, Dict[str, int]] = {}
    correction_pairs: Counter = Counter()

    for fb in feedback_docs:
        total_feedback += 1
        pred = str(fb.get("predicted_category") or "unknown")
        corr = str(fb.get("corrected_category") or "unknown")
        is_ok = bool(fb.get("is_correct"))

        slot = by_predicted.setdefault(pred, {"total": 0, "agreed": 0, "disagreed": 0})
        slot["total"] += 1
        if is_ok:
            agreed_total += 1
            slot["agreed"] += 1
        else:
            slot["disagreed"] += 1
            correction_pairs[f"{pred} -> {corr}"] += 1

    agreement_rate = round(agreed_total / total_feedback, 4) if total_feedback else None
    per_class_agreement = {
        cls: {
            **counts,
            "agreement_rate": round(counts["agreed"] / counts["total"], 4)
            if counts["total"]
            else None,
        }
        for cls, counts in sorted(by_predicted.items())
    }

    return {
        "total_complaints": total_complaints,
        "ai_status_counts": dict(status_counts),
        "skip_reasons": dict(skip_reasons.most_common(10)),
        "fail_reasons": dict(fail_reasons.most_common(10)),
        "predicted_class_counts": dict(predicted_classes),
        "confidence_histogram": conf_histogram,
        "completed_count": completed_total,
        "mismatch_flagged_count": mismatch_flagged,
        "mismatch_flag_rate": mismatch_rate,
        "feedback_summary": {
            "total_feedback": total_feedback,
            "agreed": agreed_total,
            "disagreed": total_feedback - agreed_total,
            "agreement_rate": agreement_rate,
            "by_predicted_class": per_class_agreement,
            "top_corrections": dict(correction_pairs.most_common(15)),
        },
    }


def render_markdown_report(metrics: Dict[str, Any], days: int) -> str:
    fb = metrics["feedback_summary"]
    lines = [
        f"# Go-24 AI Vision Monitoring Report (Last {days} Days)",
        "",
        f"- **Generated At:** {datetime.now(timezone.utc).isoformat()}",
        f"- **Total Complaints Analyzed:** {metrics['total_complaints']}",
        f"- **Completed AI Predictions:** {metrics['completed_count']}",
        f"- **Mismatch Flags:** {metrics['mismatch_flagged_count']} ({metrics['mismatch_flag_rate'] * 100:.2f}%)",
        "",
        "## AI Status Breakdown",
    ]
    for k, v in sorted(metrics["ai_status_counts"].items()):
        lines.append(f"- `{k}`: {v}")

    lines.extend(["", "## Predicted Class Counts"])
    for k, v in sorted(metrics["predicted_class_counts"].items()):
        lines.append(f"- `{k}`: {v}")

    lines.extend(["", "## Confidence Histogram", "| Bucket | Count |", "|---|---:|"])
    for bucket, count in metrics["confidence_histogram"].items():
        lines.append(f"| {bucket} | {count} |")

    lines.extend(
        [
            "",
            "## Officer Agreement Summary",
            f"- **Total Feedback Entries:** {fb['total_feedback']}",
            f"- **Overall Agreement Rate:** {fb['agreement_rate'] if fb['agreement_rate'] is not None else 'N/A'}",
            "",
            "| Predicted Class | Total | Agreed | Disagreed | Agreement Rate |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for cls, stats in fb["by_predicted_class"].items():
        lines.append(
            f"| `{cls}` | {stats['total']} | {stats['agreed']} | {stats['disagreed']} | {stats['agreement_rate']} |"
        )

    if fb["top_corrections"]:
        lines.extend(["", "## Top Correction Pairs"])
        for pair, cnt in fb["top_corrections"].items():
            lines.append(f"- `{pair}`: {cnt}")

    if metrics["skip_reasons"] or metrics["fail_reasons"]:
        lines.extend(["", "## Skip & Failure Reasons"])
        for r, c in metrics["skip_reasons"].items():
            lines.append(f"- SKIP `{r}`: {c}")
        for r, c in metrics["fail_reasons"].items():
            lines.append(f"- FAIL `{r}`: {c}")

    return "\n".join(lines) + "\n"


def fetch_monitoring_metrics_from_mongo(
    *, mongo_uri: str, db_name: str, days: int
) -> Dict[str, Any]:
    from pymongo import MongoClient

    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    client = MongoClient(mongo_uri, serverSelectionTimeoutMS=8000)
    try:
        db = client[db_name]
        complaints = list(
            db.complaints.find(
                {"created_at": {"$gte": cutoff}},
                {"_id": 0, "category": 1, "category_mismatch": 1, "evidence.ai": 1},
            )
        )
        feedback_docs = list(
            db.ai_feedback.find(
                {"updated_at": {"$gte": cutoff}},
                {
                    "_id": 0,
                    "is_correct": 1,
                    "predicted_category": 1,
                    "corrected_category": 1,
                    "model_version": 1,
                },
            )
        )
    finally:
        client.close()
    return compute_monitoring_metrics(complaints, feedback_docs)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate read-only AI vision monitoring metrics.")
    parser.add_argument("--mongo-uri", default=os.environ.get("MONGO_URI", "mongodb://localhost:27017"))
    parser.add_argument("--db-name", default=os.environ.get("MONGO_DB_COMPLAINTS", "go24_complaints"))
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--out", type=Path, default=None, help="Optional Markdown report path.")
    args = parser.parse_args()

    metrics = fetch_monitoring_metrics_from_mongo(
        mongo_uri=args.mongo_uri,
        db_name=args.db_name,
        days=args.days,
    )
    print(json.dumps(metrics, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(render_markdown_report(metrics, args.days), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
