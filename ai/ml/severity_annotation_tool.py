"""Structured human-verified severity annotation workflow (never fabricates labels).

Usage:
    python ai/ml/severity_annotation_tool.py stats
    python ai/ml/severity_annotation_tool.py validate
    python ai/ml/severity_annotation_tool.py add-review \\
        --evidence-ref path/or/tracking_id \\
        --category pothole --severity LOW \\
        --reviewer-id off-01 --reviewer-role municipal_officer \\
        --notes "Small edge pothole"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANNOTATIONS_PATH = BACKEND_ROOT / "data" / "severity_annotations" / "annotations.jsonl"
RUBRIC_VERSION = "go24-sev-rubric-v1.0"

ALLOWED_CATEGORIES = {
    "pothole",
    "road_crack",
    "road_surface_damage",
    "garbage",
    "no_road_defect",
    "other_unsupported",
}
ALLOWED_SEVERITIES = {"LOW", "MEDIUM", "HIGH", "CANNOT_DETERMINE", "NOT_APPLICABLE"}
ALLOWED_ROLES = {"municipal_officer", "civil_engineer", "dataset_annotator", "admin_reviewer"}


def validate_record(rec: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    if rec.get("label_source") != "HUMAN_VERIFIED":
        errors.append("label_source must be 'HUMAN_VERIFIED' (auto/heuristic labels prohibited)")
    if rec.get("rubric_version") != RUBRIC_VERSION:
        errors.append(f"rubric_version must be '{RUBRIC_VERSION}'")
    if rec.get("issue_category") not in ALLOWED_CATEGORIES:
        errors.append(f"invalid issue_category: {rec.get('issue_category')}")
    sev = rec.get("severity_label")
    if sev not in ALLOWED_SEVERITIES:
        errors.append(f"invalid severity_label: {sev}")
    if rec.get("issue_category") in ("no_road_defect", "other_unsupported") and sev != "NOT_APPLICABLE":
        errors.append("no_road_defect/other_unsupported must use severity_label='NOT_APPLICABLE'")
    if not str(rec.get("reviewer_id") or "").strip():
        errors.append("reviewer_id is required")
    if rec.get("reviewer_role") and rec.get("reviewer_role") not in ALLOWED_ROLES:
        errors.append(f"invalid reviewer_role: {rec.get('reviewer_role')}")
    if not str(rec.get("evidence_ref") or "").strip():
        errors.append("evidence_ref is required")
    ts = str(rec.get("reviewed_at_utc") or "")
    try:
        parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            errors.append("reviewed_at_utc must be timezone-aware UTC ISO-8601")
    except ValueError:
        errors.append("reviewed_at_utc must be valid ISO-8601 timestamp")
    return errors


def build_review_record(
    *,
    evidence_ref: str,
    issue_category: str,
    severity_label: str,
    reviewer_id: str,
    reviewer_role: str = "municipal_officer",
    notes: str = "",
    image_path: Optional[Path] = None,
    visual_heuristic_at_review: Optional[str] = None,
) -> Dict[str, Any]:
    sha = None
    if image_path is not None and image_path.is_file():
        sha = hashlib.sha256(image_path.read_bytes()).hexdigest()
    rec: Dict[str, Any] = {
        "record_id": f"SEV-{uuid.uuid4().hex[:10].upper()}",
        "evidence_ref": evidence_ref.strip(),
        "issue_category": issue_category.strip().lower(),
        "severity_label": severity_label.strip().upper(),
        "label_source": "HUMAN_VERIFIED",
        "reviewer_id": reviewer_id.strip(),
        "reviewer_role": reviewer_role.strip().lower(),
        "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
        "rubric_version": RUBRIC_VERSION,
        "notes": notes.strip()[:500],
        "visual_heuristic_at_review": visual_heuristic_at_review,
    }
    if sha:
        rec["image_sha256"] = sha
    errs = validate_record(rec)
    if errs:
        raise ValueError("; ".join(errs))
    return rec


def load_annotations(path: Path = DEFAULT_ANNOTATIONS_PATH) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def summarize_annotations(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    by_cat: Counter[str] = Counter()
    by_sev: Counter[str] = Counter()
    by_pair: Counter[str] = Counter()
    reviewers = set()
    total = 0
    for rec in records:
        total += 1
        cat = str(rec.get("issue_category"))
        sev = str(rec.get("severity_label"))
        by_cat[cat] += 1
        by_sev[sev] += 1
        by_pair[f"{cat}:{sev}"] += 1
        reviewers.add(str(rec.get("reviewer_id")))
    ready_for_training = all(
        by_pair[f"{cat}:{sev}"] >= 50
        for cat in ("pothole", "road_crack", "road_surface_damage")
        for sev in ("LOW", "MEDIUM", "HIGH")
    )
    return {
        "total_human_verified": total,
        "unique_reviewers": len(reviewers),
        "by_category": dict(by_cat),
        "by_severity": dict(by_sev),
        "by_category_severity": dict(by_pair),
        "ready_for_supervised_training": ready_for_training,
        "min_per_cell_recommended": 50,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Go-24 Human-Verified Severity Annotation CLI")
    parser.add_argument("--file", type=Path, default=DEFAULT_ANNOTATIONS_PATH)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("stats")
    sub.add_parser("validate")

    add_p = sub.add_parser("add-review")
    add_p.add_argument("--evidence-ref", required=True)
    add_p.add_argument("--category", required=True, choices=sorted(ALLOWED_CATEGORIES))
    add_p.add_argument("--severity", required=True, choices=sorted(ALLOWED_SEVERITIES))
    add_p.add_argument("--reviewer-id", required=True)
    add_p.add_argument("--reviewer-role", default="municipal_officer", choices=sorted(ALLOWED_ROLES))
    add_p.add_argument("--notes", default="")
    add_p.add_argument("--image-path", type=Path, default=None)
    add_p.add_argument("--heuristic", default=None)

    args = parser.parse_args()
    if args.cmd == "stats":
        print(json.dumps(summarize_annotations(load_annotations(args.file)), indent=2))
        return 0
    if args.cmd == "validate":
        records = load_annotations(args.file)
        bad = 0
        for i, rec in enumerate(records, 1):
            errs = validate_record(rec)
            if errs:
                bad += 1
                print(f"Line {i}: {errs}")
        print(f"Validated {len(records)} record(s); invalid={bad}")
        return 1 if bad else 0
    if args.cmd == "add-review":
        rec = build_review_record(
            evidence_ref=args.evidence_ref,
            issue_category=args.category,
            severity_label=args.severity,
            reviewer_id=args.reviewer_id,
            reviewer_role=args.reviewer_role,
            notes=args.notes,
            image_path=args.image_path,
            visual_heuristic_at_review=args.heuristic,
        )
        args.file.parent.mkdir(parents=True, exist_ok=True)
        with args.file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
