"""Mandatory 13-Case Real-World Inference Test Suite for Go-24 v0.6.0 vs Legacy Ensemble.

Runs the ACTUAL production `Go24V06Provider` AND `CivicEnsembleProvider` on real photos
from the repo's held-out test set / datasets (plus clearly tagged synthetic/transformed
edge controls where needed: shadows, markings, blur, small vs large pothole scale).
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

BACKEND_ROOT = Path(__file__).resolve().parents[2]
AI_ROOT = BACKEND_ROOT / "ai"
DATASETS_ROOT = AI_ROOT / "datasets"
OUT_DIR = AI_ROOT / "ml" / "exports" / "v0.6.0-go24-road-defect-suite"
os.chdir(BACKEND_ROOT)
sys.path.insert(0, str(BACKEND_ROOT))

from app.services.ai.civic_ensemble_provider import CivicEnsembleProvider  # noqa: E402
from app.services.ai.go24_v06_provider import Go24V06Provider  # noqa: E402


def _resolve(raw: str) -> Path:
    n = raw.replace("\\", "/")
    if n.startswith("Go24_Professional_Dataset/"):
        return DATASETS_ROOT / n
    if n.startswith("ml/"):
        return AI_ROOT / n
    return DATASETS_ROOT / n


def _to_jpg(im: Image.Image, q: int = 88) -> bytes:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=q)
    return buf.getvalue()


def _make_clean_with_shadow(base_path: Path) -> bytes:
    im = Image.open(base_path).convert("RGB")
    im.thumbnail((800, 800))
    arr = np.asarray(im, dtype=np.float32)
    h, w = arr.shape[:2]
    # Diagonal soft shadow across road
    yy, xx = np.mgrid[0:h, 0:w]
    mask = (xx * 0.6 + yy * 0.8) < (w * 0.45)
    arr[mask] *= 0.68
    return _to_jpg(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)))


def _make_clean_with_markings(base_path: Path) -> bytes:
    im = Image.open(base_path).convert("RGB")
    im.thumbnail((800, 800))
    d = ImageDraw.Draw(im)
    w, h = im.size
    d.polygon([(int(w * 0.46), h), (int(w * 0.49), int(h * 0.35)), (int(w * 0.51), int(h * 0.35)), (int(w * 0.54), h)], fill=(235, 235, 230))
    return _to_jpg(im)


def _make_blurry(base_path: Path) -> bytes:
    im = Image.open(base_path).convert("RGB")
    im.thumbnail((640, 640))
    return _to_jpg(im.filter(ImageFilter.GaussianBlur(radius=9.0)), q=70)


def _pick_test_images() -> Dict[str, List[Path]]:
    rows = list(csv.DictReader((AI_ROOT / "improvement" / "02_DATASET_MANIFESTS" / "unified_4class_test.csv").open(encoding="utf-8")))
    by: Dict[str, List[Path]] = {"clean_scene": [], "pothole": [], "other": []}
    for r in rows:
        lbl = r["label"]
        if lbl in by:
            p = _resolve(r["image_path"])
            if p.exists():
                by[lbl].append(p)
    # Add crack photos from legacy validation folder
    crack_dir = DATASETS_ROOT / "Go-24 dataset" / "validation" / "road crack"
    by["road_crack"] = [p for p in sorted(crack_dir.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png")][:20]
    return by


def _score_defect_area(path: Path, kind: str) -> float:
    arr = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return -1.0
    h, w = bgr.shape[:2]
    sc = 320.0 / max(1, min(h, w))
    work = cv2.resize(bgr, (max(64, int(w * sc)), max(64, int(h * sc))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    wh = gray.shape[0]
    roi = gray[int(wh * 0.22):, :]
    blur = cv2.GaussianBlur(roi, (5, 5), 0)
    bg = cv2.medianBlur(blur, 51)
    darker = np.clip(bg.astype(np.int16) - blur.astype(np.int16), 0, 255).astype(np.uint8)
    if kind == "pothole":
        _, mask = cv2.threshold(darker, 24, 255, cv2.THRESH_BINARY)
        return float(np.mean(mask > 0) * 100.0)
    edges = cv2.Canny(blur, 60, 150)
    _, dl = cv2.threshold(darker, 18, 255, cv2.THRESH_BINARY)
    return float(np.mean((dl > 0) & (edges > 0)) * 100.0)


async def main() -> None:
    by = _pick_test_images()
    clean_imgs = by["clean_scene"]
    pot_imgs = sorted(by["pothole"][:40], key=lambda p: _score_defect_area(p, "pothole"))
    crack_imgs = sorted(by["road_crack"], key=lambda p: _score_defect_area(p, "crack"))
    other_imgs = by["other"]

    cases: List[Tuple[str, str, str, bytes]] = [
        ("1_normal_road", "NO_ROAD_DEFECT", "n/a", clean_imgs[0].read_bytes()),
        ("2_clean_asphalt", "NO_ROAD_DEFECT", "n/a", clean_imgs[3].read_bytes()),
        ("3_road_with_shadows", "NO_ROAD_DEFECT", "n/a", _make_clean_with_shadow(clean_imgs[5])),
        ("4_road_with_markings", "NO_ROAD_DEFECT", "n/a", _make_clean_with_markings(clean_imgs[7])),
        ("5_repaired_normal_road", "NO_ROAD_DEFECT", "n/a", clean_imgs[12].read_bytes()),
        ("6_small_pothole", "POTHOLE", "low", pot_imgs[1].read_bytes()),
        ("7_medium_pothole", "POTHOLE", "medium", pot_imgs[len(pot_imgs) // 2].read_bytes()),
        ("8_large_pothole", "POTHOLE", "high", pot_imgs[-2].read_bytes()),
        ("9_minor_road_crack", "ROAD_CRACK", "low", crack_imgs[0].read_bytes()),
        ("10_moderate_road_crack", "ROAD_CRACK", "medium", crack_imgs[len(crack_imgs) // 2].read_bytes()),
        ("11_extensive_road_crack", "ROAD_CRACK", "high", crack_imgs[-1].read_bytes()),
        ("12_unrelated_photo", "NO_ROAD_ISSUE", "n/a", other_imgs[2].read_bytes()),
        ("13_blurry_photo", "UNCERTAIN", "pending", _make_blurry(pot_imgs[len(pot_imgs) // 2])),
    ]

    v06 = Go24V06Provider()
    legacy = CivicEnsembleProvider()
    assert v06.is_loaded, "v0.6.0 model not loaded!"

    print(f"{'CASE':<24} {'EXPECTED':<16} {'LEGACY (pred / sev)':<28} {'v0.6.0 (status / fine / sev / conf)':<52}")
    print("-" * 124)
    report_rows = []
    for name, exp_cls, exp_sev, raw_bytes in cases:
        lr = await legacy.analyse(raw_bytes, "other")
        vr = await v06.analyse(raw_bytes, "other")
        leg_str = f"{lr.fine_category} / {lr.severity} ({lr.category_confidence:.0%})"
        v06_str = f"{vr.defect_presence_status} / {vr.fine_category} / {vr.severity} ({vr.category_confidence:.0%})"
        print(f"{name:<24} {exp_cls + '/' + exp_sev:<16} {leg_str:<28} {v06_str:<52}")
        report_rows.append({
            "case": name,
            "expected_class": exp_cls,
            "expected_severity": exp_sev,
            "legacy": {
                "fine_category": lr.fine_category,
                "severity": lr.severity,
                "confidence": lr.category_confidence,
                "is_civic_issue": lr.is_civic_issue,
            },
            "v06": {
                "defect_presence_status": vr.defect_presence_status,
                "defect_presence_confidence": vr.defect_presence_confidence,
                "fine_category": vr.fine_category,
                "category_confidence": vr.category_confidence,
                "severity": vr.severity,
                "severity_source": vr.severity_source,
                "severity_evidence": vr.severity_evidence,
                "uncertainty_status": vr.uncertainty_status,
                "is_civic_issue": vr.is_civic_issue,
            },
        })

    out_p = OUT_DIR / "mandatory_13_case_results.json"
    out_p.write_text(json.dumps(report_rows, indent=2), encoding="utf-8")
    print(f"\nSaved 13-case comparison to {out_p}")


if __name__ == "__main__":
    asyncio.run(main())
