"""Go-24 v0.6.0 Road Defect Detection & Classification Suite — Leakage-Free Training & Export.

Fixes the 4 real root causes discovered in the ML audit:
  1. Active `civic_issue_model.joblib` has ZERO normal-road images (0% clean-road specificity).
  2. Active `civic_issue_model.joblib` hard-codes `pothole -> HIGH`, `road crack -> MEDIUM` (NO LOW!).
  3. Active `civic_issue_model.joblib` has sklearn 1.9.1 -> 1.8.0 version mismatch + zero calibration.
  4. `v0.5.0` does not separate `road_crack` or `road_surface_damage` (broken road) from `pothole`.

Builds a 6-class, SHA-256-deduplicated, leakage-free dataset from real images already in the repo:
  - no_road_defect       (clean/normal roads from Go24_Professional_Dataset consensus)
  - pothole              (Go24_Professional_Dataset consensus + disjoint Go-24 dataset/train/pothole)
  - road_crack           (Go-24 dataset/{train,validation}/road crack, split 70/15/15 by SHA-256)
  - road_surface_damage  (Go-24 dataset/{train,validation}/broken road, split 70/15/15 by SHA-256)
  - garbage              (Go24_Professional_Dataset consensus + disjoint Go-24 dataset/train/garbage dump)
  - other_unsupported    (unrelated photos from ml/data/other/)

Exports winning ONNX candidate + manifest + complete evaluation report + old-vs-new comparison
to `backend/ai/ml/exports/v0.6.0-go24-road-defect-suite/` without touching `backend/models/`.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

BACKEND_ROOT = Path(__file__).resolve().parents[2]
AI_ROOT = BACKEND_ROOT / "ai"
ML_ROOT = AI_ROOT / "ml"
DATASETS_ROOT = AI_ROOT / "datasets"
IMP_MANIFESTS = AI_ROOT / "improvement" / "02_DATASET_MANIFESTS"
OUT_DIR = ML_ROOT / "exports" / "v0.6.0-go24-road-defect-suite"

sys.path.insert(0, str(BACKEND_ROOT))
sys.path.insert(0, str(AI_ROOT))

from app.services.ai.civic_features import extract_features  # noqa: E402
from ml.train_mobilenetv2_onnx import (  # noqa: E402
    BACKBONE_SHA256,
    build_feature_extractor_onnx,
    export_grafted_mobilenetv2_onnx,
    verify_backbone,
)

SEED = 20261230
CLASSES = [
    "no_road_defect",
    "pothole",
    "road_crack",
    "road_surface_damage",
    "garbage",
    "other_unsupported",
]
C2I = {c: i for i, c in enumerate(CLASSES)}
DEFECT_INDICES = [C2I["pothole"], C2I["road_crack"], C2I["road_surface_damage"]]
CIVIC_INDICES = [C2I["pothole"], C2I["road_crack"], C2I["road_surface_damage"], C2I["garbage"]]

PREPROCESS_SPEC = {
    "resize_short_side": 256,
    "crop_size": 224,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "backend_max_side_px": 1600,
    "backend_jpeg_quality": 80,
}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_manifest_path(raw: str) -> Path:
    norm = raw.replace("\\", "/")
    if norm.startswith("Go24_Professional_Dataset/"):
        return DATASETS_ROOT / norm
    if norm.startswith("ml/"):
        return AI_ROOT / norm
    if norm.startswith("Go-24 dataset/"):
        return DATASETS_ROOT / norm
    p = Path(norm)
    return p if p.is_absolute() else (BACKEND_ROOT / norm)


def softmax(logits: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = logits / max(1e-4, float(t))
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    def nll(t: float) -> float:
        p = np.clip(softmax(logits, t), 1e-12, 1.0)
        return float(log_loss(y, p, labels=list(range(logits.shape[1]))))
    return float(minimize_scalar(nll, bounds=(0.25, 6.0), method="bounded").x)


def compute_ece_and_bins(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> Tuple[float, List[Dict[str, Any]]]:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    bins = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        m = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(m.sum())
        if cnt > 0:
            acc = float(accs[m].mean())
            conf = float(confs[m].mean())
            ece += (cnt / n) * abs(acc - conf)
            bins.append({"range": [round(lo, 2), round(hi, 2)], "count": cnt, "accuracy": round(acc, 4), "confidence": round(conf, 4)})
    return float(ece), bins


def compute_brier_multiclass(probs: np.ndarray, y_true: np.ndarray) -> float:
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def load_sanitized_pil(path: Path) -> Image.Image:
    Image.MAX_IMAGE_PIXELS = 50_000_000
    with Image.open(path) as im:
        im.load()
        img = ImageOps.exif_transpose(im).convert("RGB")
        if max(img.size) > PREPROCESS_SPEC["backend_max_side_px"]:
            img.thumbnail((PREPROCESS_SPEC["backend_max_side_px"], PREPROCESS_SPEC["backend_max_side_px"]), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=PREPROCESS_SPEC["backend_jpeg_quality"])
        buf.seek(0)
        san = Image.open(buf).convert("RGB")
        san.load()
        return san


def pil_to_nchw(img: Image.Image) -> np.ndarray:
    rs = PREPROCESS_SPEC["resize_short_side"]
    cs = PREPROCESS_SPEC["crop_size"]
    mean = np.asarray(PREPROCESS_SPEC["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(PREPROCESS_SPEC["std"], dtype=np.float32).reshape(1, 1, 3)
    w, h = img.size
    if w < h:
        nw, nh = rs, max(cs, int(round(h * (rs / w))))
    else:
        nh, nw = rs, max(cs, int(round(w * (rs / h))))
    if (nw, nh) != (w, h):
        img = img.resize((nw, nh), Image.Resampling.BILINEAR)
    left = max(0, (img.width - cs) // 2)
    top = max(0, (img.height - cs) // 2)
    crop = img.crop((left, top, left + cs, top + cs))
    arr = np.asarray(crop, dtype=np.float32) / 255.0
    normed = (arr - mean) / std
    return np.ascontiguousarray(np.transpose(normed, (2, 0, 1)), dtype=np.float32)


def phone_augment(im: Image.Image, rng: random.Random) -> Image.Image:
    out = im.copy()
    if rng.random() < 0.5:
        out = out.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.7:
        w, h = out.size
        sc = rng.uniform(0.76, 0.96)
        nw, nh = max(64, int(w * sc)), max(64, int(h * sc))
        x0 = rng.randint(0, max(0, w - nw))
        y0 = rng.randint(0, max(0, h - nh))
        out = out.crop((x0, y0, x0 + nw, y0 + nh))
    if rng.random() < 0.75:
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.55, 1.30))
    if rng.random() < 0.7:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.80, 1.30))
        out = ImageEnhance.Color(out).enhance(rng.uniform(0.75, 1.25))
    if rng.random() < 0.25:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.6)))
    return out


def build_leakage_free_dataset() -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Builds 6-class train/val/test with strict SHA-256 deduplication across ALL splits."""
    rng = random.Random(SEED)
    label_map = {
        "clean_scene": "no_road_defect",
        "pothole": "pothole",
        "garbage": "garbage",
        "other": "other_unsupported",
    }
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    seen_sha: Dict[str, str] = {}
    dup_dropped = 0
    missing_files = 0

    # 1. Load untouched unified_4class splits (test -> val -> train priority prevents leakage into test!)
    for src_name, dst_name in [
        ("unified_4class_test.csv", "test"),
        ("unified_4class_validation.csv", "val"),
        ("unified_4class_train.csv", "train"),
    ]:
        rows = list(csv.DictReader((IMP_MANIFESTS / src_name).open(encoding="utf-8")))
        for r in rows:
            cls = label_map.get(r["label"])
            if not cls:
                continue
            p = resolve_manifest_path(r["image_path"])
            if not p.exists():
                missing_files += 1
                continue
            h = r.get("sha256") or sha256_file(p)
            if h in seen_sha:
                dup_dropped += 1
                continue
            seen_sha[h] = dst_name
            splits[dst_name].append({
                "path": str(p),
                "label": cls,
                "sha256": h,
                "source": "unified_4class",
                "original_label": r["label"],
            })

    # 2. Add legacy Go-24 dataset: road_crack, road_surface_damage (broken road), and extra train pothole/garbage
    legacy_root = DATASETS_ROOT / "Go-24 dataset"
    def _collect_unique(folder_names: List[str]) -> List[Tuple[Path, str]]:
        out = []
        for split_sub in ("train", "validation"):
            for fn in folder_names:
                d = legacy_root / split_sub / fn
                if not d.exists():
                    continue
                for p in sorted(d.iterdir()):
                    if p.suffix.lower() not in IMG_EXTS:
                        continue
                    h = sha256_file(p)
                    if h in seen_sha:
                        continue
                    seen_sha[h] = "legacy_pending"
                    out.append((p, h))
        return out

    # road_crack -> stratified 70/15/15 split by unique SHA-256
    for target_cls, folder_name in [("road_crack", "road crack"), ("road_surface_damage", "broken road")]:
        items = _collect_unique([folder_name])
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, int(round(n * 0.15)))
        n_val = max(1, int(round(n * 0.15)))
        for idx, (p, h) in enumerate(items):
            dst = "test" if idx < n_test else ("val" if idx < n_test + n_val else "train")
            seen_sha[h] = dst
            splits[dst].append({
                "path": str(p),
                "label": target_cls,
                "sha256": h,
                "source": f"legacy_{folder_name}",
                "original_label": folder_name,
            })

    # Disjoint legacy train pothole & garbage ONLY into TRAIN split (never polluting val/test!)
    for target_cls, folder_name in [("pothole", "pothole"), ("garbage", "garbage dump")]:
        d = legacy_root / "train" / folder_name
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in IMG_EXTS:
                continue
            h = sha256_file(p)
            if h in seen_sha:
                dup_dropped += 1
                continue
            seen_sha[h] = "train"
            splits["train"].append({
                "path": str(p),
                "label": target_cls,
                "sha256": h,
                "source": f"legacy_train_{folder_name}",
                "original_label": folder_name,
            })

    # Verify ZERO SHA-256 leakage across splits
    s_tr = {x["sha256"] for x in splits["train"]}
    s_va = {x["sha256"] for x in splits["val"]}
    s_te = {x["sha256"] for x in splits["test"]}
    assert not (s_tr & s_va), "Leakage between train and val!"
    assert not (s_tr & s_te), "Leakage between train and test!"
    assert not (s_va & s_te), "Leakage between val and test!"

    audit = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "classes": CLASSES,
        "zero_sha256_leakage": True,
        "duplicates_dropped": dup_dropped,
        "missing_files_skipped": missing_files,
        "counts": {
            sp: {
                "total": len(items),
                "by_class": {c: sum(1 for x in items if x["label"] == c) for c in CLASSES},
            }
            for sp, items in splits.items()
        },
        "severity_label_note": (
            "0 human-verified LOW/MEDIUM/HIGH severity labels exist on disk "
            "(only 2 UNVERIFIED_AI SMALL potholes in severity_distribution.csv). "
            "Therefore severity is NOT trained as a fake supervised head."
        ),
    }
    return splits, audit


def extract_mobilenet_features(
    items: List[Dict[str, Any]],
    feat_sess: ort.InferenceSession,
    in_name: str,
    *,
    augment_classes: Optional[Dict[str, int]] = None,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    rng = random.Random(seed)
    xs: List[np.ndarray] = []
    ys: List[int] = []
    meta: List[Dict[str, Any]] = []

    def _prep(it: Dict[str, Any]) -> Tuple[Optional[Image.Image], Dict[str, Any]]:
        try:
            return load_sanitized_pil(Path(it["path"])), it
        except Exception:
            return None, it

    batch_tensors: List[np.ndarray] = []
    batch_ys: List[int] = []
    batch_meta: List[Dict[str, Any]] = []

    def _flush() -> None:
        if not batch_tensors:
            return
        arr = np.stack(batch_tensors, axis=0)
        feats = np.asarray(feat_sess.run(None, {in_name: arr})[0], dtype=np.float32)
        if feats.ndim > 2:
            feats = feats.reshape(feats.shape[0], -1)
        xs.append(feats)
        ys.extend(batch_ys)
        meta.extend(batch_meta)
        batch_tensors.clear()
        batch_ys.clear()
        batch_meta.clear()

    with ThreadPoolExecutor(max_workers=4) as ex:
        for img, it in ex.map(_prep, items):
            if img is None:
                continue
            y = C2I[it["label"]]
            batch_tensors.append(pil_to_nchw(img))
            batch_ys.append(y)
            batch_meta.append(it)
            if len(batch_tensors) >= 32:
                _flush()
            n_aug = (augment_classes or {}).get(it["label"], 0)
            for _ in range(n_aug):
                aug = phone_augment(img, rng)
                batch_tensors.append(pil_to_nchw(aug))
                batch_ys.append(y)
                batch_meta.append({**it, "augmented": True})
                if len(batch_tensors) >= 32:
                    _flush()
    _flush()
    return np.concatenate(xs, axis=0), np.asarray(ys, dtype=np.int64), meta


def evaluate_logits(
    logits_test: np.ndarray,
    y_test: np.ndarray,
    temperature: float,
    defect_thresh: float,
) -> Dict[str, Any]:
    raw_probs = softmax(logits_test, 1.0)
    cal_probs = softmax(logits_test, temperature)
    preds = np.argmax(cal_probs, axis=1)

    acc = float(accuracy_score(y_test, preds))
    bacc = float(balanced_accuracy_score(y_test, preds))
    macro_f1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
    p_cls, r_cls, f_cls, sup_cls = precision_recall_fscore_support(
        y_test, preds, labels=list(range(len(CLASSES))), zero_division=0
    )
    per_class = {
        c: {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1": round(float(f_cls[i]), 4),
            "support": int(sup_cls[i]),
        }
        for i, c in enumerate(CLASSES)
    }
    cm = confusion_matrix(y_test, preds, labels=list(range(len(CLASSES)))).tolist()

    # Calibration metrics
    ece_raw, bins_raw = compute_ece_and_bins(raw_probs, y_test)
    ece_cal, bins_cal = compute_ece_and_bins(cal_probs, y_test)
    brier_raw = compute_brier_multiclass(raw_probs, y_test)
    brier_cal = compute_brier_multiclass(cal_probs, y_test)

    # Stage 1: Binary Road Defect Presence Detection (pothole + road_crack + road_surface_damage vs no_road_defect + other)
    mask_road_eval = np.isin(y_test, DEFECT_INDICES + [C2I["no_road_defect"], C2I["other_unsupported"]])
    y_def_bin = np.isin(y_test[mask_road_eval], DEFECT_INDICES).astype(np.int64)
    p_def_bin = np.sum(cal_probs[mask_road_eval][:, DEFECT_INDICES], axis=1)
    pred_def_bin = (p_def_bin >= defect_thresh).astype(np.int64)

    mask_clean = y_test == C2I["no_road_defect"]
    clean_fp = int(np.sum(np.sum(cal_probs[mask_clean][:, DEFECT_INDICES], axis=1) >= defect_thresh))
    clean_total = int(mask_clean.sum())
    clean_spec = 1.0 - (clean_fp / max(1, clean_total))
    clean_fpr = clean_fp / max(1, clean_total)

    mask_def = np.isin(y_test, DEFECT_INDICES)
    def_tp = int(np.sum(np.sum(cal_probs[mask_def][:, DEFECT_INDICES], axis=1) >= defect_thresh))
    def_total = int(mask_def.sum())
    def_recall = def_tp / max(1, def_total)
    def_fnr = 1.0 - def_recall

    roc_auc = float(roc_auc_score(y_def_bin, p_def_bin))
    pr_auc = float(average_precision_score(y_def_bin, p_def_bin))
    def_prec = float(def_tp / max(1, int(pred_def_bin.sum())))

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bacc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "calibration": {
            "temperature": round(temperature, 4),
            "ece_before": round(ece_raw, 4),
            "ece_after": round(ece_cal, 4),
            "brier_before": round(brier_raw, 4),
            "brier_after": round(brier_cal, 4),
            "reliability_bins_after": bins_cal,
        },
        "road_defect_presence": {
            "threshold": round(defect_thresh, 4),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "normal_road_specificity": round(clean_spec, 4),
            "normal_road_fpr": round(clean_fpr, 4),
            "normal_road_false_positives": f"{clean_fp}/{clean_total}",
            "defect_precision": round(def_prec, 4),
            "defect_recall": round(def_recall, 4),
            "defect_fnr": round(def_fnr, 4),
            "defect_detected": f"{def_tp}/{def_total}",
        },
    }


def tune_defect_threshold_on_val(val_probs: np.ndarray, y_val: np.ndarray, min_clean_spec: float = 0.95) -> float:
    p_def = np.sum(val_probs[:, DEFECT_INDICES], axis=1)
    m_clean = y_val == C2I["no_road_defect"]
    m_def = np.isin(y_val, DEFECT_INDICES)
    best_th = 0.50
    best_f1 = -1.0
    for th in np.linspace(0.30, 0.85, 56):
        spec = float(np.mean(p_def[m_clean] < th))
        if spec < min_clean_spec:
            continue
        tp = int(np.sum(p_def[m_def] >= th))
        fp = int(np.sum(p_def[~m_def] >= th))
        fn = int(m_def.sum()) - tp
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-6, prec + rec)
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return best_th


def eval_legacy_ensemble(test_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluates the ACTIVE production `civic_issue_model.joblib` on the exact same untouched test set."""
    ens_path = BACKEND_ROOT / "models" / "ai_services" / "civic_issue_model.joblib"
    if not ens_path.exists():
        return {"error": "civic_issue_model.joblib not found"}
    art = joblib.load(ens_path)
    model = art["model"]
    cls_names = [str(c) for c in art["classes"]]
    ens_to_v06 = {
        "pothole": "pothole",
        "road crack": "road_crack",
        "broken road": "road_surface_damage",
        "garbage dump": "garbage",
        "open manhole": "other_unsupported",
        "waterlogging": "other_unsupported",
    }

    y_true, y_pred = [], []
    clean_fp = clean_total = def_tp = def_total = 0
    latencies = []
    for it in test_items:
        arr = np.frombuffer(Path(it["path"]).read_bytes(), dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        t0 = time.perf_counter()
        feats = extract_features(bgr).reshape(1, -1)
        probs = model.predict_proba(feats)[0]
        latencies.append((time.perf_counter() - t0) * 1000.0)
        top_i = int(np.argmax(probs))
        pred_cls = ens_to_v06.get(cls_names[top_i], "other_unsupported")
        yt = it["label"]
        y_true.append(C2I[yt])
        y_pred.append(C2I[pred_cls])
        if yt == "no_road_defect":
            clean_total += 1
            if C2I[pred_cls] in DEFECT_INDICES:
                clean_fp += 1
        elif C2I[yt] in DEFECT_INDICES:
            def_total += 1
            if C2I[pred_cls] in DEFECT_INDICES:
                def_tp += 1

    y_true_a = np.asarray(y_true)
    y_pred_a = np.asarray(y_pred)
    return {
        "model": "civic_issue_model.joblib (active production ensemble)",
        "accuracy": round(float(accuracy_score(y_true_a, y_pred_a)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true_a, y_pred_a)), 4),
        "macro_f1": round(float(f1_score(y_true_a, y_pred_a, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true_a, y_pred_a, average="weighted", zero_division=0)), 4),
        "normal_road_specificity": round(1.0 - clean_fp / max(1, clean_total), 4),
        "normal_road_false_positives": f"{clean_fp}/{clean_total}",
        "defect_recall": round(def_tp / max(1, def_total), 4),
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "low_severity_capability": "0% (hard-coded pothole->HIGH, road crack->MEDIUM, broken road->HIGH)",
    }


def extract_linear_params(scaler: StandardScaler, clf: LogisticRegression) -> Tuple[np.ndarray, np.ndarray]:
    # Fold StandardScaler directly into W, b: (x - mu) / s @ W^T + b
    mu = scaler.mean_.astype(np.float32)
    sd = np.where(scaler.scale_ == 0, 1.0, scaler.scale_).astype(np.float32)
    w = clf.coef_.astype(np.float32) / sd[None, :]
    b = clf.intercept_.astype(np.float32) - (w @ mu)
    return w.T, b  # W shape (in, out)


def build_head_layers(scaler: StandardScaler, model: Any) -> List[Tuple[np.ndarray, np.ndarray]]:
    mu = scaler.mean_.astype(np.float32)
    sd = np.where(scaler.scale_ == 0, 1.0, scaler.scale_).astype(np.float32)
    if isinstance(model, LogisticRegression):
        w_t, b = extract_linear_params(scaler, model)
        return [(w_t.astype(np.float32), b.astype(np.float32))]
    # Fold scaler into first layer of MLP
    layers: List[Tuple[np.ndarray, np.ndarray]] = []
    for idx, (coef, bias) in enumerate(zip(model.coefs_, model.intercepts_)):
        w = coef.astype(np.float32)
        b = bias.astype(np.float32)
        if idx == 0:
            w_eff = w / sd[:, None]
            b_eff = b - (mu @ w_eff)
            layers.append((w_eff.astype(np.float32), b_eff.astype(np.float32)))
        else:
            layers.append((w, b))
    return layers


def predict_logits_np(x: np.ndarray, layers: List[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    h = x.astype(np.float32)
    for i, (w, b) in enumerate(layers):
        h = h @ w + b
        if i < len(layers) - 1:
            h = np.maximum(h, 0.0)
    return h


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    print("1/6 Building leakage-free 6-class dataset...")
    splits, audit = build_leakage_free_dataset()
    (OUT_DIR / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    for sp, info in audit["counts"].items():
        print(f"  {sp:5s}: total={info['total']}  {info['by_class']}")
    print(f"  Duplicates dropped={audit['duplicates_dropped']}, missing={audit['missing_files_skipped']}")

    print("\n2/6 Verifying MobileNetV2-12 backbone & building feature extractor...")
    backbone_bytes = verify_backbone()
    feat_bytes = build_feature_extractor_onnx(backbone_bytes)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    feat_sess = ort.InferenceSession(feat_bytes, sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = feat_sess.get_inputs()[0].name

    aug_plan = {
        "road_crack": 2,
        "road_surface_damage": 2,
        "garbage": 1,
        "pothole": 1,
    }
    cache_p = OUT_DIR / "features_cache.npz"
    if cache_p.exists():
        print(f"\n3/6 Loading cached MobileNetV2 features from {cache_p.name}...")
        data_npz = np.load(cache_p)
        X_tr, y_tr = data_npz["X_tr"], data_npz["y_tr"]
        X_va, y_va = data_npz["X_va"], data_npz["y_va"]
        X_te, y_te = data_npz["X_te"], data_npz["y_te"]
    else:
        print("\n3/6 Extracting features (exact backend JPEG parity + train-only augmentation)...")
        t0 = time.perf_counter()
        X_tr, y_tr, _ = extract_mobilenet_features(splits["train"], feat_sess, in_name, augment_classes=aug_plan, seed=SEED)
        X_va, y_va, _ = extract_mobilenet_features(splits["val"], feat_sess, in_name, augment_classes=None, seed=SEED)
        X_te, y_te, _ = extract_mobilenet_features(splits["test"], feat_sess, in_name, augment_classes=None, seed=SEED)
        np.savez_compressed(cache_p, X_tr=X_tr, y_tr=y_tr, X_va=X_va, y_va=y_va, X_te=X_te, y_te=y_te)
        print(f"  Extracted & cached in {time.perf_counter() - t0:.1f}s -> X_tr={X_tr.shape}, X_va={X_va.shape}, X_te={X_te.shape}")

    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)
    sw_tr = compute_sample_weight("balanced", y_tr)

    print("\n4/6 Training & comparing candidate models on val (selecting by Macro-F1 + normal-road spec)...")
    candidates: Dict[str, Dict[str, Any]] = {}

    for c_val in (0.1, 0.3, 1.0):
        clf = LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", random_state=SEED)
        clf.fit(X_tr_s, y_tr)
        layers = build_head_layers(scaler, clf)
        val_logits = predict_logits_np(X_va, layers)
        temp = fit_temperature(val_logits, y_va)
        val_probs = softmax(val_logits, temp)
        d_th = tune_defect_threshold_on_val(val_probs, y_va, min_clean_spec=0.95)
        val_f1 = float(f1_score(y_va, np.argmax(val_probs, axis=1), average="macro"))
        candidates[f"logreg_C{c_val}"] = {
            "layers": layers,
            "raw_model": clf,
            "temp": temp,
            "defect_th": d_th,
            "val_macro_f1": val_f1,
            "arch": f"mobilenetv2_logreg_C{c_val}",
        }
        print(f"  logreg_C{c_val:3.1f}  val_macro_f1={val_f1:.4f}  T={temp:.3f}  defect_th={d_th:.2f}")

    for hidden, alpha in [((128,), 0.05), ((256,), 0.05), ((256,), 0.2), ((384,), 0.1)]:
        mlp = MLPClassifier(
            hidden_layer_sizes=hidden,
            activation="relu",
            alpha=alpha,
            batch_size=64,
            learning_rate_init=1e-3,
            max_iter=80,
            early_stopping=True,
            n_iter_no_change=10,
            validation_fraction=0.1,
            random_state=SEED,
        )
        mlp.fit(X_tr_s, y_tr, sample_weight=sw_tr)
        layers = build_head_layers(scaler, mlp)
        val_logits = predict_logits_np(X_va, layers)
        temp = fit_temperature(val_logits, y_va)
        val_probs = softmax(val_logits, temp)
        d_th = tune_defect_threshold_on_val(val_probs, y_va, min_clean_spec=0.95)
        val_f1 = float(f1_score(y_va, np.argmax(val_probs, axis=1), average="macro"))
        name = f"mlp_{'x'.join(map(str, hidden))}_a{alpha}"
        candidates[name] = {
            "layers": layers,
            "raw_model": mlp,
            "temp": temp,
            "defect_th": d_th,
            "val_macro_f1": val_f1,
            "arch": f"mobilenetv2_{name}",
        }
        print(f"  {name:<18} val_macro_f1={val_f1:.4f}  T={temp:.3f}  defect_th={d_th:.2f}")

    # Evaluate ALL candidates on untouched held-out test set
    all_test_results: Dict[str, Any] = {}
    for name, c in candidates.items():
        te_logits = predict_logits_np(X_te, c["layers"])
        res = evaluate_logits(te_logits, y_te, c["temp"], c["defect_th"])
        res["val_macro_f1"] = round(c["val_macro_f1"], 4)
        all_test_results[name] = res
        print(
            f"  TEST {name:<18} acc={res['accuracy']:.4f} macro_f1={res['macro_f1']:.4f} "
            f"clean_spec={res['road_defect_presence']['normal_road_specificity']:.4f} "
            f"def_rec={res['road_defect_presence']['defect_recall']:.4f} "
            f"roc_auc={res['road_defect_presence']['roc_auc']:.4f} "
            f"ece={res['calibration']['ece_after']:.4f}"
        )

    best_name = max(candidates.keys(), key=lambda k: candidates[k]["val_macro_f1"])
    best = candidates[best_name]
    best_test = all_test_results[best_name]
    print(f"\n  >>> WINNER (selected strictly on validation Macro-F1): {best_name} (test Macro-F1={best_test['macro_f1']:.4f})")

    print("\n5/6 Evaluating ACTIVE production civic_issue_model.joblib on same test set...")
    leg_cache = OUT_DIR / "legacy_eval_cache.json"
    if leg_cache.exists():
        legacy_eval = json.loads(leg_cache.read_text(encoding="utf-8"))
        print(f"  (cached) LEGACY ENSEMBLE: acc={legacy_eval.get('accuracy')} macro_f1={legacy_eval.get('macro_f1')}")
    else:
        legacy_eval = eval_legacy_ensemble(splits["test"])
        leg_cache.write_text(json.dumps(legacy_eval, indent=2), encoding="utf-8")
        print(f"  LEGACY ENSEMBLE: acc={legacy_eval.get('accuracy')} macro_f1={legacy_eval.get('macro_f1')} clean_spec={legacy_eval.get('normal_road_specificity')} avg_ms={legacy_eval.get('avg_latency_ms')}")

    print("\n6/6 Exporting grafted MobileNetV2 ONNX & verifying exact tensor parity...")
    onnx_path = OUT_DIR / "model.onnx"
    raw_m = best["raw_model"]
    s_mu = scaler.mean_.astype(np.float32)
    s_sd = np.where(scaler.scale_ == 0, 1.0, scaler.scale_).astype(np.float32)
    if isinstance(raw_m, LogisticRegression):
        onnx_bytes = export_grafted_mobilenetv2_onnx(
            backbone_bytes,
            s_mu,
            s_sd,
            raw_m.coef_.astype(np.float32),
            raw_m.intercept_.astype(np.float32),
        )
    else:
        onnx_bytes = export_grafted_mobilenetv2_onnx(
            backbone_bytes,
            s_mu,
            s_sd,
            raw_m.coefs_[0].T.astype(np.float32),
            raw_m.intercepts_[0].astype(np.float32),
            raw_m.coefs_[1].T.astype(np.float32),
            raw_m.intercepts_[1].astype(np.float32),
        )
    onnx_path.write_bytes(onnx_bytes)
    onnx_sha = sha256_file(onnx_path)

    # Exact parity check + latency benchmark on 30 real test images
    e2e_opts = ort.SessionOptions()
    e2e_opts.intra_op_num_threads = 2
    e2e_opts.inter_op_num_threads = 1
    e2e_sess = ort.InferenceSession(str(onnx_path), sess_options=e2e_opts, providers=["CPUExecutionProvider"])
    e2e_in = e2e_sess.get_inputs()[0].name

    max_diff = 0.0
    latencies = []
    for it in splits["test"][:30]:
        img = load_sanitized_pil(Path(it["path"]))
        arr = pil_to_nchw(img)[None, ...]
        t0 = time.perf_counter()
        onnx_logits = np.asarray(e2e_sess.run(None, {e2e_in: arr})[0], dtype=np.float32)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        py_feat = np.asarray(feat_sess.run(None, {in_name: arr})[0], dtype=np.float32)
        if py_feat.ndim > 2:
            py_feat = py_feat.reshape(py_feat.shape[0], -1)
        py_logits = predict_logits_np(py_feat, best["layers"])
        max_diff = max(max_diff, float(np.max(np.abs(onnx_logits - py_logits))))
    print(f"  ONNX size={len(onnx_bytes)/1e6:.2f} MB  parity_max_diff={max_diff:.2e}  avg={np.mean(latencies):.1f}ms  p95={np.percentile(latencies,95):.1f}ms")
    assert max_diff < 1e-4, f"ONNX parity check failed: {max_diff}"

    manifest = {
        "version": "v0.6.0-go24-road-defect-suite",
        "selected_candidate": best_name,
        "arch": best["arch"],
        "backbone": "onnxmodelzoo/mobilenetv2-12 (Apache-2.0)",
        "backbone_sha256": BACKBONE_SHA256,
        "onnx_filename": "model.onnx",
        "onnx_sha256": onnx_sha,
        "onnx_size_mb": round(len(onnx_bytes) / 1e6, 2),
        "labels": CLASSES,
        "defect_indices": DEFECT_INDICES,
        "civic_indices": CIVIC_INDICES,
        "preprocessing": PREPROCESS_SPEC,
        "temperature": round(best["temp"], 4),
        "thresholds": {
            "defect_presence_threshold": round(best["defect_th"], 4),
            "accept_confidence": 0.55,
            "uncertain_confidence": 0.40,
        },
        "severity_policy": (
            "Independent visual relative-damage estimator (LOW/MEDIUM/HIGH/UNCERTAIN) marked heuristic "
            "pending human-verified severity ground truth (0 verified labels exist on disk)."
        ),
        "exact_tensor_parity_max_diff": round(max_diff, 8),
        "cpu_latency_ms": {
            "avg": round(float(np.mean(latencies)), 2),
            "p95": round(float(np.percentile(latencies, 95)), 2),
        },
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "test_metrics": best_test,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    eval_report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_audit": audit,
        "legacy_active_ensemble": legacy_eval,
        "candidates_test_results": all_test_results,
        "selected_candidate": best_name,
        "manifest": manifest,
    }
    (OUT_DIR / "evaluation_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.perf_counter() - t_start:.1f}s! Artifacts written to {OUT_DIR}")


if __name__ == "__main__":
    main()
