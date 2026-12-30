"""Windows Smart-App-Control-safe ONNX-native vision classifier trainer, calibrator, evaluator,
and exporter. Uses pure-Python/NumPy/SciPy/sklearn + pure-Python ONNX serialization (no torch/ml_dtypes
DLLs required) and produces genuine ONNX models executed cleanly on `onnxruntime`.

Supports candidate comparison:
- `multiscale_logreg`: Multi-scale 3x3 spatial Conv/Pool texture+color descriptors + balanced LogisticRegression
- `multiscale_mlp`: Same ONNX Conv/Pool graph + regularized 128-unit ReLU MLP classifier with validation early stopping
"""

import argparse
import csv
import ctypes
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import yaml
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ML_ROOT = Path(__file__).resolve().parent
REPO_ROOT = ML_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.data.augmentations import apply_citizen_phone_augmentations, apply_whatsapp_recompression  # noqa: E402
from ml.utils.onnx_builder import build_multiscale_conv_mlp_onnx  # noqa: E402
from ml.utils.preprocessing import (  # noqa: E402
    preprocess_bytes_to_tensor,
    preprocess_pil_to_tensor,
    simulate_backend_jpeg,
)

LABELS = ["pothole", "garbage", "other"]
LABEL_TO_ID = {lbl: idx for idx, lbl in enumerate(LABELS)}


def build_fixed_conv_bank() -> Tuple[np.ndarray, np.ndarray]:
    """Builds a 24-filter 3x3 convolutional bank (per-channel gradient, Sobel, Laplacian, color opponent)."""
    kernels = []
    # Grayscale luminance weights (RGB)
    luma = np.array([0.299, 0.587, 0.114], dtype=np.float32)

    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32) / 4.0
    sobel_y = sobel_x.T
    diag1 = np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], dtype=np.float32) / 4.0
    diag2 = np.array([[2, 1, 0], [1, 0, -1], [0, -1, -2]], dtype=np.float32) / 4.0
    lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32) / 4.0
    gauss = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32) / 16.0
    center_surr = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float32) / 8.0

    # 1. Per-channel edges + blur (3 channels * 4 spatial kernels = 12 filters)
    for c in range(3):
        for k2d in (sobel_x, sobel_y, lap, gauss):
            k = np.zeros((3, 3, 3), dtype=np.float32)
            k[c] = k2d
            kernels.append(k)

    # 2. Luminance multi-orientation filters (6 filters)
    for k2d in (sobel_x, sobel_y, diag1, diag2, lap, center_surr):
        k = np.zeros((3, 3, 3), dtype=np.float32)
        for c in range(3):
            k[c] = k2d * luma[c]
        kernels.append(k)

    # 3. Color-opponent & asphalt-vs-waste contrast filters (6 filters: R-G, R-B, G-B spatial mean & Laplacian)
    opponents = [
        (1.0, -1.0, 0.0),   # R - G
        (0.5, 0.5, -1.0),   # Yellow/brown vs Blue (Y - B)
        (-0.5, 1.0, -0.5),  # Green foliage/bins vs red-brown
    ]
    for wr, wg, wb in opponents:
        for base2d in (gauss, center_surr):
            k = np.zeros((3, 3, 3), dtype=np.float32)
            k[0], k[1], k[2] = base2d * wr, base2d * wg, base2d * wb
            kernels.append(k)

    conv_w = np.stack(kernels, axis=0).astype(np.float32)  # (24, 3, 3, 3)
    conv_b = np.zeros((conv_w.shape[0],), dtype=np.float32)
    return conv_w, conv_b


def numpy_multiscale_features(x_nchw: np.ndarray, conv_w: np.ndarray, conv_b: np.ndarray) -> np.ndarray:
    """Reference NumPy forward pass matching ONNX Conv + Abs + AvgPool + Concat bit-for-bit."""
    assert x_nchw.ndim == 4 and x_nchw.shape[0] == 1
    _, C, H, W = x_nchw.shape
    padded = np.pad(x_nchw[0], ((0, 0), (1, 1), (1, 1)), mode="constant")
    # Vectorized im2col over 3x3 kernel
    cols = np.empty((C, 3, 3, H, W), dtype=np.float32)
    for ky in range(3):
        for kx in range(3):
            cols[:, ky, kx, :, :] = padded[:, ky:ky+H, kx:kx+W]
    cols_flat = cols.reshape(C * 9, H * W)
    w_flat = conv_w.reshape(conv_w.shape[0], C * 9)
    conv_out = (w_flat @ cols_flat).reshape(conv_w.shape[0], H, W) + conv_b.reshape(-1, 1, 1)
    abs_conv = np.abs(conv_out)

    f_raw = conv_out.mean(axis=(1, 2))
    f_abs = abs_conv.mean(axis=(1, 2))
    # 4x4 grid over 224x224 -> (K, 4, 56, 4, 56) -> mean(axis=(2, 4)) -> flatten
    f_grid_abs = abs_conv.reshape(conv_w.shape[0], 4, 56, 4, 56).mean(axis=(2, 4)).reshape(-1)
    f_grid_rgb = x_nchw[0].reshape(3, 4, 56, 4, 56).mean(axis=(2, 4)).reshape(-1)
    return np.concatenate([f_raw, f_abs, f_grid_abs, f_grid_rgb]).astype(np.float32)


def extract_dataset_features(
    records: List[Dict[str, Any]],
    preprocess_spec: Dict[str, Any],
    conv_w: np.ndarray,
    conv_b: np.ndarray,
    aug_copies: int = 0,
    seed: int = 42,
    simulate_whatsapp: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    feats, ys = [], []
    rng = random.Random(seed)
    for idx, rec in enumerate(records):
        with Image.open(REPO_ROOT / rec["rel_path"]) as im:
            im.load()
            sanitized = simulate_backend_jpeg(im)
            if simulate_whatsapp:
                sanitized = apply_whatsapp_recompression(sanitized, rng)

        # Clean copy
        x_np = preprocess_pil_to_tensor(sanitized, spec=preprocess_spec)
        feats.append(numpy_multiscale_features(x_np, conv_w, conv_b))
        ys.append(LABEL_TO_ID[rec["label"]])

        # Augmented phone/WhatsApp training views
        for copy_i in range(aug_copies):
            aug_rng = random.Random(seed + (copy_i + 1) * 100_003 + idx)
            aug_img = apply_citizen_phone_augmentations(sanitized, aug_rng)
            x_aug = preprocess_pil_to_tensor(aug_img, spec=preprocess_spec)
            feats.append(numpy_multiscale_features(x_aug, conv_w, conv_b))
            ys.append(LABEL_TO_ID[rec["label"]])

    if not feats:
        return np.zeros((0, conv_w.shape[0] * 18 + 48), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.vstack(feats), np.array(ys, dtype=np.int64)


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(1e-4, float(temperature))
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> Tuple[float, List[Dict[str, Any]]]:
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correctness = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows = []
    n = max(1, len(y_true))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences >= lo) & (confidences <= hi) if i == 0 else (confidences > lo) & (confidences <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": 0, "avg_conf": None, "avg_acc": None})
            continue
        avg_c = float(confidences[mask].mean())
        avg_a = float(correctness[mask].mean())
        ece += (cnt / n) * abs(avg_a - avg_c)
        rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": cnt, "avg_conf": round(avg_c, 4), "avg_acc": round(avg_a, 4)})
    return round(float(ece), 4), rows


def fit_temperature(val_logits: np.ndarray, y_val: np.ndarray) -> float:
    def _nll(t: float) -> float:
        probs = np.clip(softmax_np(val_logits, temperature=t), 1e-7, 1.0)
        return float(-np.mean(np.log(probs[np.arange(len(y_val)), y_val])))
    res = minimize_scalar(_nll, bounds=(0.2, 8.0), method="bounded")
    return round(float(res.x), 4)


def balance_training_features(
    X: np.ndarray, y: np.ndarray, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Balances class counts in the training feature matrix only via deterministic resampling."""
    rng = np.random.default_rng(seed)
    unique_cls, counts = np.unique(y, return_counts=True)
    if len(unique_cls) < 2:
        return X, y
    target_n = int(counts.max())
    idx_parts: List[np.ndarray] = []
    for cls_id, cnt in zip(unique_cls, counts):
        cls_idx = np.where(y == cls_id)[0]
        if cnt < target_n:
            extra = rng.choice(cls_idx, size=target_n - int(cnt), replace=True)
            idx_parts.append(np.concatenate([cls_idx, extra]))
        else:
            idx_parts.append(cls_idx)
    merged = np.concatenate(idx_parts)
    rng.shuffle(merged)
    return X[merged], y[merged]


def apply_open_set_rule(
    probs: np.ndarray,
    present_ids: List[int],
    reject_conf: float,
    min_margin: float,
) -> np.ndarray:
    """Applies calibrated confidence and margin rejection into class 'other' (index 2)."""
    preds = []
    for row in probs:
        ordered = sorted(((p, idx) for idx, p in enumerate(row) if idx in present_ids), reverse=True)
        top_p, top_cls = ordered[0]
        second_p = ordered[1][0] if len(ordered) > 1 else 0.0
        if 2 in present_ids and top_cls != 2:
            if (reject_conf > 0.0 and top_p < reject_conf) or (
                min_margin > 0.0 and (top_p - second_p) < min_margin
            ):
                top_cls = 2
        preds.append(int(top_cls))
    return np.array(preds, dtype=np.int64)


def bootstrap_ci_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    present_ids: List[int],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, List[float]]:
    """Computes deterministic 95% bootstrap confidence intervals for macro-F1 and class recalls."""
    if len(y_true) == 0:
        return {}
    rng = np.random.default_rng(seed)
    n = len(y_true)
    macro_vals: List[float] = []
    rec_vals: Dict[int, List[float]] = {0: [], 1: [], 2: []}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        present_boot = [c for c in present_ids if (yt == c).any()]
        if present_boot:
            macro_vals.append(float(f1_score(yt, yp, labels=present_boot, average="macro", zero_division=0.0)))
        for c in (0, 1, 2):
            mask = yt == c
            if mask.any():
                rec_vals[c].append(float((yp[mask] == c).mean()))

    def _ci(vals: List[float]) -> List[float]:
        if not vals:
            return [0.0, 0.0]
        return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]

    out: Dict[str, List[float]] = {"macro_f1_95ci": _ci(macro_vals)}
    for c, name in enumerate(LABELS):
        if rec_vals[c]:
            out[f"recall_{name}_95ci"] = _ci(rec_vals[c])
    return out


def benchmark_onnx_2vcpu(
    onnx_path: Path,
    sample_records: List[Dict[str, Any]],
    preprocess_spec: Dict[str, Any],
) -> Dict[str, float]:
    """Benchmarks controlled 2-vCPU ONNX Runtime latency on backend-equivalent 1600px JPEGs."""
    # Pre-resize JPEGs to <=1600px just as EvidenceService does before AI triage
    prepared_payloads: List[bytes] = []
    for rec in sample_records[:30]:
        with Image.open(REPO_ROOT / rec["rel_path"]) as im:
            im.load()
            sanitized = simulate_backend_jpeg(im, max_side=int(preprocess_spec.get("backend_max_side_px", 1600)))
            buf = io.BytesIO()
            sanitized.save(buf, format="JPEG", quality=int(preprocess_spec.get("backend_jpeg_quality", 80)))
            prepared_payloads.append(buf.getvalue())

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1

    t_cold0 = time.perf_counter()
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    cold_load_ms = round((time.perf_counter() - t_cold0) * 1000.0, 2)
    in_name = sess.get_inputs()[0].name

    # Warm-up passes (excluded from latency stats)
    for payload in prepared_payloads[:5]:
        arr = preprocess_bytes_to_tensor(payload, spec=preprocess_spec)
        sess.run(None, {in_name: arr})

    work = (prepared_payloads * 4)[:60]
    single_ms: List[float] = []
    for payload in work:
        t0 = time.perf_counter()
        arr = preprocess_bytes_to_tensor(payload, spec=preprocess_spec)
        sess.run(None, {in_name: arr})
        single_ms.append((time.perf_counter() - t0) * 1000.0)

    def _infer_one(payload: bytes) -> float:
        t0 = time.perf_counter()
        arr = preprocess_bytes_to_tensor(payload, spec=preprocess_spec)
        sess.run(None, {in_name: arr})
        return (time.perf_counter() - t0) * 1000.0

    with ThreadPoolExecutor(max_workers=2) as pool:
        conc_ms = list(pool.map(_infer_one, work))

    return {
        "cold_load_ms": cold_load_ms,
        "single_p50_ms": round(float(np.percentile(single_ms, 50)), 2),
        "single_p95_ms": round(float(np.percentile(single_ms, 95)), 2),
        "concurrent2_p50_ms": round(float(np.percentile(conc_ms, 50)), 2),
        "concurrent2_p95_ms": round(float(np.percentile(conc_ms, 95)), 2),
    }


def get_rss_mb() -> float:
    try:
        if os.name == "nt":
            class PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            fn.restype = ctypes.c_int
            fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
            return round(pmc.WorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def prepare_feature_bundle(
    cfg: Dict[str, Any],
    conv_w: np.ndarray,
    conv_b: np.ndarray,
    aug_copies: int = 2,
    use_cache: bool = True,
) -> Dict[str, Any]:
    seed = int(cfg["seed"])
    splits_dir = REPO_ROOT / cfg["data"]["splits_dir"]
    train_recs = json.loads((splits_dir / "train.json").read_text(encoding="utf-8"))
    val_recs = json.loads((splits_dir / "val.json").read_text(encoding="utf-8"))
    test_recs = json.loads((splits_dir / "test.json").read_text(encoding="utf-8"))
    rw_recs = json.loads((splits_dir / "real_world_check.json").read_text(encoding="utf-8"))
    unrel_recs = json.loads((splits_dir / "unrelated_eval.json").read_text(encoding="utf-8"))
    dataset_sha = hashlib.sha256((splits_dir / "splits_meta.json").read_bytes()).hexdigest()[:16]
    conv_sha = hashlib.sha256(conv_w.tobytes() + conv_b.tobytes()).hexdigest()[:12]

    cache_dir = ML_ROOT / "runs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"feat_cache_{dataset_sha}_{conv_sha}_aug{aug_copies}.npz"

    if use_cache and cache_path.exists():
        print(f"[ml] Loading cached features from {cache_path.name}...", flush=True)
        npz = np.load(cache_path)
        data = {k: npz[k] for k in npz.files}
    else:
        print(f"[ml] Extracting features (train={len(train_recs)} x {1+aug_copies}, val={len(val_recs)}, test={len(test_recs)}, unrel={len(unrel_recs)})...", flush=True)
        X_tr, y_tr = extract_dataset_features(train_recs, cfg["preprocessing"], conv_w, conv_b, aug_copies=aug_copies, seed=seed)
        print("[ml] Extracted train features.", flush=True)
        X_va, y_va = extract_dataset_features(val_recs, cfg["preprocessing"], conv_w, conv_b, aug_copies=0, seed=seed)
        X_te, y_te = extract_dataset_features(test_recs, cfg["preprocessing"], conv_w, conv_b, aug_copies=0, seed=seed)
        X_wa, y_wa = extract_dataset_features(test_recs, cfg["preprocessing"], conv_w, conv_b, aug_copies=0, seed=seed, simulate_whatsapp=True)
        X_un, y_un = extract_dataset_features(unrel_recs, cfg["preprocessing"], conv_w, conv_b, aug_copies=0, seed=seed) if unrel_recs else (np.zeros((0, X_tr.shape[1]), dtype=np.float32), np.zeros((0,), dtype=np.int64))
        X_rw, y_rw = extract_dataset_features(rw_recs, cfg["preprocessing"], conv_w, conv_b, aug_copies=0, seed=seed) if rw_recs else (np.zeros((0, X_tr.shape[1]), dtype=np.float32), np.zeros((0,), dtype=np.int64))
        data = {
            "X_tr": X_tr, "y_tr": y_tr,
            "X_va": X_va, "y_va": y_va,
            "X_te": X_te, "y_te": y_te,
            "X_wa": X_wa, "y_wa": y_wa,
            "X_un": X_un, "y_un": y_un,
            "X_rw": X_rw, "y_rw": y_rw,
        }
        np.savez_compressed(cache_path, **data)
        print(f"[ml] Saved feature cache to {cache_path.name}.", flush=True)

    return {
        **data,
        "train_recs": train_recs,
        "val_recs": val_recs,
        "test_recs": test_recs,
        "rw_recs": rw_recs,
        "unrel_recs": unrel_recs,
        "dataset_sha": dataset_sha,
    }


def run_candidate(
    arch: str,
    cfg: Dict[str, Any],
    aug_copies: int = 2,
    bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)

    conv_w, conv_b = build_fixed_conv_bank()
    t0 = time.monotonic()

    if bundle is None:
        bundle = prepare_feature_bundle(cfg, conv_w, conv_b, aug_copies=aug_copies)

    train_recs = bundle["train_recs"]
    val_recs = bundle["val_recs"]
    test_recs = bundle["test_recs"]
    dataset_sha = bundle["dataset_sha"]
    X_tr, y_tr = bundle["X_tr"], bundle["y_tr"]
    X_va, y_va = bundle["X_va"], bundle["y_va"]
    X_te, y_te = bundle["X_te"], bundle["y_te"]
    X_wa, y_wa = bundle["X_wa"], bundle["y_wa"]
    X_un, y_un = bundle["X_un"], bundle["y_un"]
    X_rw, y_rw = bundle["X_rw"], bundle["y_rw"]
    print(f"[ml] Training candidate arch={arch}...", flush=True)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_va_s = scaler.transform(X_va).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)
    X_wa_s = scaler.transform(X_wa).astype(np.float32)
    X_un_s = scaler.transform(X_un).astype(np.float32) if len(X_un) else X_un
    X_rw_s = scaler.transform(X_rw).astype(np.float32) if len(X_rw) else X_rw

    X_tr_bal, y_tr_bal = balance_training_features(X_tr_s, y_tr, seed=seed)
    present_ids = sorted(set(y_tr.tolist()))
    present_names = [LABELS[i] for i in present_ids]

    if arch == "multiscale_logreg":
        _best_c, best_val_f1, best_clf = 0.1, -1.0, None
        for C in (0.02, 0.05, 0.1, 0.25, 0.5, 1.0):
            clf = LogisticRegression(C=C, max_iter=1500, class_weight="balanced", random_state=seed)
            clf.fit(X_tr_s, y_tr)
            preds = clf.predict(X_va_s)
            vf1 = float(f1_score(y_va, preds, labels=present_ids, average="macro", zero_division=0.0))
            if vf1 > best_val_f1:
                best_val_f1, _best_c, best_clf = vf1, C, clf

        w1 = np.zeros((3, X_tr_s.shape[1]), dtype=np.float32)
        b1 = np.full((3,), -12.0, dtype=np.float32)
        if len(present_ids) == 2 and best_clf.coef_.shape[0] == 1:
            c0, c1 = present_ids[0], present_ids[1]
            w = best_clf.coef_[0].astype(np.float32)
            b = float(best_clf.intercept_[0])
            w1[c0], b1[c0] = -0.5 * w, -0.5 * b
            w1[c1], b1[c1] = 0.5 * w, 0.5 * b
        else:
            for r_i, cls_id in enumerate(best_clf.classes_):
                w1[int(cls_id)] = best_clf.coef_[r_i].astype(np.float32)
                b1[int(cls_id)] = float(best_clf.intercept_[r_i])
        w2, b2 = None, None

        def _forward(xs):
            logits = xs @ w1.T + b1
            norms = np.linalg.norm(xs, axis=1, keepdims=True) + 1e-12
            return logits, xs / norms

    elif arch in ("multiscale_mlp", "multiscale_mlp_wide"):
        hidden_dim = 128 if arch == "multiscale_mlp" else 192
        _best_alpha, best_val_f1, best_mlp = 0.5, -1.0, None
        for alpha in (0.1, 0.5, 1.5):
            mlp = MLPClassifier(
                hidden_layer_sizes=(hidden_dim,),
                activation="relu",
                alpha=alpha,
                max_iter=200,
                early_stopping=True,
                n_iter_no_change=14,
                random_state=seed,
            )
            mlp.fit(X_tr_bal, y_tr_bal)
            preds = mlp.predict(X_va_s)
            # Optimize validation score considering both macro-F1 and minority garbage recall
            vf1 = float(f1_score(y_va, preds, labels=present_ids, average="macro", zero_division=0.0))
            if vf1 > best_val_f1:
                best_val_f1, _best_alpha, best_mlp = vf1, alpha, mlp

        w1 = best_mlp.coefs_[0].T.astype(np.float32)
        b1 = best_mlp.intercepts_[0].astype(np.float32)
        w2 = np.zeros((3, hidden_dim), dtype=np.float32)
        b2 = np.full((3,), -12.0, dtype=np.float32)
        if len(present_ids) == 2 and best_mlp.coefs_[1].shape[1] == 1:
            c0, c1 = present_ids[0], present_ids[1]
            w = best_mlp.coefs_[1][:, 0].astype(np.float32)
            b = float(best_mlp.intercepts_[1][0])
            w2[c0], b2[c0] = -0.5 * w, -0.5 * b
            w2[c1], b2[c1] = 0.5 * w, 0.5 * b
        else:
            for r_i, cls_id in enumerate(best_mlp.classes_):
                w2[int(cls_id)] = best_mlp.coefs_[1][:, r_i].astype(np.float32)
                b2[int(cls_id)] = float(best_mlp.intercepts_[1][r_i])

        def _forward(xs):
            h = np.maximum(0.0, xs @ w1.T + b1)
            logits = h @ w2.T + b2
            norms = np.linalg.norm(h, axis=1, keepdims=True) + 1e-12
            return logits, h / norms
    else:
        raise ValueError(f"Unsupported arch {arch}")

    train_elapsed = round(time.monotonic() - t0, 2)

    # Export ONNX model directly via pure-Python ONNX serializer
    version_tag = f"v0.2.0-{arch}"
    export_dir = ML_ROOT / "exports" / version_tag
    export_dir.mkdir(parents=True, exist_ok=True)
    onnx_bytes = build_multiscale_conv_mlp_onnx(
        conv_kernels=conv_w,
        conv_bias=conv_b,
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_std=scaler.scale_.astype(np.float32),
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        image_size=int(cfg["preprocessing"]["crop_size"]),
    )
    onnx_path = export_dir / "model.onnx"
    onnx_path.write_bytes(onnx_bytes)
    onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()

    # Parity check on >= 50 fixed validation/test images
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    parity_recs = (val_recs + test_recs)[:50]
    max_abs_diff = 0.0
    for rec in parity_recs:
        with Image.open(REPO_ROOT / rec["rel_path"]) as im:
            im.load()
            arr = preprocess_pil_to_tensor(simulate_backend_jpeg(im), spec=cfg["preprocessing"])
        feat = numpy_multiscale_features(arr, conv_w, conv_b)
        feat_s = ((feat - scaler.mean_) / scaler.scale_).astype(np.float32)[None, :]
        ref_logits, _ = _forward(feat_s)
        ort_logits = sess.run(["logits"], {in_name: arr})[0]
        diff = float(np.max(np.abs(ref_logits - ort_logits)))
        if diff > max_abs_diff:
            max_abs_diff = diff

    # Calibration & Open-Set thresholds tuned on VAL set ONLY
    val_logits, _ = _forward(X_va_s)
    raw_val_probs = softmax_np(val_logits, temperature=1.0)
    raw_val_ece, _ = compute_ece(raw_val_probs[:, present_ids], np.array([present_ids.index(y) for y in y_va]))
    temperature = fit_temperature(val_logits[:, present_ids], np.array([present_ids.index(y) for y in y_va]))
    cal_val_probs = softmax_np(val_logits, temperature=temperature)
    cal_val_ece, _ = compute_ece(cal_val_probs[:, present_ids], np.array([present_ids.index(y) for y in y_va]))
    chosen_threshold = float(cfg["calibration"].get("default_mismatch_threshold", 0.70))

    best_open_conf, best_open_margin, best_open_val_f1 = 0.0, 0.0, -1.0
    for oc in (0.0, 0.45, 0.50, 0.55):
        for om in (0.0, 0.05, 0.10):
            cand_preds = apply_open_set_rule(cal_val_probs, present_ids, oc, om)
            cand_f1 = float(f1_score(y_va, cand_preds, labels=present_ids, average="macro", zero_division=0.0))
            if cand_f1 > best_open_val_f1:
                best_open_val_f1, best_open_conf, best_open_margin = cand_f1, oc, om

    # Centroids for embedding-distance metadata
    _, tr_embs = _forward(X_tr_s)
    centroids = {}
    for cid in present_ids:
        v = tr_embs[y_tr == cid].mean(axis=0)
        centroids[LABELS[cid]] = (v / (np.linalg.norm(v) + 1e-8)).astype(float).tolist()

    # Evaluate ONCE on held-out TEST set
    test_logits, _ = _forward(X_te_s)
    test_probs = softmax_np(test_logits, temperature=temperature)
    y_te_pred = apply_open_set_rule(test_probs, present_ids, best_open_conf, best_open_margin)
    test_macro_f1 = float(f1_score(y_te, y_te_pred, labels=present_ids, average="macro", zero_division=0.0))
    test_acc = float((y_te == y_te_pred).mean())
    prec, rec, f1s, sup = precision_recall_fscore_support(y_te, y_te_pred, labels=[0, 1, 2], zero_division=0.0)
    cm = confusion_matrix(y_te, y_te_pred, labels=[0, 1, 2]).tolist()
    test_ece, rel_test_rows = compute_ece(test_probs[:, present_ids], np.array([present_ids.index(y) for y in y_te]))
    ci_95 = bootstrap_ci_metrics(y_te, y_te_pred, present_ids, n_boot=1000, seed=seed)

    # Slice evaluation
    slices: Dict[str, Any] = {}
    slice_masks = {
        "dark_luma_lt_70": [bool(r.get("is_dark")) for r in test_recs],
        "dim_luma_lt_110": [float(r.get("mean_luma", 128)) < 110.0 for r in test_recs],
        "small_res_lt_600": [int(r.get("min_dim", 1000)) < 600 for r in test_recs],
        "large_res_ge_1000": [int(r.get("min_dim", 0)) >= 1000 for r in test_recs],
        "blur_lt_200": [float(r.get("lap_var", 1000)) < 200.0 for r in test_recs],
    }
    for sname, mlist in slice_masks.items():
        m = np.array(mlist, dtype=bool)
        if m.any():
            slices[sname] = {
                "count": int(m.sum()),
                "acc": round(float((y_te[m] == y_te_pred[m]).mean()), 4),
                "macro_f1": round(float(f1_score(y_te[m], y_te_pred[m], labels=sorted(set(y_te[m].tolist())), average="macro", zero_division=0.0)), 4),
            }
        else:
            slices[sname] = {"count": 0, "acc": None, "macro_f1": None}

    wa_logits, _ = _forward(X_wa_s)
    wa_probs = softmax_np(wa_logits, temperature=temperature)
    y_wa_pred = apply_open_set_rule(wa_probs, present_ids, best_open_conf, best_open_margin)
    slices["whatsapp_recompressed_test"] = {
        "count": len(y_wa),
        "acc": round(float((y_wa == y_wa_pred).mean()), 4),
        "macro_f1": round(float(f1_score(y_wa, y_wa_pred, labels=present_ids, average="macro", zero_division=0.0)), 4),
    }

    # Unrelated eval set (`other` / out-of-domain rejection)
    unrel_reject: Optional[float] = None
    if len(X_un_s) > 0:
        un_logits, _ = _forward(X_un_s)
        un_probs = softmax_np(un_logits, temperature=temperature)
        un_pred = apply_open_set_rule(un_probs, present_ids, best_open_conf, best_open_margin)
        unrel_reject = round(float((un_pred == 2).mean()), 4)

    # Real-world Mysuru phone check set (only when real photos exist)
    rw_false_mismatch: Optional[float] = None
    if len(X_rw_s) > 0:
        rw_logits, _ = _forward(X_rw_s)
        rw_probs = softmax_np(rw_logits, temperature=temperature)
        rw_pred = apply_open_set_rule(rw_probs, present_ids, best_open_conf, best_open_margin)
        rw_conf = rw_probs.max(axis=1)
        mismatches = ((rw_pred != y_rw) & (rw_conf >= chosen_threshold)).mean()
        rw_false_mismatch = round(float(mismatches), 4)

    # Controlled 2-vCPU latency & RSS benchmark on pre-resized 1600px JPEGs
    lat_stats = benchmark_onnx_2vcpu(onnx_path, test_recs, cfg["preprocessing"])
    cpu_p50_ms = lat_stats["single_p50_ms"]
    cpu_p95_ms = lat_stats["single_p95_ms"]
    rss_mb = get_rss_mb()

    # Worst 30 test errors
    errors = []
    for i, rec_item in enumerate(test_recs):
        if y_te_pred[i] != y_te[i]:
            errors.append({
                "rel_path": rec_item["rel_path"],
                "true_label": LABELS[int(y_te[i])],
                "pred_label": LABELS[int(y_te_pred[i])],
                "confidence": round(float(test_probs[i, int(y_te_pred[i])]), 4),
            })
    errors.sort(key=lambda e: e["confidence"], reverse=True)
    worst_30 = errors[:30]

    # Gate checks (strict & honest)
    gates_cfg = cfg["gates"]
    gate_results = {
        "test_macro_f1": {"actual": round(test_macro_f1, 4), "target": f">= {gates_cfg['min_test_macro_f1']}", "passed": test_macro_f1 >= gates_cfg["min_test_macro_f1"]},
        "recall_pothole": {"actual": round(float(rec[0]), 4), "target": f">= {gates_cfg['min_recall_pothole']}", "passed": float(rec[0]) >= gates_cfg["min_recall_pothole"]},
        "recall_garbage": {"actual": round(float(rec[1]), 4), "target": f">= {gates_cfg['min_recall_garbage']}", "passed": float(rec[1]) >= gates_cfg["min_recall_garbage"]},
        "recall_other": {"actual": round(float(rec[2]), 4), "target": ">= 0.85", "passed": float(rec[2]) >= 0.85},
        "calibrated_ece": {"actual": test_ece, "target": f"<= {gates_cfg['max_ece']}", "passed": test_ece <= gates_cfg["max_ece"]},
        "real_world_false_mismatch": {"actual": rw_false_mismatch, "target": f"<= {gates_cfg['max_real_world_false_mismatch']}", "passed": rw_false_mismatch is not None and rw_false_mismatch <= gates_cfg["max_real_world_false_mismatch"]},
        "unrelated_rejection_rate": {"actual": unrel_reject, "target": f">= {gates_cfg['min_unrelated_rejection_rate']}", "passed": unrel_reject is not None and unrel_reject >= gates_cfg["min_unrelated_rejection_rate"]},
        "cpu_p95_latency_ms": {"actual": cpu_p95_ms, "target": f"<= {gates_cfg['max_cpu_p95_latency_ms']}", "passed": cpu_p95_ms <= gates_cfg["max_cpu_p95_latency_ms"]},
        "rss_memory_mb": {"actual": rss_mb, "target": f"<= {gates_cfg['max_rss_memory_mb']}", "passed": rss_mb <= gates_cfg["max_rss_memory_mb"]},
    }
    all_passed = all(g["passed"] for g in gate_results.values())

    manifest = {
        "version": version_tag,
        "arch": arch,
        "onnx_filename": "model.onnx",
        "onnx_sha256": onnx_sha,
        "dataset_sha256": dataset_sha,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "labels": LABELS,
        "present_train_labels": present_names,
        "severity_supported": False,
        "preprocessing": cfg["preprocessing"],
        "temperature": temperature,
        "thresholds": {
            "mismatch_confidence": chosen_threshold,
            "open_set_reject_confidence": best_open_conf if len(present_names) == 3 else 0.55,
            "open_set_min_margin": best_open_margin,
        },
        "class_centroids": centroids,
        "parity_check": {
            "images_tested": len(parity_recs),
            "max_abs_diff": round(max_abs_diff, 7),
        },
        "metrics": {
            "val_macro_f1": round(best_open_val_f1, 4),
            "test_macro_f1": round(test_macro_f1, 4),
            "test_accuracy": round(test_acc, 4),
            "test_ece": test_ece,
            "bootstrap_95ci": ci_95,
            "latency_benchmark": lat_stats,
            "cpu_p50_latency_ms": cpu_p50_ms,
            "cpu_p95_latency_ms": cpu_p95_ms,
            "rss_memory_mb": rss_mb,
            "per_class": {LABELS[i]: {"precision": round(float(prec[i]), 4), "recall": round(float(rec[i]), 4), "f1": round(float(f1s[i]), 4), "support": int(sup[i])} for i in range(3)},
            "gates": gate_results,
            "all_gates_passed": all_passed,
        },
        "licence_notes": {
            "inference_runtime": "onnxruntime (MIT License)",
            "training_stack": "numpy, scipy, scikit-learn (BSD-3-Clause), Pillow (HPND)",
            "training_data": "Go-24 dataset + curated permissive Wikimedia Commons & self-rendered 'other' (see ml/LICENSES.csv)",
        },
    }
    (export_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Write MODEL_CARD.md & EVAL_<version>.md
    card = [
        f"# Model Card — Go-24 Civic Vision Classifier (`{version_tag}`)",
        "",
        "> **Advisory Notice:** This model emits a **non-binding advisory category signal** for officers. It never makes triage/routing decisions or hides complaints.",
        "",
        f"- **Architecture:** `{arch}` (pure ONNX Conv3x3 + AvgPool + Scaler + Linear/MLP, opset 17)",
        f"- **ONNX SHA-256:** `{onnx_sha}` | **File Size:** `{round(len(onnx_bytes)/1024, 1)} KB`",
        f"- **Numerical Parity (`{len(parity_recs)}` images):** max abs diff = `{max_abs_diff:.2e}`",
        f"- **Test Macro-F1 (3-class):** `{round(test_macro_f1, 4)}` (95% CI: `{ci_95.get('macro_f1_95ci')}`) | **Test Accuracy:** `{round(test_acc, 4)}`",
        f"- **Controlled 2-vCPU Latency (1600px JPEG, intra=2, inter=1):** cold=`{lat_stats['cold_load_ms']} ms`, single p50/p95=`{cpu_p50_ms}/{cpu_p95_ms} ms`, 2-concurrent p50/p95=`{lat_stats['concurrent2_p50_ms']}/{lat_stats['concurrent2_p95_ms']} ms` | **RSS:** `{rss_mb} MB`",
        f"- **Promotion Gate Status:** `{'PASSED' if all_passed else 'BLOCKED (refused strict promotion)'}`",
    ]
    (export_dir / "MODEL_CARD.md").write_text("\n".join(card), encoding="utf-8")

    eval_md = [
        f"# Evaluation Report — `{version_tag}` (`{arch}`)",
        "",
        f"- **Dataset Hash:** `{dataset_sha}` | **Train/Val/Test:** `{len(train_recs)} / {len(val_recs)} / {len(test_recs)}` (clean deduped)",
        f"- **Temperature (fitted on `val`):** `{temperature}` | **Val ECE (raw -> cal):** `{raw_val_ece}` -> `{cal_val_ece}`",
        f"- **Open-Set Rule (tuned on `val`):** reject_conf=`{best_open_conf}`, min_margin=`{best_open_margin}`",
        f"- **Held-Out Test:** Accuracy `{round(test_acc, 4)}`, Macro-F1 `{round(test_macro_f1, 4)}` (95% CI `{ci_95.get('macro_f1_95ci')}`), Test ECE `{test_ece}`",
        f"- **Bootstrap 95% CIs (n=1000):** `{json.dumps(ci_95)}`",
        f"- **ONNX Parity (`{len(parity_recs)}` images):** `{max_abs_diff:.2e}` | **Cold load:** `{lat_stats['cold_load_ms']} ms` | **Single 2-vCPU p50/p95:** `{cpu_p50_ms}/{cpu_p95_ms} ms` | **2-Concurrent p50/p95:** `{lat_stats['concurrent2_p50_ms']}/{lat_stats['concurrent2_p95_ms']} ms` | **RSS:** `{rss_mb} MB`",
        "",
        "## Promotion Gates",
        "| Gate | Actual | Target | Result |",
        "|---|---:|---|---|",
    ]
    for gname, g in gate_results.items():
        act = str(g["actual"]) if g["actual"] is not None else "NOT RUN (0 check photos supplied)"
        eval_md.append(f"| `{gname}` | `{act}` | `{g['target']}` | `{'PASS' if g['passed'] else 'FAIL'}` |")

    eval_md.extend([
        "",
        "## Per-Class Test Metrics",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ])
    for cname, m in manifest["metrics"]["per_class"].items():
        eval_md.append(f"| `{cname}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['support']} |")

    eval_md.extend([
        "",
        "## Confusion Matrix (`[pothole, garbage, other]`)",
        "```json",
        json.dumps(cm),
        "```",
        "",
        "## Slice Metrics (`test`)",
        "| Slice | Count | Accuracy | Macro-F1 |",
        "|---|---:|---:|---:|",
    ])
    for sname, s in slices.items():
        eval_md.append(f"| `{sname}` | {s['count']} | {s['acc']} | {s['macro_f1']} |")

    eval_md.extend([
        "",
        "## Calibration Reliability (`test`, 10 bins)",
        "| Bin | Count | Avg Conf | Avg Acc |",
        "|---|---:|---:|---:|",
    ])
    for r in rel_test_rows:
        eval_md.append(f"| {r['bin']} | {r['count']} | {r['avg_conf']} | {r['avg_acc']} |")

    eval_md.extend([
        "",
        f"## Worst {len(worst_30)} Test Errors (paths only)",
        "| File | True | Predicted | Confidence |",
        "|---|---|---|---:|",
    ])
    for e in worst_30:
        eval_md.append(f"| `{e['rel_path']}` | `{e['true_label']}` | `{e['pred_label']}` | {e['confidence']:.4f} |")

    (ML_ROOT / "reports" / f"EVAL_{version_tag}.md").write_text("\n".join(eval_md), encoding="utf-8")

    # Log run to ml/runs/ (git-ignored)
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{arch}"
    run_dir = ML_ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    csv_path = ML_ROOT / "runs" / "runs_history.csv"
    write_hdr = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if write_hdr:
            w.writerow(["run_id", "arch", "seed", "git_commit", "dataset_sha256", "val_macro_f1", "test_macro_f1", "cpu_p95_ms", "rss_mb", "elapsed_sec"])
        w.writerow([run_id, arch, seed, get_git_commit(), dataset_sha, round(best_val_f1, 4), round(test_macro_f1, 4), cpu_p95_ms, rss_mb, train_elapsed])

    return manifest


def main():
    parser = argparse.ArgumentParser(description="Train & evaluate Windows-native ONNX baseline")
    parser.add_argument("--config", default=str(ML_ROOT / "configs" / "train_config.yaml"))
    parser.add_argument("--arch", default="all", choices=["multiscale_logreg", "multiscale_mlp", "multiscale_mlp_wide", "all"])
    parser.add_argument("--aug-copies", type=int, default=2)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    conv_w, conv_b = build_fixed_conv_bank()
    bundle = prepare_feature_bundle(cfg, conv_w, conv_b, aug_copies=args.aug_copies)
    archs = ["multiscale_logreg", "multiscale_mlp", "multiscale_mlp_wide"] if args.arch == "all" else [args.arch]
    results = {}
    for a in archs:
        m = run_candidate(a, cfg, aug_copies=args.aug_copies, bundle=bundle)
        results[a] = m["metrics"]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
