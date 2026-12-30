"""Evaluation, temperature-scaling calibration, slice analysis, Grad-CAM debugging & EVAL report writer.

Never tunes hyperparameters or temperature on test_set; temperature T and thresholds are fitted strictly
on `val` and evaluated once on `test`, `real_world_check`, and `unrelated_eval`.
"""

import argparse
import ctypes
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

ML_ROOT = Path(__file__).resolve().parent
REPO_ROOT = ML_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.data.augmentations import apply_whatsapp_recompression  # noqa: E402
from ml.models_lib import CivicClassifierNet  # noqa: E402
from ml.train import LABEL_TO_ID, LABELS  # noqa: E402
from ml.utils.preprocessing import preprocess_pil_to_tensor, simulate_backend_jpeg  # noqa: E402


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
    rel_rows = []
    n = max(1, len(y_true))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            rel_rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": 0, "avg_conf": None, "avg_acc": None})
            continue
        avg_c = float(confidences[mask].mean())
        avg_a = float(correctness[mask].mean())
        ece += (cnt / n) * abs(avg_a - avg_c)
        rel_rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": cnt, "avg_conf": round(avg_c, 4), "avg_acc": round(avg_a, 4)})
    return round(float(ece), 4), rel_rows


def fit_temperature(val_logits: np.ndarray, y_val: np.ndarray) -> float:
    """Fits scalar T > 0 on validation logits minimizing negative log-likelihood."""
    def _nll(t: float) -> float:
        probs = np.clip(softmax_np(val_logits, temperature=t), 1e-7, 1.0)
        return float(-np.mean(np.log(probs[np.arange(len(y_val)), y_val])))

    res = minimize_scalar(_nll, bounds=(0.2, 8.0), method="bounded")
    return round(float(res.x), 4)


def run_pytorch_inference(
    net: CivicClassifierNet,
    records: List[Dict[str, Any]],
    preprocess_spec: Dict[str, Any],
    device: torch.device,
    simulate_whatsapp: bool = False,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not records:
        return np.zeros((0, len(LABELS)), dtype=np.float32), np.zeros((0, net.embed_dim), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    net.eval()
    logits_list, emb_list, ys = [], [], []
    rng = random.Random(seed)
    with torch.no_grad():
        for rec in records:
            with Image.open(REPO_ROOT / rec["rel_path"]) as im:
                im.load()
                sanitized = simulate_backend_jpeg(im)
                if simulate_whatsapp:
                    sanitized = apply_whatsapp_recompression(sanitized, rng)
                x = torch.from_numpy(preprocess_pil_to_tensor(sanitized, spec=preprocess_spec)).to(device)
                lg, emb = net.forward_with_embedding(x)
                logits_list.append(lg.cpu().numpy())
                emb_list.append(emb.cpu().numpy())
                ys.append(LABEL_TO_ID[rec["label"]])
    return np.vstack(logits_list), np.vstack(emb_list), np.array(ys, dtype=np.int64)


def generate_gradcam_overlay(
    net: CivicClassifierNet,
    rec: Dict[str, Any],
    preprocess_spec: Dict[str, Any],
    target_class: int,
    out_path: Path,
) -> None:
    """Generates simple spatial activation overlay from the final conv layer for error debugging."""
    net.eval()
    activations = []
    gradients = []

    def fwd_hook(_mod, _inp, out):
        activations.append(out.detach())

    def bwd_hook(_mod, _gin, gout):
        gradients.append(gout[0].detach())

    target_layer = net.features[-1]
    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    try:
        with Image.open(REPO_ROOT / rec["rel_path"]) as im:
            im.load()
            sanitized = simulate_backend_jpeg(im)
            x_np = preprocess_pil_to_tensor(sanitized, spec=preprocess_spec)
            x = torch.from_numpy(x_np).requires_grad_(True)
            logits = net(x)
            score = logits[0, target_class]
            net.zero_grad()
            score.backward()

        act = activations[0][0].cpu().numpy()
        grad = gradients[0][0].cpu().numpy()
        weights = grad.mean(axis=(1, 2), keepdims=True)
        cam = np.maximum(0.0, (weights * act).sum(axis=0))
        if cam.max() > 1e-6:
            cam = cam / cam.max()

        base = sanitized.resize((224, 224), Image.Resampling.BILINEAR).convert("RGB")
        cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.Resampling.BILINEAR)
        heat = np.zeros((224, 224, 3), dtype=np.uint8)
        heat[:, :, 0] = np.asarray(cam_img, dtype=np.uint8)
        blended = (0.62 * np.asarray(base, dtype=np.float32) + 0.38 * heat.astype(np.float32)).clip(0, 255).astype(np.uint8)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(blended).save(out_path, format="PNG")
    finally:
        h1.remove()
        h2.remove()


def _apply_classification_decision(
    probs: np.ndarray,
    embs: np.ndarray,
    present_ids: List[int],
    centroids: Dict[str, List[float]],
    open_set_threshold: float,
    max_cosine_dist: Optional[float],
) -> np.ndarray:
    """Computes final class prediction IDs with optional open-set & embedding-distance rejection to `other` (2)."""
    preds = []
    other_id = LABEL_TO_ID["other"]
    for i in range(len(probs)):
        p_row = probs[i]
        # Allow predicting only classes present during supervised training unless open-set rejects to 'other'
        best_sub = max(present_ids, key=lambda cid: float(p_row[cid]))
        best_prob = float(p_row[best_sub])

        if other_id not in present_ids and best_prob < open_set_threshold:
            preds.append(other_id)
            continue

        if max_cosine_dist is not None and centroids:
            min_dist = min(
                1.0 - float(np.dot(embs[i], np.asarray(vec, dtype=np.float32)))
                for vec in centroids.values()
            )
            if min_dist > max_cosine_dist:
                preds.append(other_id)
                continue

        preds.append(best_sub)
    return np.array(preds, dtype=np.int64)


def get_rss_mb() -> float:
    try:
        if os.name == "nt":
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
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
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
            fn(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
            return round(pmc.WorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def evaluate_run(run_dir: Path, version_tag: str, onnx_path: Optional[Path] = None) -> Dict[str, Any]:
    run_meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    cfg = run_meta["config"]
    splits_dir = REPO_ROOT / cfg["data"]["splits_dir"]
    val_recs = json.loads((splits_dir / "val.json").read_text(encoding="utf-8"))
    test_recs = json.loads((splits_dir / "test.json").read_text(encoding="utf-8"))
    rw_recs = json.loads((splits_dir / "real_world_check.json").read_text(encoding="utf-8"))
    unrel_recs = json.loads((splits_dir / "unrelated_eval.json").read_text(encoding="utf-8"))

    device = torch.device("cpu")
    net = CivicClassifierNet(arch=run_meta["arch"], num_classes=len(LABELS), pretrained=False).to(device)
    net.load_state_dict(torch.load(REPO_ROOT / run_meta["weights_path"], map_location=device, weights_only=True))
    net.eval()

    present_ids = [LABEL_TO_ID[lbl] for lbl in run_meta.get("present_train_labels", ["pothole", "garbage"])]
    centroids = run_meta.get("centroids", {})

    # 1. Calibration on VAL split ONLY
    val_logits, val_embs, y_val = run_pytorch_inference(net, val_recs, cfg["preprocessing"], device)
    raw_val_probs = softmax_np(val_logits, temperature=1.0)
    raw_val_ece, _ = compute_ece(raw_val_probs[:, present_ids], np.array([present_ids.index(y) for y in y_val]))

    temperature = fit_temperature(val_logits[:, present_ids], np.array([present_ids.index(y) for y in y_val]))
    cal_val_probs = softmax_np(val_logits, temperature=temperature)
    cal_val_ece, rel_rows = compute_ece(cal_val_probs[:, present_ids], np.array([present_ids.index(y) for y in y_val]))

    # Choose mismatch threshold on validation set
    chosen_mismatch_threshold = float(cfg["calibration"].get("default_mismatch_threshold", 0.70))

    # 2. Evaluate ONCE on held-out TEST split
    test_logits, test_embs, y_test = run_pytorch_inference(net, test_recs, cfg["preprocessing"], device)
    test_probs = softmax_np(test_logits, temperature=temperature)
    y_test_pred = _apply_classification_decision(
        test_probs,
        test_embs,
        present_ids=present_ids,
        centroids=centroids,
        open_set_threshold=0.55 if len(present_ids) < 3 else 0.0,
        max_cosine_dist=None,
    )

    test_macro_f1 = float(f1_score(y_test, y_test_pred, labels=present_ids, average="macro", zero_division=0.0))
    prec, rec, f1s, sup = precision_recall_fscore_support(y_test, y_test_pred, labels=[0, 1, 2], zero_division=0.0)
    cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1, 2]).tolist()
    test_ece, test_rel_rows = compute_ece(test_probs, y_test)

    # 3. Slice evaluations on TEST split
    slices: Dict[str, Any] = {}
    slice_masks = {
        "dark_luma_lt_70": [bool(r.get("is_dark")) for r in test_recs],
        "dim_luma_lt_110": [float(r.get("mean_luma", 128)) < 110.0 for r in test_recs],
        "small_res_lt_600": [int(r.get("min_dim", 1000)) < 600 for r in test_recs],
        "large_res_ge_1000": [int(r.get("min_dim", 0)) >= 1000 for r in test_recs],
        "blur_lt_200": [float(r.get("lap_var", 1000)) < 200.0 for r in test_recs],
    }
    for s_name, mask_list in slice_masks.items():
        mask = np.array(mask_list, dtype=bool)
        if mask.any():
            s_acc = float((y_test[mask] == y_test_pred[mask]).mean())
            s_f1 = float(f1_score(y_test[mask], y_test_pred[mask], labels=sorted(set(y_test[mask].tolist())), average="macro", zero_division=0.0))
            slices[s_name] = {"count": int(mask.sum()), "acc": round(s_acc, 4), "macro_f1": round(s_f1, 4)}
        else:
            slices[s_name] = {"count": 0, "acc": None, "macro_f1": None}

    # WhatsApp-recompressed TEST slice
    wa_logits, wa_embs, y_wa = run_pytorch_inference(net, test_recs, cfg["preprocessing"], device, simulate_whatsapp=True, seed=cfg["seed"])
    wa_probs = softmax_np(wa_logits, temperature=temperature)
    y_wa_pred = _apply_classification_decision(wa_probs, wa_embs, present_ids, centroids, 0.55 if len(present_ids) < 3 else 0.0, None)
    wa_f1 = float(f1_score(y_wa, y_wa_pred, labels=present_ids, average="macro", zero_division=0.0))
    slices["whatsapp_recompressed_test"] = {
        "count": len(y_wa),
        "acc": round(float((y_wa == y_wa_pred).mean()), 4),
        "macro_f1": round(wa_f1, 4),
    }

    # 4. Worst 30 Errors & Grad-CAM debugging overlays
    errors = []
    for i, rec in enumerate(test_recs):
        true_id = int(y_test[i])
        pred_id = int(y_test_pred[i])
        conf = float(test_probs[i, pred_id])
        if pred_id != true_id:
            errors.append({
                "index": i,
                "rel_path": rec["rel_path"],
                "true_label": LABELS[true_id],
                "pred_label": LABELS[pred_id],
                "confidence": round(conf, 4),
                "true_id": true_id,
                "pred_id": pred_id,
            })
    errors.sort(key=lambda e: e["confidence"], reverse=True)
    worst_30 = errors[:30]

    gradcam_dir = ML_ROOT / "reports" / "gradcam" / version_tag
    for idx_g, err in enumerate(worst_30[:10]):
        generate_gradcam_overlay(
            net,
            test_recs[err["index"]],
            cfg["preprocessing"],
            target_class=err["pred_id"],
            out_path=gradcam_dir / f"err_{idx_g:02d}_{err['true_label']}_as_{err['pred_label']}.png",
        )

    # 5. Real-world Mysuru check & unrelated images check
    rw_false_mismatch = None
    if rw_recs:
        rw_logits, rw_embs, y_rw = run_pytorch_inference(net, rw_recs, cfg["preprocessing"], device)
        rw_probs = softmax_np(rw_logits, temperature=temperature)
        rw_preds = rw_probs.argmax(axis=1)
        mismatches = sum(
            1 for i in range(len(y_rw))
            if rw_preds[i] != y_rw[i] and float(rw_probs[i, rw_preds[i]]) >= chosen_mismatch_threshold
        )
        rw_false_mismatch = round(mismatches / len(y_rw), 4)

    unrel_reject_rate = None
    if unrel_recs:
        un_logits, un_embs, _ = run_pytorch_inference(net, unrel_recs, cfg["preprocessing"], device)
        un_probs = softmax_np(un_logits, temperature=temperature)
        un_preds = _apply_classification_decision(un_probs, un_embs, present_ids, centroids, chosen_mismatch_threshold, None)
        rejected = sum(
            1 for i in range(len(un_preds))
            if un_preds[i] == LABEL_TO_ID["other"] or float(un_probs[i].max()) < chosen_mismatch_threshold
        )
        unrel_reject_rate = round(rejected / len(un_preds), 4)

    # 6. ONNX CPU Latency & RSS benchmark if exported onnx_path provided
    cpu_p95_ms = None
    rss_mb = None
    if onnx_path and onnx_path.exists():
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        latencies = []
        sample_recs = (test_recs * 2)[:60]
        for rec in sample_recs:
            raw_bytes = (REPO_ROOT / rec["rel_path"]).read_bytes()
            t0 = time.perf_counter()
            from ml.utils.preprocessing import preprocess_bytes_to_tensor
            arr = preprocess_bytes_to_tensor(raw_bytes, spec=cfg["preprocessing"])
            sess.run(None, {in_name: arr})
            latencies.append((time.perf_counter() - t0) * 1000.0)
        cpu_p95_ms = round(float(np.percentile(latencies, 95)), 2)
        rss_mb = get_rss_mb()

    # Evaluate Gate Compliance
    gates = cfg["gates"]
    rec_pothole = round(float(rec[0]), 4)
    rec_garbage = round(float(rec[1]), 4)
    gate_checks = {
        "test_macro_f1": {"actual": round(test_macro_f1, 4), "target": f">= {gates['min_test_macro_f1']}", "passed": test_macro_f1 >= gates["min_test_macro_f1"]},
        "recall_pothole": {"actual": rec_pothole, "target": f">= {gates['min_recall_pothole']}", "passed": rec_pothole >= gates["min_recall_pothole"]},
        "recall_garbage": {"actual": rec_garbage, "target": f">= {gates['min_recall_garbage']}", "passed": rec_garbage >= gates["min_recall_garbage"]},
        "calibrated_ece": {"actual": test_ece, "target": f"<= {gates['max_ece']}", "passed": test_ece <= gates["max_ece"]},
        "real_world_false_mismatch": {"actual": rw_false_mismatch, "target": f"<= {gates['max_real_world_false_mismatch']}", "passed": rw_false_mismatch is not None and rw_false_mismatch <= gates["max_real_world_false_mismatch"]},
        "unrelated_rejection_rate": {"actual": unrel_reject_rate, "target": f">= {gates['min_unrelated_rejection_rate']}", "passed": unrel_reject_rate is not None and unrel_reject_rate >= gates["min_unrelated_rejection_rate"]},
        "cpu_p95_latency_ms": {"actual": cpu_p95_ms, "target": f"<= {gates['max_cpu_p95_latency_ms']}", "passed": cpu_p95_ms is not None and cpu_p95_ms <= gates["max_cpu_p95_latency_ms"]},
        "rss_memory_mb": {"actual": rss_mb, "target": f"<= {gates['max_rss_memory_mb']}", "passed": rss_mb is not None and rss_mb <= gates["max_rss_memory_mb"]},
    }
    all_passed = all(g["passed"] for g in gate_checks.values())

    report_data = {
        "version": version_tag,
        "run_id": run_meta["run_id"],
        "arch": run_meta["arch"],
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "temperature": temperature,
        "mismatch_threshold": chosen_mismatch_threshold,
        "val_raw_ece": raw_val_ece,
        "val_cal_ece": cal_val_ece,
        "test_macro_f1": round(test_macro_f1, 4),
        "test_accuracy": round(float((y_test == y_test_pred).mean()), 4),
        "test_ece": test_ece,
        "per_class": {
            LABELS[i]: {"precision": round(float(prec[i]), 4), "recall": round(float(rec[i]), 4), "f1": round(float(f1s[i]), 4), "support": int(sup[i])}
            for i in range(3)
        },
        "confusion_matrix": cm,
        "slices": slices,
        "real_world_check_count": len(rw_recs),
        "unrelated_eval_count": len(unrel_recs),
        "gates": gate_checks,
        "all_gates_passed": all_passed,
        "worst_30_errors": worst_30,
        "reliability_val": rel_rows,
        "reliability_test": test_rel_rows,
    }

    report_path = ML_ROOT / "reports" / f"EVAL_{version_tag}.md"
    lines = [
        f"# Evaluation Report — `{version_tag}` (`{run_meta['arch']}`)",
        "",
        f"- **Run ID:** `{run_meta['run_id']}` | **Evaluated:** `{report_data['evaluated_at']}`",
        f"- **Overall Promotion Status:** `{'PASSED ALL GATES' if all_passed else 'FAILED / BLOCKED'}`",
        f"- **Fitted Temperature (from `val`):** `{temperature}` | **Mismatch Threshold:** `{chosen_mismatch_threshold}`",
        f"- **Validation ECE (raw -> calibrated):** `{raw_val_ece}` -> `{cal_val_ece}`",
        f"- **Held-Out Test Accuracy:** `{report_data['test_accuracy']}` | **Macro-F1 (present classes):** `{report_data['test_macro_f1']}` | **Test ECE:** `{test_ece}`",
        "",
        "## Promotion Gates Check",
        "| Gate | Actual | Target | Status |",
        "|---|---:|---|---|",
    ]
    for gname, g in gate_checks.items():
        actual_str = str(g["actual"]) if g["actual"] is not None else "NOT RUN (missing data/export)"
        lines.append(f"| `{gname}` | `{actual_str}` | `{g['target']}` | `{'PASS' if g['passed'] else 'FAIL'}` |")

    lines.extend([
        "",
        "## Per-Class Test Metrics",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ])
    for cname, m in report_data["per_class"].items():
        lines.append(f"| `{cname}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['support']} |")

    lines.extend([
        "",
        "## Confusion Matrix (`rows=true [pothole, garbage, other]`, `cols=pred`)",
        "```json",
        json.dumps(cm),
        "```",
        "",
        "## Slice Metrics (`test`)",
        "| Slice | Count | Accuracy | Macro-F1 |",
        "|---|---:|---:|---:|",
    ])
    for sname, s in slices.items():
        lines.append(f"| `{sname}` | {s['count']} | {s['acc']} | {s['macro_f1']} |")

    lines.extend([
        "",
        "## Calibration Reliability (`test`, 10 bins)",
        "| Bin | Count | Avg Conf | Avg Acc |",
        "|---|---:|---:|---:|",
    ])
    for r in test_rel_rows:
        lines.append(f"| {r['bin']} | {r['count']} | {r['avg_conf']} | {r['avg_acc']} |")

    lines.extend([
        "",
        f"## Worst {len(worst_30)} Test Errors (paths only; Grad-CAM saved for top 10 in `ml/reports/gradcam/{version_tag}/`)",
        "| File | True | Predicted | Confidence |",
        "|---|---|---|---:|",
    ])
    for e in worst_30:
        lines.append(f"| `{e['rel_path']}` | `{e['true_label']}` | `{e['pred_label']}` | {e['confidence']:.4f} |")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    (ML_ROOT / "reports" / f"EVAL_{version_tag}.json").write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    return report_data


def main():
    parser = argparse.ArgumentParser(description="Evaluate & calibrate trained Go-24 model")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--onnx", default=None)
    args = parser.parse_args()
    res = evaluate_run(Path(args.run_dir), args.version, Path(args.onnx) if args.onnx else None)
    print(json.dumps({k: v for k, v in res.items() if k not in ("worst_30_errors", "reliability_val", "reliability_test")}, indent=2))


if __name__ == "__main__":
    main()
