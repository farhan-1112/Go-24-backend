"""Transfer-learning trainer & ONNX grafter using Apache-2.0 MobileNetV2-12 on onnxruntime.

Zero PyTorch / _ml_dtypes_ext DLL dependencies at train or inference time:
1. Verifies SHA-256 of `ml/pretrained/mobilenetv2-12.onnx` (Apache-2.0, ONNX Model Zoo).
2. Extracts 1280-dim penultimate embeddings (`472`) using onnxruntime CPUExecutionProvider.
3. Trains & compares regularized LogisticRegression and MLP heads on `val` macro-F1.
4. Fits temperature scaling & open-set thresholds on `val` ONLY, then evaluates ONCE on `test`
   and `unrelated_eval` with n=1000 bootstrap 95% CIs and controlled 2-vCPU latency/RSS checks.
5. Grafts the trained scaler + head directly into the ONNX ModelProto (removing ImageNet 1000-way
   head) so production `LocalVisionProvider` loads one self-contained `model.onnx`.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import random
import sys
import sysconfig
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import yaml
from PIL import Image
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

from ml.data.augmentations import (  # noqa: E402
    apply_citizen_phone_augmentations,
    apply_whatsapp_recompression,
)
from ml.train_cpu_native import (  # noqa: E402
    LABELS,
    LABEL_TO_ID,
    apply_open_set_rule,
    balance_training_features,
    benchmark_onnx_2vcpu,
    bootstrap_ci_metrics,
    compute_ece,
    fit_temperature,
    get_git_commit,
    get_rss_mb,
)
from ml.utils.preprocessing import preprocess_pil_to_tensor, simulate_backend_jpeg  # noqa: E402

BACKBONE_PATH = ML_ROOT / "pretrained" / "mobilenetv2-12.onnx"
BACKBONE_SHA256 = "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5"
PENULTIMATE_TENSOR = "472"


def _load_onnx_pb2():
    pb_path = Path(sysconfig.get_paths()["purelib"]) / "onnx" / "onnx_ml_pb2.py"
    spec = importlib.util.spec_from_file_location("onnx_ml_pb2", pb_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def verify_backbone() -> bytes:
    if not BACKBONE_PATH.exists():
        raise FileNotFoundError(
            f"Missing {BACKBONE_PATH}. Download onnxmodelzoo/mobilenetv2-12.onnx first."
        )
    raw = BACKBONE_PATH.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != BACKBONE_SHA256:
        raise RuntimeError(f"Backbone SHA-256 mismatch: expected {BACKBONE_SHA256}, got {actual}")
    return raw


def _make_tensor_proto(pb, name: str, arr: np.ndarray):
    arr_c = np.ascontiguousarray(arr)
    tp = pb.TensorProto()
    tp.name = name
    tp.dims.extend(int(d) for d in arr_c.shape)
    if arr_c.dtype == np.float32:
        tp.data_type = pb.TensorProto.FLOAT
    elif arr_c.dtype == np.int64:
        tp.data_type = pb.TensorProto.INT64
    else:
        raise ValueError(f"Unsupported dtype {arr_c.dtype}")
    tp.raw_data = arr_c.tobytes()
    return tp


def _make_attr_int(pb, name: str, val: int):
    a = pb.AttributeProto()
    a.name = name
    a.type = pb.AttributeProto.INT
    a.i = int(val)
    return a


def build_feature_extractor_onnx(backbone_bytes: bytes) -> bytes:
    pb = _load_onnx_pb2()
    model = pb.ModelProto()
    model.ParseFromString(backbone_bytes)
    vi = pb.ValueInfoProto()
    vi.name = PENULTIMATE_TENSOR
    vi.type.tensor_type.elem_type = pb.TensorProto.FLOAT
    d0 = vi.type.tensor_type.shape.dim.add()
    d0.dim_param = "batch_size"
    d1 = vi.type.tensor_type.shape.dim.add()
    d1.dim_value = 1280
    del model.graph.output[:]
    model.graph.output.append(vi)
    return model.SerializeToString()


def export_grafted_mobilenetv2_onnx(
    backbone_bytes: bytes,
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: Optional[np.ndarray] = None,
    b2: Optional[np.ndarray] = None,
) -> bytes:
    """Replaces MobileNetV2's 1000-class Gemm head with our trained scaler + linear/MLP head."""
    pb = _load_onnx_pb2()
    model = pb.ModelProto()
    model.ParseFromString(backbone_bytes)

    # Remove final ImageNet 1000-way Gemm node and its weights
    assert model.graph.node[-1].op_type == "Gemm"
    assert list(model.graph.node[-1].input)[0] == PENULTIMATE_TENSOR
    del model.graph.node[-1]

    kept_inits = [
        init
        for init in model.graph.initializer
        if init.name not in ("classifier.1.weight", "classifier.1.bias")
    ]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_inits)

    # Append StandardScaler
    model.graph.initializer.extend([
        _make_tensor_proto(pb, "go24_sc_mean", scaler_mean.reshape(1, -1).astype(np.float32)),
        _make_tensor_proto(pb, "go24_sc_std", scaler_std.reshape(1, -1).astype(np.float32)),
        _make_tensor_proto(pb, "go24_w1", w1.astype(np.float32)),
        _make_tensor_proto(pb, "go24_b1", b1.astype(np.float32)),
        _make_tensor_proto(pb, "go24_eps", np.array([1e-12], dtype=np.float32)),
    ])

    n_sub = pb.NodeProto(op_type="Sub", input=[PENULTIMATE_TENSOR, "go24_sc_mean"], output=["go24_sc_sub"], name="go24_scaler_sub")
    n_div = pb.NodeProto(op_type="Div", input=["go24_sc_sub", "go24_sc_std"], output=["go24_feat_scaled"], name="go24_scaler_div")
    model.graph.node.extend([n_sub, n_div])

    if w2 is not None and b2 is not None:
        model.graph.initializer.extend([
            _make_tensor_proto(pb, "go24_w2", w2.astype(np.float32)),
            _make_tensor_proto(pb, "go24_b2", b2.astype(np.float32)),
        ])
        fc1 = pb.NodeProto(op_type="Gemm", input=["go24_feat_scaled", "go24_w1", "go24_b1"], output=["go24_h1_pre"], name="go24_fc1")
        fc1.attribute.append(_make_attr_int(pb, "transB", 1))
        relu1 = pb.NodeProto(op_type="Relu", input=["go24_h1_pre"], output=["go24_h1"], name="go24_relu1")
        fc2 = pb.NodeProto(op_type="Gemm", input=["go24_h1", "go24_w2", "go24_b2"], output=["logits"], name="go24_fc2")
        fc2.attribute.append(_make_attr_int(pb, "transB", 1))
        emb_src = "go24_h1"
        emb_dim = int(w1.shape[0])
        num_classes = int(w2.shape[0])
        model.graph.node.extend([fc1, relu1, fc2])
    else:
        fc = pb.NodeProto(op_type="Gemm", input=["go24_feat_scaled", "go24_w1", "go24_b1"], output=["logits"], name="go24_fc_out")
        fc.attribute.append(_make_attr_int(pb, "transB", 1))
        emb_src = "go24_feat_scaled"
        emb_dim = int(w1.shape[1])
        num_classes = int(w1.shape[0])
        model.graph.node.append(fc)

    # L2-normalized embedding output (compatible with opset 12 ReduceSum axes attribute)
    n_sq = pb.NodeProto(op_type="Mul", input=[emb_src, emb_src], output=["go24_emb_sq"], name="go24_emb_sq")
    n_sum = pb.NodeProto(op_type="ReduceSum", input=["go24_emb_sq"], output=["go24_emb_sum"], name="go24_emb_sum")
    n_sum.attribute.append(_make_attr_int(pb, "keepdims", 1))
    n_sum.attribute.append(pb.AttributeProto(name="axes", type=pb.AttributeProto.INTS, ints=[1]))
    n_add = pb.NodeProto(op_type="Add", input=["go24_emb_sum", "go24_eps"], output=["go24_emb_safe"], name="go24_emb_add")
    n_sqrt = pb.NodeProto(op_type="Sqrt", input=["go24_emb_safe"], output=["go24_emb_norm"], name="go24_emb_sqrt")
    n_ediv = pb.NodeProto(op_type="Div", input=[emb_src, "go24_emb_norm"], output=["embedding"], name="go24_emb_div")
    model.graph.node.extend([n_sq, n_sum, n_add, n_sqrt, n_ediv])

    # Update graph outputs
    del model.graph.output[:]
    for oname, odim in (("logits", num_classes), ("embedding", emb_dim)):
        vi = pb.ValueInfoProto()
        vi.name = oname
        vi.type.tensor_type.elem_type = pb.TensorProto.FLOAT
        d0 = vi.type.tensor_type.shape.dim.add()
        d0.dim_param = "batch_size"
        d1 = vi.type.tensor_type.shape.dim.add()
        d1.dim_value = odim
        model.graph.output.append(vi)

    return model.SerializeToString()


def extract_embeddings(
    sess: ort.InferenceSession,
    records: List[Dict[str, Any]],
    preprocess_spec: Dict[str, Any],
    aug_copies: int = 0,
    seed: int = 42,
    simulate_whatsapp: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    in_name = sess.get_inputs()[0].name
    batch_imgs: List[np.ndarray] = []
    ys: List[int] = []
    rng = random.Random(seed)

    for idx, rec in enumerate(records):
        with Image.open(REPO_ROOT / rec["rel_path"]) as im:
            im.load()
            sanitized = simulate_backend_jpeg(im)
            if simulate_whatsapp:
                sanitized = apply_whatsapp_recompression(sanitized, rng)
        batch_imgs.append(preprocess_pil_to_tensor(sanitized, spec=preprocess_spec)[0])
        ys.append(LABEL_TO_ID[rec["label"]])

        for copy_i in range(aug_copies):
            aug_rng = random.Random(seed + (copy_i + 1) * 100_003 + idx)
            aug_img = apply_citizen_phone_augmentations(sanitized, aug_rng)
            batch_imgs.append(preprocess_pil_to_tensor(aug_img, spec=preprocess_spec)[0])
            ys.append(LABEL_TO_ID[rec["label"]])

    if not batch_imgs:
        return np.zeros((0, 1280), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    feats: List[np.ndarray] = []
    for start in range(0, len(batch_imgs), 32):
        chunk = np.stack(batch_imgs[start : start + 32], axis=0).astype(np.float32)
        emb = sess.run([PENULTIMATE_TENSOR], {in_name: chunk})[0]
        feats.append(emb.astype(np.float32))
    return np.vstack(feats), np.array(ys, dtype=np.int64)


def prepare_mobilenet_bundle(
    cfg: Dict[str, Any],
    backbone_bytes: bytes,
    aug_copies: int = 3,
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

    cache_dir = ML_ROOT / "runs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"feat_cache_mbv2_{dataset_sha}_aug{aug_copies}.npz"

    if use_cache and cache_path.exists():
        print(f"[ml] Loading cached MobileNetV2 embeddings from {cache_path.name}...", flush=True)
        npz = np.load(cache_path)
        data = {k: npz[k] for k in npz.files}
    else:
        feat_onnx = build_feature_extractor_onnx(backbone_bytes)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        sess = ort.InferenceSession(feat_onnx, sess_options=opts, providers=["CPUExecutionProvider"])
        print(f"[ml] Extracting MobileNetV2 embeddings (train={len(train_recs)} x {1+aug_copies}, val={len(val_recs)}, test={len(test_recs)}, unrel={len(unrel_recs)})...", flush=True)
        X_tr, y_tr = extract_embeddings(sess, train_recs, cfg["preprocessing"], aug_copies=aug_copies, seed=seed)
        print("[ml] Extracted MobileNetV2 train embeddings.", flush=True)
        X_va, y_va = extract_embeddings(sess, val_recs, cfg["preprocessing"], aug_copies=0, seed=seed)
        X_te, y_te = extract_embeddings(sess, test_recs, cfg["preprocessing"], aug_copies=0, seed=seed)
        X_wa, y_wa = extract_embeddings(sess, test_recs, cfg["preprocessing"], aug_copies=0, seed=seed, simulate_whatsapp=True)
        X_un, y_un = extract_embeddings(sess, unrel_recs, cfg["preprocessing"], aug_copies=0, seed=seed)
        X_rw, y_rw = extract_embeddings(sess, rw_recs, cfg["preprocessing"], aug_copies=0, seed=seed)
        data = {
            "X_tr": X_tr, "y_tr": y_tr,
            "X_va": X_va, "y_va": y_va,
            "X_te": X_te, "y_te": y_te,
            "X_wa": X_wa, "y_wa": y_wa,
            "X_un": X_un, "y_un": y_un,
            "X_rw": X_rw, "y_rw": y_rw,
        }
        np.savez_compressed(cache_path, **data)
        print(f"[ml] Saved MobileNetV2 embedding cache to {cache_path.name}.", flush=True)

    return {
        **data,
        "train_recs": train_recs,
        "val_recs": val_recs,
        "test_recs": test_recs,
        "rw_recs": rw_recs,
        "unrel_recs": unrel_recs,
        "dataset_sha": dataset_sha,
    }


def run_candidate(arch: str, cfg: Dict[str, Any], backbone_bytes: bytes, bundle: Dict[str, Any]) -> Dict[str, Any]:
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    t0 = time.monotonic()

    train_recs = bundle["train_recs"]
    val_recs = bundle["val_recs"]
    test_recs = bundle["test_recs"]
    dataset_sha = bundle["dataset_sha"]
    X_tr, y_tr = bundle["X_tr"], bundle["y_tr"]
    X_va, y_va = bundle["X_va"], bundle["y_va"]
    X_te, y_te = bundle["X_te"], bundle["y_te"]
    X_wa, y_wa = bundle["X_wa"], bundle["y_wa"]
    X_un, _y_un = bundle["X_un"], bundle["y_un"]
    X_rw, y_rw = bundle["X_rw"], bundle["y_rw"]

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

    if arch == "mobilenetv2_logreg":
        best_val_score, best_clf = -1.0, None
        for C in (0.01, 0.03, 0.05, 0.1, 0.25, 0.5):
            for g_boost in (1.0, 1.35, 1.75):
                # Compute balanced base weights and apply minority garbage boost on val selection
                counts = np.bincount(y_tr, minlength=3)
                cw = {i: float(len(y_tr)) / (3.0 * max(1, int(counts[i]))) for i in present_ids}
                if 1 in cw:
                    cw[1] *= g_boost
                clf = LogisticRegression(C=C, max_iter=1500, class_weight=cw, random_state=seed)
                clf.fit(X_tr_s, y_tr)
                preds = clf.predict(X_va_s)
                vf1 = float(f1_score(y_va, preds, labels=present_ids, average="macro", zero_division=0.0))
                _, vrec, _, _ = precision_recall_fscore_support(y_va, preds, labels=[0, 1, 2], zero_division=0.0)
                score = vf1 + 0.15 * min(float(vrec[1]), 0.92)
                if score > best_val_score:
                    best_val_score, best_clf = score, clf

        w1 = np.zeros((3, X_tr_s.shape[1]), dtype=np.float32)
        b1 = np.full((3,), -12.0, dtype=np.float32)
        for r_i, cls_id in enumerate(best_clf.classes_):
            w1[int(cls_id)] = best_clf.coef_[r_i].astype(np.float32)
            b1[int(cls_id)] = float(best_clf.intercept_[r_i])
        w2, b2 = None, None

        def _forward(xs):
            logits = xs @ w1.T + b1
            norms = np.linalg.norm(xs, axis=1, keepdims=True) + 1e-12
            return logits, xs / norms

    elif arch == "mobilenetv2_mlp":
        hidden_dim = 128
        best_val_f1, best_mlp = -1.0, None
        for alpha in (0.1, 0.5, 1.5, 3.0):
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
            vf1 = float(f1_score(y_va, preds, labels=present_ids, average="macro", zero_division=0.0))
            if vf1 > best_val_f1:
                best_val_f1, best_mlp = vf1, mlp

        w1 = best_mlp.coefs_[0].T.astype(np.float32)
        b1 = best_mlp.intercepts_[0].astype(np.float32)
        w2 = np.zeros((3, hidden_dim), dtype=np.float32)
        b2 = np.full((3,), -12.0, dtype=np.float32)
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
    version_tag = f"v0.3.0-{arch}"
    export_dir = ML_ROOT / "exports" / version_tag
    export_dir.mkdir(parents=True, exist_ok=True)

    onnx_bytes = export_grafted_mobilenetv2_onnx(
        backbone_bytes=backbone_bytes,
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_std=scaler.scale_.astype(np.float32),
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
    )
    onnx_path = export_dir / "model.onnx"
    onnx_path.write_bytes(onnx_bytes)
    onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()

    # Parity check on >= 50 validation/test images comparing numpy head on backbone embeddings vs grafted ONNX
    feat_onnx = build_feature_extractor_onnx(backbone_bytes)
    feat_sess = ort.InferenceSession(feat_onnx, providers=["CPUExecutionProvider"])
    full_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feat_in = feat_sess.get_inputs()[0].name
    full_in = full_sess.get_inputs()[0].name
    parity_recs = (val_recs + test_recs)[:50]
    max_abs_diff = 0.0
    for rec in parity_recs:
        with Image.open(REPO_ROOT / rec["rel_path"]) as im:
            im.load()
            arr = preprocess_pil_to_tensor(simulate_backend_jpeg(im), spec=cfg["preprocessing"])
        emb = feat_sess.run([PENULTIMATE_TENSOR], {feat_in: arr})[0]
        emb_s = ((emb - scaler.mean_) / scaler.scale_).astype(np.float32)
        ref_logits, _ = _forward(emb_s)
        ort_logits = full_sess.run(["logits"], {full_in: arr})[0]
        diff = float(np.max(np.abs(ref_logits - ort_logits)))
        if diff > max_abs_diff:
            max_abs_diff = diff

    # Calibration & Open-Set thresholds tuned on VAL ONLY
    val_logits, _ = _forward(X_va_s)
    raw_val_probs = np.exp((val_logits - val_logits.max(axis=1, keepdims=True)))
    raw_val_probs = raw_val_probs / raw_val_probs.sum(axis=1, keepdims=True)
    raw_val_ece, _ = compute_ece(raw_val_probs[:, present_ids], np.array([present_ids.index(y) for y in y_va]))
    temperature = fit_temperature(val_logits[:, present_ids], np.array([present_ids.index(y) for y in y_va]))

    def _softmax_t(lg: np.ndarray) -> np.ndarray:
        sc = lg / max(1e-4, float(temperature))
        sh = sc - sc.max(axis=1, keepdims=True)
        ex = np.exp(sh)
        return ex / ex.sum(axis=1, keepdims=True)

    cal_val_probs = _softmax_t(val_logits)
    cal_val_ece, _ = compute_ece(cal_val_probs[:, present_ids], np.array([present_ids.index(y) for y in y_va]))
    chosen_threshold = float(cfg["calibration"].get("default_mismatch_threshold", 0.70))

    best_open_conf, best_open_margin, best_open_val_f1, best_open_score = 0.0, 0.0, -1.0, -1.0
    for oc in (0.0, 0.45, 0.50, 0.55, 0.60, 0.65):
        for om in (0.0, 0.05, 0.10):
            cand_preds = apply_open_set_rule(cal_val_probs, present_ids, oc, om)
            cand_f1 = float(f1_score(y_va, cand_preds, labels=present_ids, average="macro", zero_division=0.0))
            _, vrec, _, _ = precision_recall_fscore_support(y_va, cand_preds, labels=[0, 1, 2], zero_division=0.0)
            # Prefer rules that maintain minority garbage recall >= 0.88 on val alongside macro-F1
            cand_score = cand_f1 + (0.05 if float(vrec[1]) >= 0.88 else -0.05) + 0.01 * oc
            if cand_score > best_open_score:
                best_open_score, best_open_val_f1, best_open_conf, best_open_margin = cand_score, cand_f1, oc, om

    # Evaluate ONCE on held-out TEST set
    test_logits, _ = _forward(X_te_s)
    test_probs = _softmax_t(test_logits)
    y_te_pred = apply_open_set_rule(test_probs, present_ids, best_open_conf, best_open_margin)
    test_macro_f1 = float(f1_score(y_te, y_te_pred, labels=present_ids, average="macro", zero_division=0.0))
    test_acc = float((y_te == y_te_pred).mean())
    prec, rec, f1s, sup = precision_recall_fscore_support(y_te, y_te_pred, labels=[0, 1, 2], zero_division=0.0)
    cm = confusion_matrix(y_te, y_te_pred, labels=[0, 1, 2]).tolist()
    test_ece, rel_test_rows = compute_ece(test_probs[:, present_ids], np.array([present_ids.index(y) for y in y_te]))
    ci_95 = bootstrap_ci_metrics(y_te, y_te_pred, present_ids, n_boot=1000, seed=seed)

    # Slices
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
    wa_probs = _softmax_t(wa_logits)
    y_wa_pred = apply_open_set_rule(wa_probs, present_ids, best_open_conf, best_open_margin)
    slices["whatsapp_recompressed_test"] = {
        "count": len(y_wa),
        "acc": round(float((y_wa == y_wa_pred).mean()), 4),
        "macro_f1": round(float(f1_score(y_wa, y_wa_pred, labels=present_ids, average="macro", zero_division=0.0)), 4),
    }

    unrel_reject: Optional[float] = None
    if len(X_un_s) > 0:
        un_logits, _ = _forward(X_un_s)
        un_probs = _softmax_t(un_logits)
        un_pred = apply_open_set_rule(un_probs, present_ids, best_open_conf, best_open_margin)
        unrel_reject = round(float((un_pred == 2).mean()), 4)

    rw_false_mismatch: Optional[float] = None
    if len(X_rw_s) > 0:
        rw_logits, _ = _forward(X_rw_s)
        rw_probs = _softmax_t(rw_logits)
        rw_pred = apply_open_set_rule(rw_probs, present_ids, best_open_conf, best_open_margin)
        rw_conf = rw_probs.max(axis=1)
        rw_false_mismatch = round(float(((rw_pred != y_rw) & (rw_conf >= chosen_threshold)).mean()), 4)

    lat_stats = benchmark_onnx_2vcpu(onnx_path, test_recs, cfg["preprocessing"])
    cpu_p50_ms = lat_stats["single_p50_ms"]
    cpu_p95_ms = lat_stats["single_p95_ms"]
    rss_mb = get_rss_mb()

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

    _, tr_embs = _forward(X_tr_s)
    centroids = {}
    for cid in present_ids:
        v = tr_embs[y_tr == cid].mean(axis=0)
        centroids[LABELS[cid]] = (v / (np.linalg.norm(v) + 1e-8)).astype(float).tolist()

    manifest = {
        "version": version_tag,
        "arch": arch,
        "backbone": "onnxmodelzoo/mobilenetv2-12 (Apache-2.0)",
        "backbone_sha256": BACKBONE_SHA256,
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
            "open_set_reject_confidence": best_open_conf,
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
            "backbone": "onnxmodelzoo/mobilenetv2-12 (Apache-2.0)",
            "inference_runtime": "onnxruntime (MIT License)",
            "training_stack": "numpy, scipy, scikit-learn (BSD-3-Clause), Pillow (HPND)",
            "training_data": "Go-24 dataset + curated permissive Wikimedia Commons & self-rendered 'other' (see ml/LICENSES.csv)",
        },
    }
    (export_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    card = [
        f"# Model Card — Go-24 Civic Vision Classifier (`{version_tag}`)",
        "",
        "> **Advisory Notice:** Non-binding advisory category signal (`pothole`, `garbage`, `other`). Severity stays `pending` for officer assignment.",
        "",
        f"- **Backbone:** `MobileNetV2-12` (`Apache-2.0`, SHA-256 `{BACKBONE_SHA256[:16]}...`) + `{arch}` head",
        f"- **ONNX SHA-256:** `{onnx_sha}` | **File Size:** `{round(len(onnx_bytes)/1024/1024, 2)} MB`",
        f"- **Numerical Parity (`{len(parity_recs)}` images):** max abs diff = `{max_abs_diff:.2e}`",
        f"- **Test Macro-F1 (3-class):** `{round(test_macro_f1, 4)}` (95% CI: `{ci_95.get('macro_f1_95ci')}`) | **Unrelated Rejection:** `{unrel_reject}`",
        f"- **Controlled 2-vCPU Latency (1600px JPEG):** single p50/p95=`{cpu_p50_ms}/{cpu_p95_ms} ms`, 2-concurrent p50/p95=`{lat_stats['concurrent2_p50_ms']}/{lat_stats['concurrent2_p95_ms']} ms` | **RSS:** `{rss_mb} MB`",
    ]
    (export_dir / "MODEL_CARD.md").write_text("\n".join(card), encoding="utf-8")

    eval_md = [
        f"# Evaluation Report — `{version_tag}` (`{arch}`)",
        "",
        f"- **Dataset Hash:** `{dataset_sha}` | **Train/Val/Test:** `{len(train_recs)} / {len(val_recs)} / {len(test_recs)}` (clean deduped)",
        f"- **Temperature (fitted on `val`):** `{temperature}` | **Val ECE (raw -> cal):** `{raw_val_ece}` -> `{cal_val_ece}`",
        f"- **Open-Set Rule (tuned on `val`):** reject_conf=`{best_open_conf}`, min_margin=`{best_open_margin}`",
        f"- **Held-Out Test:** Accuracy `{round(test_acc, 4)}`, Macro-F1 `{round(test_macro_f1, 4)}` (95% CI `{ci_95.get('macro_f1_95ci')}`), Test ECE `{test_ece}`",
        f"- **Unrelated Eval Rejection (`60` images):** `{unrel_reject}`",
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

    (ML_ROOT / "reports" / f"EVAL_{version_tag}.md").write_text("\n".join(eval_md), encoding="utf-8")

    csv_path = ML_ROOT / "runs" / "runs_history.csv"
    write_hdr = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if write_hdr:
            w.writerow(["run_id", "arch", "seed", "git_commit", "dataset_sha256", "val_macro_f1", "test_macro_f1", "cpu_p95_ms", "rss_mb", "elapsed_sec"])
        run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{arch}"
        w.writerow([run_id, arch, seed, get_git_commit(), dataset_sha, round(best_open_val_f1, 4), round(test_macro_f1, 4), cpu_p95_ms, rss_mb, train_elapsed])

    return manifest


def main():
    parser = argparse.ArgumentParser(description="Train & export MobileNetV2 ONNX transfer classifier")
    parser.add_argument("--config", default=str(ML_ROOT / "configs" / "train_config.yaml"))
    parser.add_argument("--arch", default="all", choices=["mobilenetv2_logreg", "mobilenetv2_mlp", "all"])
    parser.add_argument("--aug-copies", type=int, default=3)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    backbone_bytes = verify_backbone()
    bundle = prepare_mobilenet_bundle(cfg, backbone_bytes, aug_copies=args.aug_copies)
    archs = ["mobilenetv2_logreg", "mobilenetv2_mlp"] if args.arch == "all" else [args.arch]
    results = {}
    for a in archs:
        print(f"[ml] Training {a}...", flush=True)
        m = run_candidate(a, cfg, backbone_bytes, bundle)
        results[a] = m["metrics"]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
