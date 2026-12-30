import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.promote import check_promotion_gates, promote_model  # noqa: E402
from ml.train_cpu_native import build_fixed_conv_bank, numpy_multiscale_features  # noqa: E402
from ml.utils.onnx_builder import build_multiscale_conv_mlp_onnx, build_tiny_conv_classifier_onnx  # noqa: E402
from ml.utils.preprocessing import preprocess_pil_to_tensor  # noqa: E402


def test_pure_onnx_multiscale_parity_with_numpy():
    conv_w, conv_b = build_fixed_conv_bank()
    feat_dim = conv_w.shape[0] * 18 + 48
    rng = np.random.default_rng(7)
    sc_mean = rng.normal(0.0, 0.2, feat_dim).astype(np.float32)
    sc_std = rng.uniform(0.5, 2.0, feat_dim).astype(np.float32)
    w1 = rng.normal(0.0, 0.1, (16, feat_dim)).astype(np.float32)
    b1 = rng.normal(0.0, 0.05, 16).astype(np.float32)
    w2 = rng.normal(0.0, 0.1, (3, 16)).astype(np.float32)
    b2 = rng.normal(0.0, 0.05, 3).astype(np.float32)

    onnx_bytes = build_multiscale_conv_mlp_onnx(conv_w, conv_b, sc_mean, sc_std, w1, b1, w2, b2)
    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    img = Image.new("RGB", (600, 480), color=(110, 95, 80))
    x = preprocess_pil_to_tensor(img)
    feat = numpy_multiscale_features(x, conv_w, conv_b)
    feat_s = (feat - sc_mean) / sc_std
    h = np.maximum(0.0, feat_s @ w1.T + b1)
    ref_logits = (h @ w2.T + b2)[None, :]

    ort_logits, ort_emb = sess.run(["logits", "embedding"], {in_name: x})
    assert ort_logits.shape == (1, 3)
    assert ort_emb.shape == (1, 16)
    assert float(np.max(np.abs(ref_logits - ort_logits))) < 1e-4


def test_promote_refuses_failing_gate_or_tampered_hash(tmp_path):
    export_dir = tmp_path / "exp"
    export_dir.mkdir()
    onnx_bytes = build_tiny_conv_classifier_onnx(np.ones((3, 3), np.float32), np.zeros(3, np.float32))
    onnx_path = export_dir / "model.onnx"
    onnx_path.write_bytes(onnx_bytes)
    sha = hashlib.sha256(onnx_bytes).hexdigest()
    (export_dir / "MODEL_CARD.md").write_text("# card", encoding="utf-8")

    # Case 1: Gate failure -> refused cleanly
    bad_manifest = {
        "version": "v1.0.0",
        "onnx_sha256": sha,
        "parity_check": {"max_abs_diff": 1e-6},
        "metrics": {
            "gates": {
                "test_macro_f1": {"actual": 0.72, "target": ">= 0.90", "passed": False},
            }
        },
    }
    (export_dir / "manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
    failures = check_promotion_gates(export_dir)
    assert any("test_macro_f1" in f for f in failures)

    with pytest.raises(SystemExit) as exc:
        promote_model(export_dir, target_models_dir=tmp_path / "models")
    assert exc.value.code == 1

    # Case 2: SHA mismatch -> refused cleanly
    tamper_manifest = {
        "version": "v1.0.0",
        "onnx_sha256": "0" * 64,
        "parity_check": {"max_abs_diff": 1e-6},
        "metrics": {"gates": {"test_macro_f1": {"actual": 0.95, "target": ">= 0.90", "passed": True}}},
    }
    (export_dir / "manifest.json").write_text(json.dumps(tamper_manifest), encoding="utf-8")
    assert any("SHA-256" in f for f in check_promotion_gates(export_dir))

    # Case 3: All valid -> promoted and `current` pointer written
    good_manifest = {
        "version": "v1.0.0",
        "onnx_sha256": sha,
        "parity_check": {"max_abs_diff": 1e-6},
        "metrics": {"gates": {"test_macro_f1": {"actual": 0.95, "target": ">= 0.90", "passed": True}}},
    }
    (export_dir / "manifest.json").write_text(json.dumps(good_manifest), encoding="utf-8")
    models_root = tmp_path / "models"
    promote_model(export_dir, target_models_dir=models_root)
    assert (models_root / "current").read_text(encoding="utf-8") == "v1.0.0"
    assert (models_root / "v1.0.0" / "model.onnx").exists()
