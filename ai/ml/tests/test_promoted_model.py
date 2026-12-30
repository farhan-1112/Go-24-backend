"""Smoke tests verifying a promoted ONNX model inside backend/models/current/.

Marked @pytest.mark.model so standard CI skips cleanly when no promoted ONNX weights are committed.
"""

import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
from PIL import Image

ML_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ML_ROOT.parent
PROMOTED_DIR = REPO_ROOT / "backend" / "models" / "current"

if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))


def _require_promoted_model() -> Path:
    from app.services.ai.local_provider import resolve_model_dir

    resolved = resolve_model_dir(str(PROMOTED_DIR))
    manifest_file = resolved / "manifest.json"
    if not manifest_file.exists():
        pytest.skip("No promoted ONNX model present in backend/models/current/")
    return resolved


@pytest.mark.model
def test_promoted_model_manifest_hash_latency_and_predictions():
    model_dir = _require_promoted_model()
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    onnx_path = model_dir / manifest["onnx_filename"]
    assert onnx_path.exists()
    actual_sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    assert actual_sha == manifest["onnx_sha256"]

    from app.services.ai.local_provider import preprocess_image_bytes

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    rng = np.random.default_rng(7)
    latencies_ms = []
    for _ in range(15):
        arr = rng.integers(0, 255, size=(640, 480, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=80)
        t0 = time.perf_counter()
        inp = preprocess_image_bytes(buf.getvalue(), manifest.get("preprocessing", {}))
        outs = sess.run(None, {input_name: inp})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert outs[0].shape == (1, len(manifest["labels"]))
        assert np.all(np.isfinite(outs[0]))

    p95_ms = float(np.percentile(latencies_ms, 95))
    assert p95_ms <= 500.0
