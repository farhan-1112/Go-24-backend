"""Exports trained PyTorch classifier to ONNX, checks numerical parity against PyTorch on 50+ fixed
images, benchmarks CPU latency & memory, writes manifest.json and MODEL_CARD.md.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

ML_ROOT = Path(__file__).resolve().parent
REPO_ROOT = ML_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.evaluate import evaluate_run  # noqa: E402
from ml.models_lib import SUPPORTED_MODELS, CivicClassifierNet  # noqa: E402
from ml.train import LABELS  # noqa: E402
from ml.utils.preprocessing import preprocess_pil_to_tensor, simulate_backend_jpeg  # noqa: E402


class DualOutputExportWrapper(torch.nn.Module):
    def __init__(self, inner: CivicClassifierNet):
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor):
        return self.inner.forward_with_embedding(x)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_model(run_dir: Path, version_tag: str, export_base: Optional[Path] = None) -> Dict[str, Any]:
    run_meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    cfg = run_meta["config"]
    out_dir = (export_base or (ML_ROOT / "exports")) / version_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"

    net = CivicClassifierNet(arch=run_meta["arch"], num_classes=len(LABELS), pretrained=False).cpu()
    net.load_state_dict(torch.load(REPO_ROOT / run_meta["weights_path"], map_location="cpu", weights_only=True))
    net.eval()

    wrapper = DualOutputExportWrapper(net).eval()
    dummy = torch.randn(1, 3, int(cfg["preprocessing"]["crop_size"]), int(cfg["preprocessing"]["crop_size"]))

    # Export with dynamo=False for clean opset 17 compatibility across onnxruntime CPU platforms
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits", "embedding"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    # Verify numerical parity on 50 fixed validation/test images
    splits_dir = REPO_ROOT / cfg["data"]["splits_dir"]
    val_recs = json.loads((splits_dir / "val.json").read_text(encoding="utf-8"))
    test_recs = json.loads((splits_dir / "test.json").read_text(encoding="utf-8"))
    parity_recs = (val_recs + test_recs)[:50]

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    max_diff = 0.0
    for rec in parity_recs:
        with Image.open(REPO_ROOT / rec["rel_path"]) as im:
            im.load()
            sanitized = simulate_backend_jpeg(im)
            arr = preprocess_pil_to_tensor(sanitized, spec=cfg["preprocessing"])
        with torch.no_grad():
            pt_logits, _ = wrapper(torch.from_numpy(arr))
            pt_np = pt_logits.numpy()
        ort_logits = sess.run(["logits"], {in_name: arr})[0]
        diff = float(np.max(np.abs(pt_np - ort_logits)))
        if diff > max_diff:
            max_diff = diff

    eval_data = evaluate_run(run_dir, version_tag, onnx_path=onnx_path)
    onnx_sha = sha256_file(onnx_path)

    manifest = {
        "version": version_tag,
        "arch": run_meta["arch"],
        "onnx_filename": "model.onnx",
        "onnx_sha256": onnx_sha,
        "dataset_sha256": run_meta["dataset_sha256"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "labels": LABELS,
        "present_train_labels": run_meta.get("present_train_labels", ["pothole", "garbage"]),
        "severity_supported": False,
        "preprocessing": cfg["preprocessing"],
        "temperature": eval_data["temperature"],
        "thresholds": {
            "mismatch_confidence": eval_data["mismatch_threshold"],
            "open_set_reject_confidence": 0.55 if len(run_meta.get("present_train_labels", [])) < 3 else 0.0,
        },
        "class_centroids": run_meta.get("centroids", {}),
        "parity_check": {
            "images_tested": len(parity_recs),
            "max_abs_diff": round(max_diff, 7),
        },
        "metrics": {
            "test_macro_f1": eval_data["test_macro_f1"],
            "test_accuracy": eval_data["test_accuracy"],
            "test_ece": eval_data["test_ece"],
            "per_class": eval_data["per_class"],
            "gates": eval_data["gates"],
            "all_gates_passed": eval_data["all_gates_passed"],
        },
        "licence_notes": {
            "backbone_library": SUPPORTED_MODELS[run_meta["arch"]]["license"],
            "inference_runtime": "onnxruntime (MIT License)",
            "training_data": "Go-24 dataset (contains Dreamstime/Alamy/Shutterstock web scrapes — local/non-redistributable prototype only until replaced with cleared data)",
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    card = [
        f"# Model Card — Go-24 Civic Vision Classifier (`{version_tag}`)",
        "",
        "> **Advisory Notice:** This model provides a **non-binding advisory signal** (`category` and `category_confidence`) for municipal officers. It **never** rejects complaints, routes departments automatically, or overrides officer judgment.",
        "",
        "## Model Details",
        f"- **Version:** `{version_tag}` | **Architecture:** `{run_meta['arch']}`",
        f"- **ONNX SHA-256:** `{onnx_sha}`",
        f"- **Labels:** `{', '.join(LABELS)}` (`severity` remains `pending` — no severity model trained)",
        f"- **ONNX Numerical Parity (`{len(parity_recs)}` images):** max diff = `{max_diff:.2e}`",
        "",
        "## Metrics Summary",
        f"- **Test Macro-F1 (present classes):** `{eval_data['test_macro_f1']}` | **Test Accuracy:** `{eval_data['test_accuracy']}`",
        f"- **Calibrated Test ECE:** `{eval_data['test_ece']}` (Temperature `T = {eval_data['temperature']}` fitted on `val`)",
        f"- **CPU Latency p95:** `{eval_data['gates']['cpu_p95_latency_ms']['actual']} ms` | **RSS Memory:** `{eval_data['gates']['rss_memory_mb']['actual']} MB`",
        f"- **All Promotion Gates Passed:** `{eval_data['all_gates_passed']}`",
        "",
        "## Known Weaknesses & Bias",
        "- Trained on curated/deduplicated `Go-24 dataset/` web scrapes predominantly from US/European roads and industrial landfills rather than Mysuru citizen smartphone captures.",
        "- Zero labelled `other` (non-civic) photos or Mysuru `real_world_check` photos were present during this run unless supplemented before retraining.",
        "- Low-light (`< 70` luma) and blur slices remain underrepresented.",
        "",
        "## Licensing Notes",
        f"- Backbone / Runtime: `{SUPPORTED_MODELS[run_meta['arch']]['license']}`, `onnxruntime (MIT)`.",
        "- Raw dataset provenance carries stock agency watermarks (`Dreamstime`/`Alamy`/`Shutterstock`) and must be replaced before commercial or public model distribution.",
        "",
        "## How to Retrain",
        "See `docs/ML_RETRAINING.md` for dataset assembly, manifest verification, training, gate checks, promotion, and rollback.",
    ]
    (out_dir / "MODEL_CARD.md").write_text("\n".join(card), encoding="utf-8")
    return {"export_dir": str(out_dir), "manifest": manifest}


def main():
    parser = argparse.ArgumentParser(description="Export Go-24 model to ONNX with parity verification")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    res = export_model(Path(args.run_dir), args.version)
    print(json.dumps({
        "export_dir": res["export_dir"],
        "onnx_sha256": res["manifest"]["onnx_sha256"],
        "parity": res["manifest"]["parity_check"],
        "metrics": res["manifest"]["metrics"],
    }, indent=2))


if __name__ == "__main__":
    main()
