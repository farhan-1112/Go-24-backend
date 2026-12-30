# Go-24 ML Pipeline (`ml/`)

Offline training, calibration, evaluation, ONNX export, promotion gating, feedback export, and monitoring tools for Go-24's local civic photo category classifier (`pothole`, `garbage`, `other`).

## Structure

- `configs/class_mapping.yaml` — Canonical label mapping (`pothole` + `broken road` + `road crack` -> `pothole`, `garbage dump` -> `garbage`, negatives -> `other`), severity kept `pending`.
- `configs/train_config.yaml` — Seed, preprocessing contract (`256px` short-side resize, `224x224` center crop, ImageNet mean/std), calibration & promotion gate targets.
- `data/build_manifest.py` — Scans raw dataset folders, decodes/validates images via Pillow, computes SHA-256 + 64-bit pHash, filters `< 400px` short side.
- `data/build_splits.py` — Deduplicates exact SHA-256 matches, clusters near-duplicates (`phash <= 6`), produces leakage-free `StratifiedGroupKFold` `train`/`val`/`test` splits, and verifies zero split leakage.
- `data/augmentations.py` — Deterministic training augmentations including WhatsApp-style JPEG recompression simulation (`<= 1600px` resize + JPEG quality `50-85`).
- `data/export_feedback.py` — Exports anonymized officer AI feedback (`go24_complaints.ai_feedback`), strictly filtered by approved `privacy_policy_version` and isolated from `real_world_check.json`.
- `train.py` & `colab_train.ipynb` — PyTorch / torchvision training pipeline (MobileNetV3 / EfficientNet-B0 / Frozen Embedding + LogisticRegression) for Linux/Colab/Kaggle GPU + CPU.
- `train_cpu_native.py` — Pure NumPy + SciPy + scikit-learn + `onnx_builder.py` Windows-native CPU trainer & ONNX exporter (bypasses Windows Smart App Control blocks on unsigned native DLLs).
- `evaluate.py` — Standalone ONNX evaluation, temperature calibration verification, slice metrics, and Grad-CAM error visualization.
- `promote.py` — Strict gate verifier (`test_macro_f1 >= 0.90`, `recall >= 0.88`, `ECE <= 0.08`, `real_world_false_mismatch <= 0.03`, `unrelated >= 0.95`, `p95 <= 500ms`, `RSS <= 500MB`). Refuses non-zero exit if any gate fails.
- `monitor_report.py` — Read-only production telemetry summary (predicted classes, confidence histogram, mismatch flag rate, skips/failures, officer agreement).
- `reports/` — Audit report (`dataset_audit.md`), training plan (`PLAN.md`), and evaluation markdown reports (`EVAL_*.md`).

## Setup & Common Commands

```bash
# Install offline ML dependencies (never installed in backend production image)
pip install -r ml/requirements-train.txt

# 1. Build manifest & clean zero-leakage splits
python ml/data/build_manifest.py
python ml/data/build_splits.py

# 2. Train & evaluate candidate on CPU (or use ml/colab_train.ipynb on Colab T4 GPU)
python ml/train_cpu_native.py --arch multiscale_mlp --aug-copies 2

# 3. Verify promotion gates (exits non-zero cleanly unless ALL gates pass)
python ml/promote.py --export-dir ml/exports/v0.1.0-multiscale_mlp

# 4. Run ML unit tests (skipping @pytest.mark.model unless backend/models/current exists)
python -m pytest -c ml/pytest.ini ml/tests -m "not model" -v

# 5. Live telemetry report (read-only)
python ml/monitor_report.py --days 30 --out ml/reports/monitoring_latest.md
```

Note: Datasets (`Go-24 dataset/`, `ml/data/`), contact sheets (`ml/contact_sheets/`), exports (`ml/exports/`), and promoted model weights (`backend/models/`) are strictly git-ignored and must never be committed.
