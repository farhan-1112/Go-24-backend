# Go-24 Vision Model Retraining Runbook

This runbook documents the safe, auditable loop for improving the local civic category classifier (`pothole`, `garbage`, `other`) using verified officer corrections without leaking holdout images or violating citizen privacy commitments.

## 1. Consent & Legal Gate

Only complaints lodged under a legally reviewed privacy policy version covering model retraining may enter a training export.

- `backend/app/services/complaint_service.py` stamps `privacy_policy_version` onto every new complaint document at submission time.
- `ml/data/export_feedback.py` defaults to `--allowed-policy-versions 1.1 1.0-approved` and **rejects draft v1.0 submissions** unless explicitly overridden after legal signoff.
- Exported records strip all citizen identity (`citizen_id`, name, email, address, phone, officer ID) and keep only public storage keys, SHA-256 / pHash fingerprints, model predictions, and officer labels.

## 2. Export Verified Officer Feedback

Run the read-only export script:

```bash
python ml/data/export_feedback.py \
  --mongo-uri "$MONGO_URI" \
  --db-name "$MONGO_DB_COMPLAINTS" \
  --out-dir ml/data/feedback
```

Verify `ml/data/feedback/export_summary.json`:
- Check `skipped_holdout_leakage` (any SHA-256 or pHash Hamming <= 6 match with `ml/data/real_world_check.json` is excluded automatically).
- Visually inspect sampled newly added feedback images and check for faces or vehicle number plates.

## 3. Rebuild Manifest & Zero-Leakage Splits

Add any curated feedback images or Mysuru `"other"` class images into `ml/data/raw/` (or curated folders configured in `ml/configs/class_mapping.yaml`), then rebuild splits:

```bash
python ml/data/build_manifest.py
python ml/data/build_splits.py
python -m pytest ml/tests/
```

Confirm `ml/reports/split_summary.json` shows `assert_zero_leakage: passed` and healthy counts across `pothole`, `garbage`, and `other`. Never train on `ml/data/real_world_check.json`.

## 4. Train, Calibrate, Evaluate & Export

Train on GPU (Colab / Kaggle via `ml/colab_train.ipynb` or `ml/train.py`) or Windows CPU (`ml/train_cpu_native.py`):

```bash
# GPU / PyTorch path (produces ONNX + manifest.json + eval report):
python ml/train.py --config ml/configs/train_config.yaml --version v0.2.0

# Or Windows-native CPU path:
python ml/train_cpu_native.py --arch multiscale_mlp --version v0.2.0
```

Inspect `ml/reports/EVAL_v0.2.0.md` before promoting:
- Test macro-F1 >= 0.90
- Recall >= 0.88 on both `pothole` and `garbage`
- Calibrated ECE <= 0.08
- Real-world check false mismatch rate <= 0.03
- Unrelated random image rejection rate >= 0.95
- CPU p95 latency <= 500 ms and RSS memory <= 500 MB
- Inspect slice metrics (night/dark, dim lighting, small vs large resolution, WhatsApp-recompressed JPEG).

## 5. Promote Model & Verify Startup

Run the gate-enforcing promoter:

```bash
python ml/promote.py --export-dir ml/exports/v0.2.0 --dest-dir backend/models/current
```

`ml/promote.py` verifies every gate, confirms the ONNX SHA-256 checksum matches `manifest.json`, and fails non-zero if any gate is unmet. Once promoted:

1. Ensure `AI_ENABLED=true` and `AI_PROVIDER=local` in `backend/.env`.
2. Restart the FastAPI service and verify `/readyz` returns `"provider": "local"`, `"model_loaded": true`, and `"model_version": "v0.2.0"`.
3. Update `MODEL_CARD.md` with the new model's metrics, dataset hash, and known slice limitations.

## 6. Monitoring & Instant Rollback

Track live prediction health and officer agreement with:

```bash
python ml/monitor_report.py --days 30 --out ml/reports/monitoring_latest.md
```

If officer disagreement rises or latency degrades:
- **Degrade safely without blocking submissions:** set `AI_PROVIDER=off` (complaints still succeed with AI status `skipped`).
- **Restore previous ONNX model:** copy the backed-up prior `models/<prev>` into `backend/models/current` and restart.
- **Emergency fallback to external vision API:** set `AI_PROVIDER=gemini` with `GEMINI_API_KEY` set (remember to re-verify privacy disclosure on `/privacy`).
