# Go-24 Self-Learning Officer AI Vision Triage — Model Audit & Failure Analysis

**Generated:** 2026-12-30  
**Companion Evidence:** [MODEL_FAILURE_ROOT_CAUSE_REPORT.md](file:///c:/Users/Farhan%20Pasha/OneDrive/Documents/mini%20project/MODEL_FAILURE_ROOT_CAUSE_REPORT.md) · [FINAL_V05_COMPARISON_REPORT.md](file:///c:/Users/Farhan%20Pasha/OneDrive/Documents/mini%20project/Go24_Model_Improvement/09_DOCUMENTATION/FINAL_V05_COMPARISON_REPORT.md)

---

## 1. Existing Architecture Inspected

- **Active production model (`AI_PROVIDER=ensemble`):** `backend/models/ai_services/civic_issue_model.joblib` (`28.49 MB`), soft-voting ensemble of `RBF SVM + PCA(128)`, `MLP(256,128)`, `ExtraTrees(300)`, and `HistGradientBoosting` over 821 handcrafted OpenCV features (`civic_features.py`).
- **Standby ONNX model (`AI_PROVIDER=local`):** `backend/models/v0.3.0-mobilenetv2_logreg/model.onnx` (`8.46 MB`), MobileNetV2-12 backbone + calibrated Logistic Regression (`pothole`, `garbage`, `other`).
- **New `v0.5.0` ONNX candidates (`AI_PROVIDER=v05` optional):** `ml/exports/v0.5.0-go24-flat4-mlp` (`92.89%` acc, `93.02%` garbage recall, `0.0127` ECE) and `ml/exports/v0.5.0-go24-multilabel-dualhead` (`8.47 MB`, `52.4 ms` avg CPU latency, dual-issue support).
- **Existing feedback path:** `POST /api/v1/officer/complaints/{tracking_id}/ai-feedback` wrote a single mutable record per `(tracking_id, officer_id)` to `ai_feedback`, with only `is_correct`, `corrected_category` (`pothole|garbage|other`), and `corrected_severity` (`low|medium|high`) — no conflict detection, no duplicate audit trail, no approval lifecycle, no retraining scheduler, no model registry, and no monitoring dashboard.

---

## 2. Verified Root Causes of Garbage-vs-Road & Severity Errors

| # | Root Cause | Verified Evidence |
|---|---|---|
| 1 | **`sklearn 1.9.1 → 1.8.0` mismatch** | `628` unpickle warnings; `civic_issue_model.joblib` dropped from `67.92%` to **`55.0%` (`132/240`)** on its own legacy validation set (`broken road`: `28.2%`, `pothole`: `41.0%`). |
| 2 | **No negative/clean class** | **`214/214` (`100%`)** clean roads falsely flagged as civic issues (`164` as `waterlogging (high)`). |
| 3 | **Catastrophic garbage recall** | Active joblib predicted **`2/43` (`4.65%`)** garbage test images correctly (`16` as `pothole`, `25` as `waterlogging`/`open manhole`). |
| 4 | **Hard-coded severity dict** | `ISSUE_SEVERITY_TO_GO24` forces every `pothole`/`broken road`/`waterlogging` → **`high`** and `garbage dump` → **`medium`**, never estimating physical severity from the image. |
| 5 | **Top-1 vs summed-coarse mismatch** | On **`11/43` (`25.6%`)** garbage test photos, the primary label contradicted `top_predictions`. |
| 6 | **Session bias & low-light garbage starvation** | Two daytime EXIF sessions (`SESS_00022`: 305, `SESS_00019`: 291) formed `88.7%` of `Go24_Professional_Dataset` garbage, starving nighttime/blurry/flash examples (`IMG (25)`, `(30)`, `(34)`). |
| 7 | **Missing closed-loop governance** | `ai_feedback` had no `pending`/`approved`/`conflicting`/`rejected`/`used_for_training` lifecycle, no officer conflict detection, no active learning prioritization, no controlled retraining, and no model registry with promotion gates or rollback. |

---

## 3. Solution Implemented in This Upgrade

1. **Structured `officer_ai_feedback` collection** (append-only audit history, preserving original AI predictions untouched, backward-compatible with `ai_feedback`).
2. **Feedback quality & trust engine** (`duplicate_feedback`, multi-officer `conflicting` detection, label taxonomy check, explicit correction priority over confirmations, `pending` → `approved` / `rejected` / `conflicting` → `used_for_training`).
3. **Active learning prioritizer** (scores low-confidence, garbage-vs-road margin ambiguity, uncertain severity, and repeated overrides).
4. **Controlled dataset builder & retraining scheduler** (reads ONLY `approved` unused records, deduplicates, versions `ds-v*`, runs asynchronously without blocking API requests, never trains the same record twice).
5. **Model registry with strict promotion gates & one-step rollback** (`ai_model_registry` + `ai_training_jobs`, refuses worse candidates, preserves rollback history).
6. **Admin Self-Learning Monitoring Dashboard (`/admin/ai-learning`)** + upgraded Officer structured feedback box (`AiTriageFeedbackBox.jsx`).
