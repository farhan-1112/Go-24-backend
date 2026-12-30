# Go-24 `v0.6.0` ML Model Debugging, Fixing, Retraining & Accuracy Optimisation Report

**Generated:** 2026-12-30  
**Candidate / Active Model Version:** `v0.6.0-go24-road-defect-suite` (`mobilenetv2_mlp_384_a0.1`)  
**Export Location:** `backend/ai/ml/exports/v0.6.0-go24-road-defect-suite/`  
**Legacy Model Preserved (Rollback Safe):** `backend/models/ai_services/civic_issue_model.joblib`  
**Rollback Command:** Change `AI_PROVIDER=v06` back to `AI_PROVIDER=ensemble` (or `local` / `v05`) in `backend/.env` and restart the backend.

---

## 1. Root-Cause Analysis (Active Production `civic_issue_model.joblib`)

1. **False positives on normal roads (`Problem 1`):**  
   `civic_issue_model.joblib` was trained on **6 defect classes only** (`pothole`, `broken road`, `road crack`, `garbage dump`, `open manhole`, `waterlogging`) with **zero normal/clean road images**. Soft voting forces probabilities to sum to `1.0` over defect classes only, causing **0/214 (0.00%)** normal roads to be predicted as `no_road_defect`.
2. **Small potholes predicted `HIGH` / `LOW` almost never predicted (`Problems 2 & 3`):**  
   `backend/app/services/ai/civic_ensemble_provider.py` literally hard-coded severity via `ISSUE_SEVERITY_TO_GO24`:
   - `open manhole`, `waterlogging`, `broken road`, `pothole` → **`high`** (every pothole, regardless of size!)
   - `garbage dump`, `road crack` → **`medium`**
   - `other` → **`low`** (the *only* path that ever returned `low`)
3. **Dataset severity label shortage:**  
   `Go24_Professional_Dataset/05_REPORTS/severity_distribution.csv` contains **0 human-verified `LOW`/`MEDIUM`/`HIGH` severity labels** (only 2 `UNVERIFIED_AI` `SMALL` potholes exist). Training a supervised black-box severity CNN on 2 unverified labels would be invalid.
4. **Uncalibrated confidence & sklearn version drift (`Problem 4`):**  
   `civic_issue_model.joblib` was pickled under `sklearn 1.9.1` and executed under `sklearn 1.8.0` (12 startup `InconsistentVersionWarning`s, accuracy drop on internal benchmark), with no temperature scaling or separate defect-presence confidence.

---

## 2. Dataset Audit & Zero-Leakage Splits

Full manifest: `backend/ai/ml/exports/v0.6.0-go24-road-defect-suite/dataset_audit.json`  
- **SHA-256 deduplication across ALL splits:** `zero_sha256_leakage = true`  
- **Duplicates dropped:** `12` | **Missing files:** `0`

| Split | Total | `no_road_defect` | `pothole` | `road_crack` | `road_surface_damage` | `garbage` | `other_unsupported` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Train** *(before aug)* | 2,986 | 1,000 | 741 | 145 | 128 | 751 | 221 |
| **Validation** | 483 | 214 | 130 | 31 | 27 | 33 | 48 |
| **Test** *(untouched)* | 508 | 214 | 145 | 31 | 27 | 43 | 48 |

*Train-only augmentation:* `road_crack` (+2x), `road_surface_damage` (+2x), `garbage` (+1x), `pothole` (+1x) using realistic phone crop/flip/brightness/contrast/blur → `X_tr = (5024, 1280)`. Validation and test splits are **never** augmented.

---

## 3. Architecture, Training Configuration & Candidate Comparison

- **Training Script:** [train_v06_road_defect_suite.py](file:///c:/Users/Farhan%20Pasha/OneDrive/Documents/mini%20project/backend/ai/ml/train_v06_road_defect_suite.py)
- **Backbone:** `onnxmodelzoo/mobilenetv2-12.onnx` (Apache-2.0, frozen 1280-dim feature extractor)
- **Exact train/inference parity:** EXIF transpose → backend JPEG resize/re-encode (`1600px`, `q=80`) → short-side `256` → center crop `224` → ImageNet mean/std normalization
- **Exported ONNX:** `10.83 MB`, SHA-256 `9c21e3bb3c2b0fc6f7f3ff2342602c106a2ca059131908740484c7275ce0afa6`, exact tensor parity max diff **`2.86e-06`**, CPU latency **`11.94 ms` avg / `14.85 ms` p95** (15.8× faster than legacy ensemble `188.34 ms`)

| Model (508 untouched test images) | Accuracy | Macro-F1 | Normal-Road Spec | Defect Recall | ROC-AUC | ECE (cal) |
|---|---:|---:|---:|---:|---:|---:|
| **Active Legacy `civic_issue_model.joblib`** | **24.21%** | **0.2533** | **0.00% (`0/214` `no_road_defect`)** | — | — | uncalibrated |
| `logreg_C0.1` | 86.42% | 0.7648 | 97.20% | 90.64% | 0.9858 | 0.0155 |
| `logreg_C0.3` | 86.61% | 0.7628 | 98.13% | 86.70% | 0.9843 | 0.0227 |
| `logreg_C1.0` | 86.61% | 0.7667 | 97.66% | 86.70% | 0.9817 | 0.0461 |
| `mlp_128_a0.05` | 88.39% | 0.7803 | 97.66% | 95.57% | 0.9908 | 0.0153 |
| `mlp_256_a0.05` | 87.20% | 0.7765 | 98.60% | 91.13% | 0.9825 | 0.0187 |
| `mlp_256_a0.2` | 88.19% | 0.7951 | 97.66% | 94.09% | 0.9900 | 0.0201 |
| **`mlp_384_a0.1` *(selected on val Macro-F1=0.7857)*** | **87.99%** | **0.7821** | **97.20% (`6/214` FPs)** | **96.06% (`195/203`)** | **0.9911** | **0.0338** |

---

## 4. Per-Class Metrics & Confusion Matrix (`v0.6.0 mlp_384_a0.1`, Test `n=508`)

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `no_road_defect` | **0.9668** | **0.9533** | **0.9600** | 214 |
| `pothole` | **0.8782** | **0.9448** | **0.9103** | 145 |
| `road_crack` | 0.7143 | 0.6452 | 0.6780 | 31 |
| `road_surface_damage` | 0.5185 | 0.5185 | 0.5185 | 27 |
| `garbage` | **0.8095** | **0.7907** | **0.8000** | 43 |
| `other_unsupported` | **0.8636** | **0.7917** | **0.8261** | 48 |
| **Weighted Avg** | — | — | **0.8789** | 508 |
| **Macro Avg** | — | — | **0.7821** | 508 |

**Confusion Matrix (rows=true, cols=pred; order: `no_road_defect`, `pothole`, `road_crack`, `road_surface_damage`, `garbage`, `other_unsupported`):**
```
[[204,   2,   0,   2,   1,   5],   # no_road_defect
 [  1, 137,   0,   1,   5,   1],   # pothole
 [  0,   3,  20,   8,   0,   0],   # road_crack
 [  0,   6,   7,  14,   0,   0],   # road_surface_damage
 [  1,   6,   0,   2,  34,   0],   # garbage
 [  5,   2,   1,   0,   2,  38]]   # other_unsupported
```

**Stage 1 Road Defect Presence Detection (`threshold=0.47`, tuned on validation for ≥95% specificity):**
- **ROC-AUC:** `0.9911` | **PR-AUC:** `0.9899`
- **Normal-Road Specificity:** `97.20%` | **False Positive Rate:** `2.80%` (`6/214`)
- **Defect Precision:** `95.59%` | **Defect Recall:** `96.06%` (`195/203`) | **FNR:** `3.94%`

---

## 5. Confidence Calibration (Temperature Scaling, `T = 1.5454`)

- **ECE:** `0.0563` (raw) → **`0.0338`** (calibrated)
- **Brier Score:** `0.1888` (raw) → **`0.1771`** (calibrated)
- High-confidence bin `[0.90, 1.00]` (`n=344`): avg confidence **`97.52%`**, actual accuracy **`98.55%`**.
- API exposes **separate** scores: `defect_presence_confidence`, `category_confidence`, `severity_confidence` (`null` while heuristic), and `uncertainty_status` (`CONFIDENT` / `BORDERLINE` / `LOW_QUALITY_IMAGE`).

---

## 6. Severity Classification (Honest Heuristic Policy)

Because **0 human-verified `LOW`/`MEDIUM`/`HIGH` severity labels** exist on disk:
- Removed hard-coded `pothole -> HIGH` and `road crack -> MEDIUM` bias from the active path.
- Implemented `estimate_relative_damage_severity()` in [go24_v06_provider.py](file:///c:/Users/Farhan%20Pasha/OneDrive/Documents/mini%20project/backend/app/services/ai/go24_v06_provider.py) using **validation-set tertiles** (`p33 / p67`, NO asphalt-grain edge inflation, NO fake centimetre claims):
  - **Pothole** (`relative_defect_area_pct`, `n=60` val): `< 3.80%` → `LOW`, `3.80–6.75%` → `MEDIUM`, `≥ 6.75%` → `HIGH`.
  - **Road Crack** (`crack_density_pct`, `n=50` val): `< 1.48%` → `LOW`, `1.48–3.09%` → `MEDIUM`, `≥ 3.09%` → `HIGH`.
  - **Road Surface Damage** (`surface_roughness_pct`): `< 6%` → `LOW`, `6–15%` → `MEDIUM`, `≥ 15%` → `HIGH`.
  - **Garbage / Blurry / Dark:** returns `pending` (`UNCERTAIN`) — officer sets severity.
- Every response clearly tags `severity_source = "visual_relative_area_heuristic_pending_verified_labels"` and `severity_confidence = null`.

---

## 7. Mandatory 13-Case Real-World Test Comparison

Script: [test_v06_13_cases.py](file:///c:/Users/Farhan%20Pasha/OneDrive/Documents/mini%20project/backend/ai/ml/test_v06_13_cases.py) | JSON: `backend/ai/ml/exports/v0.6.0-go24-road-defect-suite/mandatory_13_case_results.json`

| Case | Expected | Legacy Ensemble | `v0.6.0` (Active) |
|---|---|---|---|
| `1_normal_road` | `NO_ROAD_DEFECT` | `open manhole / high (40%)` | **`NO_ROAD_DEFECT / pending (94%)`** |
| `2_clean_asphalt` | `NO_ROAD_DEFECT` | `open manhole / high (39%)` | **`NO_ROAD_DEFECT / pending (98%)`** |
| `3_road_with_shadows` | `NO_ROAD_DEFECT` | `open manhole / high (43%)` | **`NO_ROAD_DEFECT / pending (71%)`** |
| `4_road_with_markings` | `NO_ROAD_DEFECT` | `waterlogging / high (82%)` | **`NO_ROAD_DEFECT / pending (98%)`** |
| `5_repaired_normal_road` | `NO_ROAD_DEFECT` | `waterlogging / high (81%)` | **`NO_ROAD_DEFECT / pending (83%)`** |
| `6_small_pothole` | `POTHOLE / low` | `road crack / medium (80%)` | **`POTHOLE / low (94%)`** |
| `7_medium_pothole` | `POTHOLE / medium` | `waterlogging / high (38%)` | **`POTHOLE / medium (99%)`** |
| `8_large_pothole` | `POTHOLE / high` | `pothole / high (60%)` | **`POTHOLE / high (74%)`** |
| `9_minor_road_crack` | `ROAD_CRACK / low` | `road crack / medium (48%)` | **`ROAD_CRACK / low (99%)`** |
| `10_moderate_road_crack` | `ROAD_CRACK / medium` | `road crack / medium (63%)` | **`ROAD_CRACK / medium (98%)`** |
| `11_extensive_road_crack` | `ROAD_CRACK / high` | `pothole / pending (31%)` | **`ROAD_CRACK / high (99%)`** |
| `12_unrelated_photo` | `NO_ROAD_ISSUE` | `waterlogging / high (74%)` | **`NO_ROAD_DEFECT / other_unsupported (96%)`** |
| `13_blurry_photo` | `UNCERTAIN` | `open manhole / pending (44%)` | **`UNCERTAIN / pending (58%)`** |

*Honesty note:* Pothole and crack test cases `6–11` were ordered by relative defect area from real validation/test images because no human-verified `LOW`/`MEDIUM`/`HIGH` labels exist on disk. Officer feedback via the Self-Learning AI workflow should be collected to replace the heuristic with a verified supervised severity head.

---

## 8. Integration, Commands & Rollback

- **Integrated files:**
  - [go24_v06_provider.py](file:///c:/Users/Farhan%20Pasha/OneDrive/Documents/mini%20project/backend/app/services/ai/go24_v06_provider.py)
  - [base.py](file:///c:/Users/Farhan%20Pasha/OneDrive/Documents/mini%20project/backend/app/services/ai/base.py)
  - [factory.py](file:///c:/Users/Farhan%20Pasha/OneDrive/Documents/mini%20project/backend/app/services/ai/factory.py)
  - [complaints.py](file:///c:/Users/Farhan%20Pasha/OneDrive/Documents/mini%20project/backend/app/routers/complaints.py)
  - [ai_pipeline_service.py](file:///c:/Users/Farhan%20Pasha/OneDrive/Documents/mini%20project/backend/app/services/ai_pipeline_service.py)
  - [NewComplaintPage.jsx](file:///c:/Users/Farhan%20Pasha/OneDrive/Documents/mini%20project/frontend/src/features/citizen/pages/NewComplaintPage.jsx)
  - `backend/.env` switched to `AI_PROVIDER=v06` (legacy `backend/models/` preserved untouched).
- **Retrain / evaluate / test commands:**
  - `python -u backend/ai/ml/train_v06_road_defect_suite.py` (uses cached `features_cache.npz` for fast re-runs)
  - `python backend/ai/ml/test_v06_13_cases.py`
- **Rollback:** Set `AI_PROVIDER=ensemble` (or `local` / `v05`) in `backend/.env` and restart uvicorn.

## 9. Honest Limitations & Next Data Needs
1. **`road_surface_damage` (F1=0.5185)** and **`road_crack` (F1=0.6780)** have small training sets (`128` and `145` unique images) and overlap visually in the legacy dataset; collect more Mysuru crack & broken-road photos to push both above `0.80`.
2. **`open manhole` & `waterlogging`** are not yet in `v0.6.0` (insufficient clean-split data in `Go24_Professional_Dataset`).
3. **Human-verified severity labels (`SMALL`/`MEDIUM`/`LARGE`/`SEVERE`)** are required before replacing the transparent heuristic severity estimator with a supervised severity model.
