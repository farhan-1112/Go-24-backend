# Go-24 Model Failure Root Cause Report

**Generated:** 2026-12-29  
**Evidence JSON:** [root_cause_reproduction.json](file:///c:/Users/Farhan%20Pasha/OneDrive/Documents/mini%20project/Go24_Model_Improvement/05_MODEL_EVALUATION/root_cause_reproduction.json)  
**Reproduction Script:** [reproduce_root_cause.py](file:///c:/Users/Farhan%20Pasha/OneDrive/Documents/mini%20project/Go24_Model_Improvement/01_DATASET_AUDIT/reproduce_root_cause.py)

---

## Executive Summary

We reproduced the exact garbage-to-road failure on the live production model (`AI_PROVIDER=ensemble`, `civic_issue_model.joblib`) and identified **6 verified, evidence-backed root causes**. Every claim below is backed by direct execution and visual inspection.

---

## Root Cause #1 — `scikit-learn` Serialization Mismatch (`1.9.1` → `1.8.0`)

- **Failure description:** The active `backend/models/ai_services/civic_issue_model.joblib` was pickled under `scikit-learn 1.9.1` and is loaded at runtime under `scikit-learn 1.8.0`, emitting **628 `InconsistentVersionWarning` warnings**.
- **Evidence:** On its **own** legacy validation split (`AI-SERVICES/dataset/validation/`, 240 images), reported accuracy in `metrics.json` was **`67.92%`**, but live runtime accuracy collapsed to **`55.0%` (`132/240`)**:
  - `broken road`: `11/39` (`28.2%`, vs `51.3%` in `metrics.json`)
  - `pothole`: `16/39` (`41.0%`, vs `71.8%` in `metrics.json`)
  - `open manhole`: `21/37` (`56.8%`, vs `78.4%` in `metrics.json`)
  - `road crack`: `24/45` (`53.3%`, vs `62.2%` in `metrics.json`)
  - `waterlogging`: `29/40` (`72.5%`)
  - `garbage dump`: `31/40` (`77.5%`)
- **Affected component:** `backend/models/ai_services/civic_issue_model.joblib`, `CivicEnsembleProvider`.
- **Reproduction:** `python Go24_Model_Improvement/01_DATASET_AUDIT/reproduce_root_cause.py` (`[CHECK 1]`).
- **Fix:** Replace pickle/joblib production runtime with version-independent **ONNX Runtime** (`MobileNetV2-12` backbone + grafted head) verified by SHA-256 and determinism tests (`det_diff = 0.0`).

---

## Root Cause #2 — Zero Clean-Road / Negative Class in Active Ensemble (`100%` False Positive Rate!)

- **Failure description:** `civic_issue_model.joblib` contains ONLY 6 positive civic classes (`broken road`, `garbage dump`, `open manhole`, `pothole`, `road crack`, `waterlogging`). It has **no** `NO_CIVIC_ISSUE` / `clean_scene` or `other` class.
- **Evidence:** On **214 completely clean road/street images** (`clean_scene` in held-out test set), `civic_issue_model.joblib` flagged **214/214 (`100.0%`)** as civic issues:
  - `waterlogging (high)`: **`164/214` (`76.6%`)**
  - `broken road (high)`: **`21/214` (`9.8%`)**
  - `garbage dump (medium)`: **`13/214` (`6.1%`)**
  - `open manhole (high)`: **`11/214` (`5.1%`)**
  - `road crack (medium)`: **`5/214` (`2.3%`)**
- **Affected component:** `CivicEnsembleProvider` + `AI-SERVICES/scripts/train_model.py`.
- **Fix:** Explicitly include `clean_scene` (`no_pothole` / `no_garbage`) and `other` (`ml/data/other/`) classes AND independent binary presence heads (`POTHOLE_PRESENT` vs `NO_POTHOLE`, `GARBAGE_PRESENT` vs `NO_GARBAGE`).

---

## Root Cause #3 — Catastrophic Garbage Collapse on Real Out-of-Domain Photos (`2/43 = 4.7%` Recall)

- **Failure description:** When given 43 held-out out-of-session garbage photographs (`unified_4class_test.csv`), the active `civic_issue_model.joblib` correctly predicted `garbage` on **only `2/43` (`4.7%`)**:
  - Misclassified as `other` (`waterlogging` / `open manhole`): **`25/43` (`58.1%`)**
  - Misclassified as `pothole` (road issue): **`16/43` (`37.2%`)**
  - Correct `garbage`: **`2/43` (`4.7%`)**
- **Evidence:** Direct execution in `reproduce_root_cause.py` (`[CHECK 3]`).
- **Root cause:** 821-dim handcrafted OpenCV features (576 HOG + 140 HSV + 60 Lab + 42 edge/texture) encode global road/asphalt textures and darkness ratios rather than semantic waste objects.
- **Fix:** Use pretrained `MobileNetV2-12` semantic CNN embeddings + **independent binary `GARBAGE_PRESENT` head** + merged diverse garbage training examples (legacy `AI-SERVICES` web-sourced garbage + `Go24_Professional_Dataset` + lighting/blur augmentations).

---

## Root Cause #4 — Hard-Coded Severity Lookup Table (NOT Visual Severity!)

- **Failure description:** Small garbage on a road is frequently assigned `HIGH` severity even though no model estimates severity.
- **Evidence:** `backend/app/services/ai/civic_ensemble_provider.py` lines 47–55 hard-codes:
  - `open manhole`, `waterlogging`, `broken road`, `pothole` → **ALWAYS `"high"`**
  - `garbage dump`, `road crack` → **ALWAYS `"medium"`**
  - `other` → **ALWAYS `"low"`**
- **Affected component:** `CivicEnsembleProvider.analyse()`.
- **Fix:** Decouple severity completely from category! Never force `pothole`/`garbage` to `high`/`medium` from a category dict. Return `UNCERTAIN` (`pending`) with a separate `severity_confidence=None` and plain explanation until human-verified severity training labels exist.

---

## Root Cause #5 — Top-1 Fine Class vs. Summed Coarse Probability Disagreement

- **Failure description:** `CivicEnsembleProvider` picks `category` from the single highest fine class (`top = ranked[0]`), while `top_predictions` sums fine probabilities by coarse group (`pothole` sums `pothole + broken road + road crack`; `other` sums `open manhole + waterlogging`).
- **Evidence:** On **`11/43` (`25.6%`)** garbage test photos, `coarse_top1 != coarse_summed` — the card's primary label disagreed with its own top coarse probability!
- **Affected component:** `CivicEnsembleProvider.analyse()`.
- **Fix:** Use consistent, calibrated probabilities for primary issue classification (`v0.5.0` hierarchical / multi-label dual-head ONNX architecture) so primary label, displayed probabilities, and department routing always agree.

---

## Root Cause #6 — Training Session Bias & Nighttime/Blur Garbage Errors (Even in `v0.4.0`!)

- **Failure description:** Our provisional `v0.4.0` flat 4-class MobileNetV2+MLP model reduced garbage errors drastically (`41/43` → `8/43`, `5/43` misclassified as `pothole`), but still misclassified 8 genuine nighttime/blurry garbage photos:
  - `GO24_004395` (`IMG (25).jpg`): visually inspected — **motion-blurred nighttime roadside litter & white bag** — predicted `pothole` (`0.9513`).
  - `GO24_004452` (`IMG (30).jpg`): visually inspected — **nighttime flash photo of red sack + white plastic + trash beside wall** — predicted `pothole` (`0.9029`).
  - `GO24_004496` (`IMG (34).jpg`): visually inspected — **nighttime flash photo of black garbage bag + cardboard + wrappers before painted mural** — predicted `clean_scene` (`0.8781`).
  - Also: `GO24_004373` (`pothole` `0.8018`), `GO24_004463` (`pothole` `0.6208`), `GO24_004485` (`clean_scene` `0.5359`), `GO24_004750` (`pothole` `0.4946`), `GO24_004915` (`other` `0.5519`).
- **Root cause:** **Two daytime EXIF sessions (`SESS_00022`: 305 imgs, `SESS_00019`: 291 imgs)** account for **`88.7%` (`596/672`)** of `Go24_Professional_Dataset` training garbage, starving the model of nighttime/flash/blurry/diverse garbage examples.
- **Additional issue checked:** `PIL.Image.draft("RGB", (1024, 1024))` during `v0.4.0` caching differed slightly from full-res `simulate_backend_jpeg(im)` at inference time, causing up to `0.828` logit sensitivity on flat MLP.
- **Fix in `v0.5.0`:**
  1. Combine `Go24_Professional_Dataset` garbage + **disjoint legacy `AI-SERVICES/dataset/train/garbage dump/` (160 diverse web-sourced garbage photos!)** (and legacy `pothole` / `broken road` / `road crack` only where cleanly mapped, keeping `test` strictly untouched!).
  2. Apply **citizen-phone augmentations** on **training data only** (brightness/gamma darkening, contrast jitter, Gaussian/motion blur, horizontal flip, crop/resize).
  3. Train & compare **Flat 4-class** vs **Hierarchical (Issue Gate → Garbage vs Road)** vs **Multi-Label Dual-Head** (`POTHOLE_PRESENT` AND `GARBAGE_PRESENT` evaluated independently, plus `OTHER` gate) so **garbage on a road** → `GARBAGE (scene: ROAD)` and **garbage beside a pothole** → **both issues detected!**
  4. Use exact identical preprocessing (`simulate_backend_jpeg` / EXIF-transposed bilinear resize) at train and inference.
  5. Track **garbage-to-road FCR** and **road-to-garbage FCR** explicitly as primary selection criteria.
