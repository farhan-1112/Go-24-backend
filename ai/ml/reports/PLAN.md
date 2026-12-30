# Go-24 Local Vision Triage & Evidence Integrity Engineering Plan

**Status:** Phase 0 Draft — **Awaiting User Approval Before Phase 1**  
**Scope:** Replace runtime Gemini API calls with a locally trained & served ONNX vision classifier, fix existing Trust Score / Officer query bugs, add an officer feedback loop, update privacy disclosures, and provide full test coverage & documentation.

---

## 1. Codebase Verification & PRD vs. Code Discrepancies Found

All existing AI, evidence, complaint, officer, config, and test modules were audited directly (`pytest`: 115 passed; `ruff`: 0 errors; `vitest`: 15 files / 56 passed; `eslint`: 0 errors; `vite build`: succeeded). Several discrepancies between `docs/Go-24-PRD-v0.2.md` and the current code were found and **will not be silently altered without your confirmation**:

1. **Bug — Nested vs. Flat Trust Fields (`evidence[0].trust` vs. `evidence[0].trust_score` / `trust_band`):**
   - `ComplaintService` saves `EvidenceItem.model_dump()`, which nests trust fields under `evidence[0].trust = {"score", "band", "flags", "breakdown"}`.
   - `officer_service.py` (`list_complaints` lines 141–143 and `get_complaint_detail` lines 196–199) reads flat keys `ev.get("trust_score")`, `ev.get("trust_band")`, `ev.get("flags")`, and `ev.get("checks")`.
   - `complaint_repository.py` filters on `"evidence.trust_band"` (line 196) and sorts on `"evidence.0.trust_score"` (lines 227–229). Meanwhile `complaint_service.py` line 108 (idempotent replay) also reads `existing["evidence"][0].get("trust_band", "high")`.
   - Result: Newly filed complaints show `N/A` trust score on Officer Detail and cannot be filtered/sorted by trust band. Notice `test_officer_api.py` lines 82–85 seeded legacy flat documents (`trust_score`, `trust_band`, `checks`), masking this bug in tests!
2. **Trust Band Threshold Discrepancy + `sum(breakdown.values())` Bug:**
   - PRD §11.5 (line 686) and `evidence_service.py` (line 359) specify **High ≥ 70, Medium 40–69, Low < 40**.
   - `ai_pipeline_service.py` (lines 236–241) instead uses **High ≥ 80, Medium ≥ 50, Low < 50**, AND computes `sum(breakdown.values())` **without adding `base_score = 50`** (missing `base_score` from `breakdown`, which would drop scores by 50 points whenever AI recomputes trust!). Note `test_ai_pipeline.py` line 65 bypassed this by manually injecting `breakdown={"base": initial_score}`.
   - **Plan:** Unify band thresholds (`High >= 70, Medium 40–69, Low < 40` per PRD unless you intentionally want 80/50) and expose a single helper in `evidence_service.py` / `TrustScoreConfig`, fixing the missing `base_score` bug cleanly.
3. **Citizen Response vs. Trust Exposure (`ComplaintCreateResponse`):**
   - PRD §6.3.4 / §11.5 and `test_complaints_api.py` line 74 include `trust_band` on `POST /complaints` (`ComplaintCreateResponse`), while citizen `GET /complaints/mine` (`ComplaintListItem`) and `GET /complaints/{id}` (`ComplaintDetailResponse`) expose **no trust or AI data**. Confirm we keep `POST /complaints` backward-compatible (`trust_band` on create response only, or remove there too?).
4. **`AI_DAILY_CALL_LIMIT` Scope:**
   - `AIPipelineService.run_ai_analysis_task` enforces the external cost cap (`ai_daily_calls`, 500/day) regardless of provider. For `local`, external cost limits must be bypassed in favor of concurrency + queue-depth caps.
5. **Privacy Notice & Docs:**
   - `PrivacyPage.jsx` / `en.json` currently has no disclosure for automated vision triage or feedback reuse, and `Go-24-PRD-v0.2.md` §11.14 still references legacy Maps/external AI variables (partially superseded by `Go-24-PRD-v0.3.md`).

---

## 2. Modeling Decisions & Tricky Design Choices

### A. Tasks to Train
1. **Category Classifier (3 classes: `pothole`, `garbage`, `other`) — REQUIRED:**
   - **Label Mapping Proposal:**
     - `pothole` + clean `broken road` + (optionally) `road crack` → **`pothole`** *(matches `gemini_provider.py` definition: road surface damage, craters, sunken utility cuts, broken asphalt)*. **Needs your confirmation** on whether hairline `road crack` photos belong in `pothole` or `other` (or a clean severity distinction).
     - Cleaned `garbage dump` + supplemented Indian street waste photos → **`garbage`**.
     - Curated negative set (see Section C) → **`other`**.
2. **Severity Classifier (`low`, `medium`, `high`) — DEFERRED / DISABLED:**
   - `Go-24 dataset/` has **zero severity labels**, and web scrapes do not match MCC SLA severity definitions (`<5cm`, `5-10cm`, `>10cm`).
   - Therefore, **do not train a severity classifier in Phase 1**. Set model output `severity = "pending"` and show `"Severity not estimated, please set"` to officers while keeping severity filters/sorting functional for officer-set values.
3. **AI-Generated Image Detector — EXPLICITLY EXCLUDED:**
   - Agree with excluding it: a small local CNN classifier trained on one generator family fails to generalize to unseen diffusion/GAN models and causes unacceptable false flags on phone HDR/night-mode processing. Local provider will return `likely_ai_generated = False` (`confidence = 0.0`, semantically reported as "unknown / not evaluated by local classifier") so the `-40` trust penalty applies only if an external/C2PA signal asserts synthetic origin.

### B. Leakage Control & Data Splitting Strategy
- **Never use the existing `Go-24 dataset/train` & `validation` split as-is** (`12.88%` cross-split duplicate leakage + cross-class identical files).
- **Stage 1 Cleaning & Grouping (`ml/data/`):**
  1. Remove exact `sha256` duplicates and flag cross-class identical conflicts for your manual disposition.
  2. Compute 64-bit `imagehash.phash`; cluster near-duplicates (`Hamming <= 6`) and any sequence/source group using Union-Find so **every member of a cluster gets the same `group_id`**.
  3. Reject `< 400 px` shortest-side images from clean training/eval pools (or track separately as low-res slice) to align with `EvidenceService` minimum dimensions.
- **Stage 2 Stratified Group Splits (fixed seed):**
  - Target `train` (~70%) / `val` (~15%) / `test` (~15%) using `StratifiedGroupKFold` / group-stratified split on `(class, group_id)`.
  - Automated leak check script (`ml/tests` + split assertion) will **fail loudly** if any `sha256`, `phash <= 6` pair, or `group_id` crosses splits.
- **Separate Real-World Check Set:**
  - Held completely apart in `ml/data/real_world_check/` (populated only with Mysuru-style phone photos you approve/provide). Never touched during training, feature scaling, temperature fitting, or threshold selection.

### C. Handling the `other` ("Neither Pothole Nor Garbage") Class & Open-Set Rejection
- Since `Go-24 dataset/` has **0 labeled `other` images** (and ~20–30 mis-scraped off-topic items inside `broken road`), we need **`>= 400–600` diverse `other` images** spanning:
  - *Hard street negatives (critical for low false mismatch rate):* clean Indian/urban asphalt roads, speed breakers, manholes/utility covers, rainwater puddles, tree shadows, dry leaves, empty municipal bins, construction gravel/sand piles.
  - *Out-of-domain upload rejections:* selfies/portraits, indoor rooms, food/objects, phone screenshots, documents/receipts, blank/blurry frames.
- **Where `other` data can come from (Decision Needed):**
  1. Permissively licensed open subsets (`CC0` / `CC-BY` / `Apache-2.0` / `BSD`) — e.g., **Open Images / Mapillary Vistas / COCO / Places365 / Unsplash CC0 clean roads & indoor/document subsets** with every source's licence verified and logged in `docs/ML_DATASET.md` before download; **AND/OR**
  2. Clean phone photos you provide (which we also need for the Mysuru real-world check set).
  3. Non-road negatives audited out of `broken road` (only if licensing allows).
- **Open-Set Safeguard (Two-Layer Rejection):**
  1. **Calibrated Probability Gate:** Only flag `category_mismatch = True` when `top1 != claimed_category` AND calibrated `confidence >= mismatch_threshold` (tuned on `val`), and return `"other"` cleanly whenever `p(other)` leads or `max(p(pothole), p(garbage)) < open_set_threshold`.
  2. **Optional Mahalanobis / Cosine Embedding Distance Check:** Compute class centroids in normalized penultimate backbone embedding space; if minimum cosine distance exceeds a `val`-calibrated OOD percentile (`e.g. 95th percentile` of in-distribution `val`), abstain from flagging mismatch (or route toward `"other"`). Evaluated on a held-out **Random Unrelated Images Test Set** (`>= 200` random off-topic photos).

### D. Model Candidates & Hardware Reality Check
- **Local Hardware Inspected:** `12th Gen Intel Core i5-12450H` (**12 logical cores**), **`15.7 GB` RAM** (no NVIDIA CUDA GPU detected / `torch` not installed locally).
- **Licence-Safe Model Candidates (Zero AGPL):**
  1. **Candidate A (Fast CPU Baseline): Frozen Pretrained Backbone Embeddings + Regularized Multinomial Logistic Regression (or Linear Probe + Cosine Head)**
     - Backbone options: `MobileNetV3-Small` or `MobileNetV3-Large` (`torchvision`, **BSD-3-Clause**) or `ConvNeXt-Tiny` / `EfficientNet-B0` (`timm` / `torchvision`, **Apache-2.0**).
     - Training time on 12-core i5 CPU (after 1x feature extraction pass): **~1–3 minutes** for feature extraction on 1,500 images, **< 5 seconds** per Logistic Regression run.
     - Single ONNX graph (backbone + linear layer fused) runs easily in **~15–40 ms** per 224×224 image on CPU, **< 120 MB RSS**.
  2. **Candidate B (Fine-Tuned Small CNN): `MobileNetV3-Large` or `EfficientNet-B0` (`torchvision` BSD-3-Clause / Apache-2.0)**
     - Fine-tune classifier head then unfreeze top stages with cosine LR + weight decay + early stopping on `val` macro-F1.
     - Expected CPU training time on i5-12450H for ~1,500 images × 15 epochs: **~15–30 minutes** on CPU (or **~1–2 minutes** on free Colab/Kaggle T4 GPU — we will provide a notebook/Colab CLI entry point that runs identically on CPU or GPU).
  3. **Candidate C (Higher-Capacity Check): `ConvNeXt-Atto` / `ConvNeXt-Tiny` (`timm`, Apache-2.0)**
     - Better accuracy on subtle lighting/texture shifts (`pothole` vs `clean wet road`), slightly larger (`~15–110 MB` FP32 / `~8–30 MB` INT8) and ~60–180 ms CPU inference latency.
- **Recommendation:** Train **Candidate A** as fast baseline and **Candidate B (`MobileNetV3-Large` & `EfficientNet-B0`)**, picking the smallest ONNX model passing all promotion gates within the latency (`p95 <= 500 ms`) & RAM (`<= 500 MB`) budget.

### E. Preprocessing Parity (Training == Backend Serving)
- Because `EvidenceService` encodes every uploaded photo into an **EXIF-stripped RGB JPEG (`max 1600 px` longest side, quality `80`)** *before* `AIPipelineService` passes bytes to the vision provider:
  - Both training (validation/test pipeline + augmentation pipeline) and serving (`LocalVisionProvider`) will run an **identical deterministic preprocessing step** defined in `manifest.json`:
    1. Decode bytes with Pillow (`ImageOps.exif_transpose` + `.convert("RGB")`).
    2. Resize preserving aspect ratio so shortest edge = `256` (bilinear, antialias) then center-crop `224×224` (or `resize(224, 224)` — locked in `manifest.json` and shared helper!). Using `Resize(256) + CenterCrop(224)` matches standard ImageNet pretraining geometry without warping aspect ratios, while training augmentations apply `RandomResizedCrop(224)`.
    3. Float32 `[0, 1]` scaling + channel normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`), NCHW layout.
  - **Training Augmentations (Phone + WhatsApp realism):** RandomResizedCrop, horizontal flip (`p=0.5`, **no vertical flip** since upside-down roads change sky/ground priors!), `±12°` small rotation, color jitter, dark/low-light gamma & brightness shifts (`0.35–1.3`), Gaussian blur, sensor noise, JPEG recompression (`quality 35–85`), and **WhatsApp-style downscale (to 800–1280px) + recompression (`quality 55–72`)**.
  - **Parity Test:** Saved fixture tensors (`expected_tensor.npy` for fixed test JPEGs) asserted to `max_abs_diff < 1e-5` between training preprocessor and `LocalVisionProvider` preprocessor.

### F. Calibration, Thresholds & Promotion Gates
- Fit **temperature scaling (`T > 0` scalar optimizing NLL on validation logits)** using `scipy.optimize.minimize`, report pre- vs. post-calibration **ECE** and reliability diagram in `EVAL_<version>.md`.
- Select `mismatch_threshold` on `val` (starting near `0.70`, adjusting if needed to hit `<= 3%` false mismatch rate on `other` / real-world check negatives) — store in `manifest.json`, overridable via `AI_CATEGORY_MISMATCH_THRESHOLD` if configured.
- **Proposed Promotion Gates (`ml/promote.py`):**
  1. Test set `macro_F1 >= 0.90`
  2. Test `recall(pothole) >= 0.88` and `recall(garbage) >= 0.88`
  3. False mismatch flag rate on Mysuru real-world check photos **`<= 3%`**
  4. Calibration `ECE <= 0.08`
  5. Random unrelated (`other`) rejection rate **`>= 95%`** (classified as `other` OR confidence below mismatch threshold)
  6. 2-vCPU-class CPU latency `p95 <= 500 ms` (decode + preprocess + ONNX inference) and RSS memory **`<= 500 MB`**
  - *Note on real-world numbers:* Given the small scraped dataset (`812` raw images before deduplication/cleaning), our baseline may fall short until cleaned + supplemented with real Mysuru & `other` photos. We will report honest metrics and **refuse to promote** (`promote.py` blocks promotion) if any gate fails.

### G. Slice Reporting
`ml/evaluate.py` will compute metrics on validation/test slices tagged by heuristics/manual metadata:
- Night / low light (`mean_luma < 70`), Rain / wet reflections, Motion blur (`Laplacian variance < 100`), Far-away / small target object, Very close-up / large object, Partial occlusion, Heavy JPEG / WhatsApp recompression (`quality ~60`, downscaled).

### H. ONNX Serving Design (`backend/models/current/`)
- **Zero PyTorch/torchvision in `backend/requirements.txt` / Docker image** — production adds only `onnxruntime` (+ `numpy`, reusing existing `Pillow`).
- **Model Directory Layout:**
  ```text
  backend/models/<version>/
  ├── model.onnx
  ├── manifest.json     # version, onnx_sha256, dataset_sha256, labels, temperature, thresholds, preprocessing, metrics, licence_notes
  └── MODEL_CARD.md
  backend/models/current  # pointer file (plain text folder name or symlink-safe pointer for Windows/Linux parity!) containing "<version>"
  ```
- **Integrity & Safety:**
  - `LocalVisionProvider` verifies `sha256(model.onnx) == manifest["onnx_sha256"]` at load time; refuses tampered/corrupt/missing models cleanly (`status = "skipped"`, `/readyz` marks `ai_model_loaded: false`, app never crashes on boot or complaint submit).
  - Inference runs via `asyncio.get_running_loop().run_in_executor` inside a dedicated small `ThreadPoolExecutor` guarded by a semaphore (`AI_LOCAL_MAX_CONCURRENCY`) and bounded queue cap + per-call timeout (`AI_LOCAL_TIMEOUT_SECONDS`). On overload/timeout → `skipped` / `failed` cleanly.
  - External Gemini adapter remains intact under `AI_PROVIDER=gemini` (off by default); rollout switches via `AI_PROVIDER=local` only after a gated model is promoted.

### I. Officer Feedback Loop & Privacy Consent (`[NEEDS LEGAL REVIEW]`)
- **Database Collection (`go24_complaints.ai_feedback`):**
  - Stores only: `tracking_id` (or complaint reference without PII), `evidence_public_key`, `model_version`, `predicted_category`, `predicted_confidence`, `top2_category`, `top2_confidence`, `is_correct` (`bool`), `corrected_category`, optional `corrected_severity`, `officer_id`, `updated_at`. **Zero citizen identity (`citizen_id`, name, email, phone, raw private key).**
  - Idempotent upsert per `(tracking_id, officer_id)`, rate-limited, officer-role only, writes an `audit_logs` entry.
- **Privacy Policy Draft Wording (`[NEEDS LEGAL REVIEW]`):**
  - *Draft for Legal Review (Local Triage):* `"Uploaded complaint photographs are automatically analyzed on Go-24's own servers after location/camera metadata removal to estimate issue category and assist municipal triage. Photos are not sent to external third-party AI APIs when local triage is active, and automated estimates are advisory only."`
  - *Draft for Legal Review (Model Improvement Consent/Notice):* `"Authorized municipal officers may mark whether the automated category suggestion was accurate. With your acknowledgement of this policy, sanitized public image copies (with EXIF GPS and personal details stripped) and officer category corrections may be used solely to improve Go-24 civic issue classification accuracy. No citizen name, email, or contact details are linked to improvement datasets."`
  - **Enforcement:** `complaints` documents record `privacy_policy_version` at submission time; `ml/data/export_feedback.py` exports **only** complaints filed under a consented policy version (`>= approved_version`) and excludes any `real_world_check` hashes.

---

## 3. Phased Build Sequence (Only After Phase 0 Approval)
1. **Step 1:** Fix nested/flat Trust Score bugs (`evidence_service.py`, `officer_service.py`, `complaint_repository.py`, `complaint_service.py`, `ai_pipeline_service.py`), unify band thresholds, add regression tests & check legacy migration need.
2. **Step 2:** Create `ml/` package (`requirements-train.txt`, configs, `build_manifest.py`, deduplication, `build_splits.py`, `augmentations.py`, leakage assertions).
3. **Step 3:** Train Candidate A (linear/MLP on frozen embeddings) & Candidate B/C (fine-tuned MobileNetV3 / EfficientNet-B0) on CPU/GPU + Colab/Kaggle entrypoint, log runs to `ml/runs/`.
4. **Step 4:** Implement `ml/evaluate.py` (`EVAL_<version>.md`, calibration, slices, 30 worst errors, Grad-CAM) and `ml/promote.py` (strict gate enforcement).
5. **Step 5:** ONNX export + 50-image numerical parity check + optional INT8 test + `manifest.json` & `MODEL_CARD.md`.
6. **Step 6:** Backend `LocalVisionProvider`, config/factory wiring, semaphore + queue cap, `/readyz` model readiness, `PrivacyPage` update.
7. **Step 7:** Officer UI (`OfficerComplaintDetailPage.jsx`, top-2 predictions, conditional Scene Analysis, `"Severity not estimated, please set"`, `"Was the AI right?"` widget, `en.json` & `kn.json` parity).
8. **Step 8:** Feedback export script (`ml/data/export_feedback.py`), retraining runbook (`docs/ML_RETRAINING.md`), monitoring script (`ml/monitor_report.py`).
9. **Step 9:** Comprehensive backend (with synthetic dummy ONNX in CI), ML, `@pytest.mark.model`, frontend, Playwright E2E, double full-suite run, and 20-concurrent load benchmark.
10. **Step 10:** Complete documentation (`ml/README.md`, `docs/ML_DATASET.md`, `MODEL_CARD.md`, `docs/DEPLOYMENT.md`, `backend/README.md`, `.env.example`).

---

## 4. Decisions Required From You Before Starting Phase 1

1. **Class Mapping & Contamination Cleanup:**
   - Do you want `broken road` + `road crack` + `pothole` merged into Go-24 **`pothole`** (while moving/filtering out the bikes, book covers, quotes, clipart, and `1×1` blank file), or should minor cracks map elsewhere?
2. **Training Data Licensing & "Other" / Mysuru Data Sources:**
   - Given that `Go-24 dataset/` contains 153+ `Dreamstime.com` / `Alamy` / `Shutterstock` / `Science Photo Library` web scrapes and `0` `other` images:
     - Do you confirm using `Go-24 dataset/` strictly for prototype experiments, and how should we source **`other`** (selfies, clean roads, speed bumps, documents, screenshots, indoor) + **Mysuru real-world check** photos: **(a)** download verified permissive open datasets (CC0/CC-BY, e.g., Open Images / COCO / Mapillary subsets), **(b)** photos you provide directly, or **(c)** both?
3. **Tasks to Train:**
   - Confirm training **Category (pothole / garbage / other) only**, keeping **Severity disabled (`"pending"`)** and **no AI-generated detector**.
4. **Compute Environment for Training:**
   - Run training locally on your **12-core Intel i5 CPU (`15.7 GB` RAM)** (~15–30 min per full MobileNetV3 fine-tune), or prepare a **Colab / Kaggle T4 GPU** notebook/script as well?
5. **Trust Band Thresholds & `POST /complaints` Response:**
   - Confirm unifying to PRD §11.5 thresholds (**High ≥ 70, Medium 40–69, Low < 40**) and fixing the missing `base_score = 50` bug in `ai_pipeline_service.py`. Also confirm keeping `trust_band` on `POST /complaints` creation response (tested in `test_complaints_api.py`) while keeping citizen `GET` endpoints free of trust/AI data.
6. **Promotion Gates & Quantization:**
   - Confirm starting gates (`macro-F1 >= 0.90`, `pothole/garbage recall >= 0.88`, real-world false mismatch `<= 3%`, `ECE <= 0.08`, unrelated `>= 95%`, CPU p95 `<= 500 ms`, RSS `<= 500 MB`) and maximum allowed macro-F1 drop for optional INT8 quantization (e.g., `<= 0.01`).
7. **Privacy Notice & Legal Review:**
   - Approve the draft local-triage and improvement-feedback notice wording (`[NEEDS LEGAL REVIEW]`), and confirm whether citizen submission requires a separate opt-in checkbox or updated Policy acceptance (`POLICY_VERSION` bump).
