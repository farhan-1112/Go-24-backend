# Go-24 Evidence Hardening & Local Vision Resume Report (Phase R0 Forensics)

**Generated:** `2026-12-07 21:25 IST` (`2026-12-07T15:55:00Z`)  
**Mode:** Phase R0 Read-Only Forensics (no repair edits made during this phase; waiting for user approval before Phase R1).

---

## 1. Git, Repository, and File Inventory Findings

### Git Status (Critical Safety Finding)
- `git rev-parse --show-toplevel` resolved to `C:/Users/Farhan Pasha` (branch `master`, single commit `c053837` from May 5, 2026 tracking `OneDrive/Documents/voice agent/`).
- The workspace `c:/Users/Farhan Pasha/OneDrive/Documents/mini project` has **no `.git` directory of its own** (`Test-Path .git` = `False`) and appears completely untracked (`?? ./`) relative to the parent user-home `.git`.
- **Action Taken:** Did **not** create `wip/evidence-interrupted` or commit inside `C:/Users/Farhan Pasha/.git`, because doing so on the parent home-directory repository risks touching unrelated home-directory files and bypassing workspace `.gitignore` protections. Awaiting user decision on whether to run `git init` inside `mini project/` (where `.gitignore` is already configured) before creating `wip/evidence-interrupted`.
- `git stash list`: empty.
- Original prompt file `docs/prompts/evidence_hardening_prompt.md`: **Not present** on disk.

### Recent Workspace Changes Grouped by Area (Since Prior Baseline)
| Area | Files Modified / Added |
|---|---|
| **Backend Evidence** | `backend/app/services/evidence_policy.py` (new), `backend/app/services/evidence_markers.json` (new), `backend/app/services/evidence_service.py`, `backend/app/services/complaint_service.py`, `backend/app/routers/complaints.py`, `backend/app/models/evidence.py`, `backend/app/models/complaint.py`, `backend/app/repositories/complaint_repository.py`, `backend/requirements.txt` |
| **Backend AI & Officer** | `backend/app/services/ai/base.py`, `backend/app/services/ai/fake_provider.py`, `backend/app/services/ai/factory.py`, `backend/app/services/ai/local_provider.py`, `backend/app/services/ai_pipeline_service.py`, `backend/app/services/officer_service.py`, `backend/app/models/officer.py` |
| **Backend Config, DB & Utils** | `backend/app/core/config.py`, `backend/app/core/logging.py`, `backend/app/core/utils.py`, `backend/app/db/indexes.py`, `backend/app/routers/admin.py`, `backend/.env.example`, `.gitignore` |
| **Backend & Ops Scripts** | `backend/scripts/evidence_rejection_report.py` (new) |
| **ML Pipeline & Data** | `ml/train_cpu_native.py`, `ml/promote.py`, `ml/configs/train_config.yaml`, `ml/data/build_other_class.py`, `ml/tools/severity_labeler.html` (new), `ml/LICENSES.csv` (`381` rows), `ml/data/other/` (`328` files), `ml/data/unrelated_eval/` (`60` files), `ml/data/splits/` (`train.json`, `val.json`, `test.json`, `unrelated_eval.json`, empty `real_world_check.json`, `splits_meta.json`), `ml/reports/EVAL_v0.2.0-*.md` |
| **Frontend Citizen & Privacy** | `frontend/src/api/citizenApi.js`, `frontend/src/features/citizen/components/PhotoCapture.jsx`, `frontend/src/features/citizen/pages/NewComplaintPage.jsx`, `frontend/src/pages/PrivacyPage.jsx` |
| **Frontend Officer & i18n** | `frontend/src/features/officer/pages/OfficerComplaintDetailPage.jsx`, `frontend/src/features/officer/components/AiTriageFeedbackBox.jsx`, `frontend/src/i18n/en.json`, `frontend/src/i18n/kn.json` |
| **Tests & Docs** | `backend/tests/image_fixtures.py`, `backend/tests/test_evidence_policy.py` (new), `backend/tests/test_ai_provider.py`, `frontend/tests/photo-capture.test.jsx`, `frontend/tests/officer-portal.test.jsx`, `frontend/e2e/evidence-gate.spec.js` (new), `docs/EVIDENCE_POLICY.md` (new) |

### Leftover / Incomplete Artifacts
- `*.orig`, `*.tmp`, `*.bak`, `*.swp`, zero-byte source files: **None found**.
- **Not yet written:** `docs/TEST_REPORT_EVIDENCE.md`; `MODEL_CARD.md`, `docs/ML_RETRAINING.md`, `docs/DEPLOYMENT.md`, and `README.md` still reflect pre-rebuild status (`backend/models/current/` is empty).
- **Orphan dev DB record:** `GO24-MYS-ZCNDQE` in `go24_complaints.complaints` (plus its 2 `media_files` entries) left over from an earlier timed-out verification run; `1` `evidence_rejections` record observed transiently during concurrent `r0_ui_verify` run and subsequently cleaned by the test harness.

---

## 2. Environment & Running Stack

- **Backend API:** Running on `http://127.0.0.1:8000` (PID `17404` / daemon `task-9797`). `GET /readyz` returns `200`: `{"status": "ok", "app": "go24-backend", "environment": "dev", "ai": {"provider": "off", "model_loaded": false, "model_version": null, "is_pilot": false}}`.
- **Frontend Dev Server:** Running on `http://127.0.0.1:5173` (PID `14140` / daemon `task-9798`, HTTP `200`).
- **MongoDB Atlas (Dev):** Reachable (`tlsCAFile=certifi.where()`). No stale local lock files; no orphaned ML training or Playwright Chromium processes running.
- **ML Runtime Constraint on Host:** Windows Smart App Control blocks `torch_python.dll` (`WinError 4551`), `_ml_dtypes_ext` (`import onnx` fails), and `c2pa_c.dll` (`WinError 4551`). `onnxruntime 1.32.0`, `cv2`, `google.protobuf`, pure-Python `onnx/onnx_ml_pb2.py`, and pure-Python JUMBF/C2PA structural inspection run cleanly without DLL blocks.

---

## 3. MongoDB Atlas Dev Database State (Non-PII Counts & Indexes)

### `go24_auth`
- `audit_logs`: `3` | `citizens`: `17` | `email_verifications`: `0` (TTL `0` on `expires_at`) | `login_attempts`: `1` (TTL `86400` on `updated_at`) | `officers`: `3` | `otp_requests`: `0` (TTL `0` on `expires_at`) | `refresh_tokens`: `142` (TTL `0` on `expires_at`).

### `go24_complaints`
- `complaints`: `40` (`0` missing `evidence`, `0` missing `ai` key — though `40/40` have `ai: null` / unset model, `39/40` are legacy records without `evidence.policy`, `1/40` is synthetic orphan `GO24-MYS-ZCNDQE` with `evidence.policy`). Note: `citizen_id_1_idempotency_key_1` remains non-unique on Atlas due to legacy index spec conflict (`IndexKeySpecsConflict` code `86`, caught safely on startup by `_create_index_safe`).
- `capture_sessions`: `0`, indexes: `_id_`, `session_id_1` (unique), `expires_at_1` (`ttl: 0`), `citizen_id_1_created_at_-1`.
- `evidence_rejections`: `0`, indexes: `_id_`, `expires_at_1` (`ttl: 0`), `citizen_id_1_created_at_-1`, `citizen_id_1_sha256_1`.
- `ai_feedback`: `2`, indexes: `_id_`, `tracking_id_1_officer_id_1` (unique), `privacy_policy_version_1_updated_at_-1`.
- `ai_daily_calls`: `5` | `complaint_upvotes`: `0` | `dataset_metadata`: `1` | `departments`: `3` | `media_files`: `606` | `places`: `2504` | `service_areas`: `1`.

---

## 4. Baseline Suite & Build Results (Observed Before Fixes)

| Check | Result | Failing Items / Notes |
|---|---|---|
| `cd backend; python -m pytest -q` | **129 passed, 3 failed** | See details below |
| `cd backend; ruff check .` | **PASSED (0 errors)** | `All checks passed!` |
| `python -m pytest -c ml/pytest.ini ml/tests -q` | **6 passed, 1 skipped** | `test_promoted_model_manifest_hash_latency_and_predictions` skipped (`backend/models/current/` empty) |
| `npm --prefix frontend test -- --run` | **15 files passed, 61 tests passed** | Clean |
| `npm --prefix frontend run lint` | **PASSED (0 errors, 0 warnings)** | Clean |
| `npm --prefix frontend run build` | **PASSED (`18.34s`)** | Standard Vite chunk-size warning (`index` JS `945.30 kB`) |
| `scripts/check_no_google_maps.ps1` | **PASSED** | `OK: Zero unallowlisted Google or Google Maps references found.` |

### Observed Backend Test Failures (`3`)
1. `backend/tests/test_local_vision_and_feedback.py::test_readyz_never_exposes_filesystem_paths`: Expected exact dict `{"provider": "local", "model_loaded": True, "model_version": "v0.9.9-test"}`, but `/readyz` now returns an additional `"is_pilot": False` key.
2. `backend/tests/test_places_api.py::test_complaint_pincode_allow_list_ignores_unlisted_5700_code`: Fixture `make_mysuru_jpeg()` embeds EXIF GPS `(12.2850, 76.6350)` while the test posts map pin `(12.3100, 76.6400)` (~2.8 km apart), triggering the strict `LOCATION_MISMATCH` `422` gate instead of `201`.
3. `backend/tests/test_trust_consistency.py::test_newly_created_complaint_exposes_trust_in_officer_portal_and_hides_from_citizen_gets`: Second request uploads `make_no_exif_jpeg()` with no browser location and no `capture_session_id`, now blocked `422` by the pre-create gate instead of creating a low-trust complaint (`201`).

---

## 5. Real-Stack Verification Matrix

### Evidence Gate
| Item | Status | Observed Evidence |
|---|---|---|
| Policy module (`evaluate_evidence`), reason codes, signals, `rules_version`, config thresholds | **DONE** | `backend/app/services/evidence_policy.py` + `evidence_markers.json` (`1.0.0`) + `config.py` (`EVIDENCE_*`); verified via 23 live fixtures & 6 unit/API tests (`test_evidence_policy.py`). |
| Reject rules: file/corrupt/oversize/tiny, AI markers (PNG chunks, XMP/IPTC `DigitalSourceType`, generator names, C2PA structural/SDK fallback), screenshots, forwards/downloads, edited/EXIF mismatch, stale/future TZ (IST + `OffsetTimeOriginal`), location/Mysuru geofence, duplicates & repeat rejected SHA/pHash | **DONE (for marker/EXIF rules); PARTIAL on real phone & un-marked AI** | Live `verify_real_stack.py`: **20/20 invalid fixtures rejected `422`** (`AI_GENERATED_IMAGE` x4, `SCREENSHOT_REJECTED` x3, `EDITED_IMAGE` x3, `MESSAGING_FORWARD_REJECTED` x4, `OUTSIDE_SERVICE_AREA`, `LOCATION_MISMATCH`, `IMAGE_TOO_SMALL`, `MISSING_CAPTURE_PROOF` x3). Real phone folder has 0 real photos (3 synthetic accepted `201`). Note: `ai_no_markers.jpg` is rejected via `MISSING_CAPTURE_PROOF`, not AI classifier (expected per spec). |
| Pre-create `422` rejection response, citizen messages, zero complaint / zero email / zero stored bytes, TTL `evidence_rejections` + daily limit | **PARTIAL** | Specific `422` codes returned (`SCREENSHOT_REJECTED`, `AI_GENERATED_IMAGE`, etc.) with `"complaint_delta": 0, "media_delta": 0`, zero Brevo calls in unit tests, TTL `expires_at_1` confirmed on Atlas (`ttl=0`). Note: error `code` uses specific rejection codes rather than a single literal `"EVIDENCE_REJECTED"` string. |
| `POST /api/v1/complaints/capture-sessions`: ownership, expiry, atomic single use, pin/location checks, replay protection, server-authoritative `capture_path` | **DONE** | Live Atlas verification: `outside_mysuru_session` -> `422 OUTSIDE_SERVICE_AREA`, `cross_citizen_session` -> `422 INVALID_CAPTURE_SESSION`, `valid_live_session` -> `201`, `replay_used_session` -> `422 CAPTURE_SESSION_USED`, `expired_session` -> `422 CAPTURE_SESSION_EXPIRED`. |
| Department email & AI task run only after complaint acceptance | **DONE** | Verified in `complaint_service.py` & `test_evidence_policy.py` (`dept_email_spy.assert_not_awaited()` on rejected uploads) and live logs. |

### Citizen Photo Step & Privacy Page
| Item | Status | Observed Evidence |
|---|---|---|
| `"Take photo now"` in-app camera, `"Use phone camera app"`, gallery removed | **DONE** | Verified live at `http://127.0.0.1:5173/citizen/complaints/new` (`360x800` screenshot `r0_citizen_step3_360.png`) and `photo-capture.test.jsx`. |
| Capture session minting / expiry renewal / duplicate mint check | **PARTIAL** | **Bug 1 found:** In live fast-click mobile Chromium (`r0_ui_verify.mjs`), clicking map + async reverse-geocode triggers `handleLocationChange` resetting `captureSessionId`, emitting **2** `POST /capture-sessions` calls back-to-back. **Bug 2 found:** Live WebRTC fake-stream submit in `r0_ui_verify.mjs` (`360x800`) hit `422` (`IMAGE_TOO_SMALL` when capturing before `<video>` metadata stabilizes + `>1000m` pin mismatch when geolocation differs from clicked pin). Needs `<video>` `loadedmetadata` readiness guard before enabling `Capture Photo`, and real matching-pin E2E re-run. |
| EN & KN error keys, Privacy page EN/KN, 360px layout, keyboard access | **PARTIAL** | `privacy_en: true`, `privacy_kn: true` confirmed live; `360px` zero horizontal overflow confirmed in screenshot; EN/KN i18n parity passes (`i18n-parity.test.js`); live Playwright Kannada + keyboard Tab/Enter walkthrough on citizen photo step not yet executed. |

### Officer Pages
| Item | Status | Observed Evidence |
|---|---|---|
| Evidence Integrity card (`trust_score`, `trust_band`, capture path, device, IST timestamps, pin distance, checks, breakdown, flags, no fallback `"Image authenticity check"`) | **PARTIAL** | Live `OfficerComplaintDetailPage` screenshot (`r0_officer_detail_1440.png`) confirms real policy card (`70/100 High`, `Original Camera EXIF`, `samsung SM-A546E`, IST time, `0 m`, `browser_exact: +15`). Minor UI polish gap: check keys render with CSS `capitalize` (`"Ai Markers"`, `"Exif Consistency"`, `"C2pa Manifest"`) instead of human-friendly mapped labels (`AI Markers`, `EXIF Consistency`, `C2PA Manifest`), and legacy record rendering on live UI wasn't separately screenshotted yet. |
| Read-only `backend/scripts/evidence_rejection_report.py` CLI | **DONE** | Executed live against Atlas (`python backend/scripts/evidence_rejection_report.py --days 7`), outputs non-PII reason/day/distance summaries cleanly. |

### AI Vision Triage & ML Work
| Item | Status | Observed Evidence |
|---|---|---|
| `AI_PROVIDER=off` default, fake provider blocked outside `dev`/`test`, simulated label without confidence %, `"AI analysis not available"`, `/readyz` & card agree, one AI result per complaint | **DONE** | Verified live (`GET /readyz` -> `provider: "off"`; Officer card -> `"AI analysis not available"`) and in `test_ai_provider.py` + `officer-portal.test.jsx` (`11/11` passing). |
| `"other"` class data + `ml/LICENSES.csv`, training changes, bootstrap CIs, open-set check, 2-vCPU latency script, `promote.py` gate (`>=30` real photos), severity `"pending"`, no AI-image classifier | **PARTIAL** | `ml/data/other/` (`328` files) & `ml/data/unrelated_eval/` (`60` files) built with `LICENSES.csv`. All 3 CPU baseline candidates (`v0.2.0-multiscale_logreg`, `multiscale_mlp`, `multiscale_mlp_wide`) finished training & wrote eval reports with `n=1000` bootstrap CIs & 2-vCPU latency, **but all 3 FAILED 3-class promotion gates** (best `v0.2.0-multiscale_logreg`: Test Macro-F1 `0.8431 < 0.90`, Garbage recall `0.8077 < 0.88`, Other recall `0.8043 < 0.85`, Test ECE `0.0906 > 0.08`, Unrelated rejection `0.5333 < 0.95`, Real-world check `null`). `backend/models/current/` remains empty; `--pilot-advisory` is implemented in `ml/promote.py` only when technical gates pass first. Next candidate requires a real permissive pretrained CNN ONNX backbone (e.g., Apache-2.0 `mobilenetv2-12` / `mobilenetv3_large_100`) combined via `onnxruntime` + pure protobuf (`onnx_ml_pb2.py`). |

### Sweep, Tests & Documentation
| Item | Status | Observed Evidence |
|---|---|---|
| Log scrubbing, abuse tests, officer image retry UI, IST midnight range utility (`parse_ist_date_range`), new collection indexes | **DONE** | Verified in `logging.py`, `test_evidence_policy.py` (`6/6`), `OfficerComplaintDetailPage.jsx`, `utils.py`, Atlas indexes (`task-9817`), and live `uvicorn` logs (`[REDACTED_EMAIL]`). |
| Real-stack verification harness (`23` fixtures + capture sessions) | **DONE** | Verified live (`verify_real_stack.py`). Note: `GO24-MYS-ZCNDQE` orphan from earlier interrupted run needs cleanup. |
| Real-stack Playwright E2E (EN + KN, desktop + 360px, no mocks) | **PARTIAL** | `frontend/e2e/evidence-gate.spec.js` exists (EN only; `waitForURL(/\/officer/)` bug matches `/officer/login` too early; not yet executed green end-to-end). Needs `PhotoCapture` video metadata guard + E2E run in EN & KN. |
| False-rejection test on real user phone photos (`>=95%` target) | **NOT STARTED (Blocked on User Photos)** | `tests/fixtures/evidence_policy/real_phone/` contains only `3` synthetic fixtures (`0` real device photos); `ml/data/real_world_check/` has `0` photos (`target >= 30`). |
| Mutation checks (breaking policy & AI/API rules breaks tests) | **DONE** | Verified earlier for PNG screenshot gate & `prod` `fake` AI guard; should re-verify at final signoff after fixing 3 failing tests. |
| Documentation (`docs/EVIDENCE_POLICY.md`, `docs/TEST_REPORT_EVIDENCE.md`, `MODEL_CARD.md`, `docs/ML_RETRAINING.md`, `docs/DEPLOYMENT.md`, `README.md`) | **PARTIAL** | `docs/EVIDENCE_POLICY.md` exists; `docs/TEST_REPORT_EVIDENCE.md` is missing; `MODEL_CARD.md` / `ML_RETRAINING.md` / `DEPLOYMENT.md` / `README.md` still need updates after final ML & E2E verification. |

---

## 6. Evidence Fixture Folder Status (`tests/fixtures/evidence_policy/`, Git-Ignored)

| Folder | Count | Notes / Action Needed |
|---|---:|---|
| `real_phone/` | **3** | **Synthetic only (`piexif`), NOT real device photos.** User needs to add real phone photos (Android/iPhone, with & without GPS) for definitive false-rejection testing. |
| `screenshots/` | **3** | Playwright screenshots (`1080x2400`, `1170x2532`, `360x800`). |
| `messaging_and_social/` | **5** | Simulated WhatsApp std/HD, Facebook, Instagram, Telegram recompression. Optionally add real forwarded samples. |
| `downloaded/` | **2** | Stock/web stripped + old EXIF. |
| `ai_generated/` | **5** | A1111 `parameters`, ComfyUI `prompt`, IPTC/XMP Firefly, JUMBF C2PA fixture, and `ai_no_markers.jpg`. Optionally add real local AI renders. |
| `edited/` | **3** | Photoshop software tag, EXIF dimension mismatch, forged EXIF on screenshot. |
| `wrong_place/` | **2** | Bengaluru outside polygon + far-within-Mysuru (`>1000m`). |

*(Plus `ml/data/real_world_check/`: **0** photos — user supply `>=30` real Mysuru phone photos needed for strict non-pilot promotion.)*

---

## 7. Proposed Order of Work for Phase R1

1. **Cleanup & Repair Broken Baseline First:**
   - Remove orphan `GO24-MYS-ZCNDQE` (and its 2 `media_files`) from Atlas dev DB.
   - Fix the 3 failing backend tests cleanly (`test_local_vision_and_feedback.py` `is_pilot` key, `test_places_api.py` matching EXIF GPS to submitted pin, `test_trust_consistency.py` using valid `capture_session_id` + browser location for EXIF-less flow).
   - Fix the 3 frontend bugs observed during R0: wait for `<video>` `loadedmetadata` (`videoWidth >= 400`) in `PhotoCapture.jsx` before enabling live capture, prevent redundant double `POST /capture-sessions` when reverse-geocode populates `locality`/`pincode` in `NewComplaintPage.jsx`, and map friendly Evidence Integrity check labels (`AI Markers`, `EXIF Consistency`, `C2PA Manifest`) in `OfficerComplaintDetailPage.jsx`. Fix `waitForURL(/\/officer\/dashboard/)` in `frontend/e2e/evidence-gate.spec.js`.
2. **ML Transfer-Learning Upgrade (`Apache-2.0` ONNX Backbone):**
   - Download `onnxmodelzoo/mobilenetv2-12.onnx` (`Apache-2.0`) with pinned SHA-256 verification (`c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5`) into git-ignored `ml/pretrained/`.
   - Extract embeddings via `onnxruntime`, train calibrated classifier + open-set margin rules on `train`/`val`, graft the trained ONNX classification head onto the backbone using `onnx_ml_pb2.py` + `onnxruntime` verification, evaluate once on `test` + `unrelated_eval`, verify 2-vCPU latency & bootstrap CIs.
   - Attempt strict `promote.py` (expect failure until `>=30` real Mysuru photos exist), and with approval use `--pilot-advisory` if all technical gates pass (`is_pilot=True`).
3. **Full Real-Stack E2E (EN + KN, Desktop + `360px`), Mutation Re-Checks & Documentation:**
   - Run Playwright `evidence-gate.spec.js` (no mocks, EN + KN, desktop + `360px`) + `verify_real_stack.py` + real phone false-rejection check (if supplied).
   - Write `docs/TEST_REPORT_EVIDENCE.md` and update `MODEL_CARD.md`, `docs/ML_RETRAINING.md`, `docs/DEPLOYMENT.md`, `README.md`.
   - Final double run of all test suites, linters, production build, and Google-reference gate.

---

## 8. Risks & Decisions Needed From You

1. **Git Repo / Branching:** `mini project/` currently has **no `.git` folder**, and parent `C:/Users/Farhan Pasha/.git` tracks a different project (`voice agent`). Should I run `git init` inside `c:/Users/Farhan Pasha/OneDrive/Documents/mini project` (protected by its existing `.gitignore`) and commit on `wip/evidence-interrupted`, or skip git commits?
2. **Pretrained Backbone Download:** Handcrafted 3x3 edge filters topped out at `0.8431` Macro-F1 / `0.5333` unrelated rejection on 3 classes. Do you approve downloading official `onnxmodelzoo/mobilenetv2-12.onnx` (`Apache-2.0`, SHA-256 verified) locally during training to meet the `>=0.90` Macro-F1 / `>=0.88` garbage recall / `>=0.95` unrelated rejection gates? (No dataset or user images ever leave this machine.)
3. **Real Phone Photos & Model Promotion:** `real_phone/` currently has 0 genuine phone captures (`3` synthetic) and `ml/data/real_world_check/` has `0` photos (`>=30` needed for strict promotion). Can you supply real phone photos before Phase R1 finishes, or if technical gates pass, should we promote with `ml/promote.py --pilot-advisory` (marking officer triage `"Experimental (pilot)"`)?
4. **Error Code Envelope Check:** Currently rejected photos return specific `422` `error.code` values (`SCREENSHOT_REJECTED`, `AI_GENERATED_IMAGE`, `EDITED_IMAGE`, `MESSAGING_FORWARD_REJECTED`, etc.) so EN/KN UI shows specific fix instructions, rather than one generic `error.code = "EVIDENCE_REJECTED"`. Confirm keeping specific error codes (recommended).
5. **Pre-R1 Fix Approval:** Approve proceeding with Phase R1 (repairs, MobileNetV2 ONNX transfer learning, E2E EN/KN + `360px`, final docs & double verification run).
