# Go-24 Intelligent Duplicate Complaint Detection & Civic Issue Clustering — Architecture

**Generated:** 2026-12-30  
**Stack Adaptation:** Go-24 runs **React + Vite (`frontend/`)** and **Python FastAPI + MongoDB (`backend/`)** (no Node.js/Express server). All AI embedding, geospatial, clustering, and master-complaint services live modularly under `backend/app/services/clustering/`.

---

## 1. Existing Architecture Inspected
- **Complaint creation:** `ComplaintService.create_complaint()` (`backend/app/services/complaint_service.py`) saves the complaint in `go24_complaints.complaints` with GeoJSON `location` (`[lng, lat]`, `2dsphere` index), `tracking_id`, `citizen_id`, `category`, `department_code`, `evidence[0].key_public`, then queues background emails and `ai_pipeline.run_ai_analysis_task(tracking_id)`.
- **Geospatial helper:** `haversine_distance_meters()` in `backend/app/core/utils.py`.
- **Pretrained CNN:** `backend/ai/ml/pretrained/mobilenetv2-12.onnx` (Apache-2.0) — penultimate tensor `472` extracts **1280-dim** general visual features (NOT the classification head!).
- **Frontend mapping:** `leaflet 1.9.4` + `react-leaflet 4.2.1` already installed in `frontend/package.json`.
- **Text embeddings:** `sentence_transformers` is not installed locally; engine supports `all-MiniLM-L6-v2` automatically when present and uses a local, zero-network civic synonym + token/char n-gram cosine similarity engine by default.

## 2. MongoDB Collections (Additive — Zero Breaking Changes)
1. `complaints` (existing, extended lazily with `master_complaint_id` reference only — original records preserved!)
2. `master_complaints` (`master_complaint_id` unique, `representative_location` `2dsphere` `[lng, lat]`, `associated_complaint_ids`, `unique_citizen_ids`, `total_report_count`, `unique_reporting_citizen_count`, `current_status`, `responsible_department`, etc.)
3. `duplicate_detection_results` (`tracking_id` unique, `outcome`: `high_confidence_match | possible_match | new_issue`, scores breakdown, `review_status`)
4. `complaint_embeddings` (`tracking_id` unique, cached 1280-dim MobileNetV2-12 image embedding + metadata + text metadata)
5. `duplicate_review_history` (append-only audit trail for `confirm`, `reject`, `merge`, `separate`, `status_update`)

## 3. Matching & Anti-Chaining Safeguards
- **Initial configurable weights:** Image `0.40`, GPS `0.30`, Text `0.20`, Category `0.10`.
- **Hard rules (never violated):**
  - Incompatible categories (`pothole` vs `garbage`) → score capped, NEVER merged.
  - GPS-only within `20 m` (weak image + weak text) → NEVER auto-merged.
  - Image-only without spatial proximity → NEVER auto-merged.
  - Generic descriptions (`"road problem"`) contribute near-zero semantic weight.
  - Hybrid DBSCAN/graph clustering validates every member against the cluster centroid/representative to prevent `A~B, B~C, A!~C` chaining.
  - Unique citizens are counted strictly by distinct authenticated `citizen_id` (and explicitly distinguished from estimated affected population).
