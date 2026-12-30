# Go-24 Deployment & Map Infrastructure Guide

## OpenStreetMap, Leaflet & Mysuru Place Database Provisioning

Go-24 uses **Leaflet (`1.9.4`)** + **`react-leaflet` (`4.2.1`)** with **OpenStreetMap** raster tiles and a first-party **Mysuru OSM place gazetteer** stored in MongoDB (`go24_complaints.places`). No external commercial mapping or geocoding API keys are required.

### 1. Building / Updating the Mysuru Place Database

Run the one-off Overpass extract script to populate `go24_complaints.places` (filtered strictly inside the Mysuru polygon):

```bash
cd backend
python scripts/build_gazetteer.py --from-cache
# Or refresh directly from Overpass (max once manually per release):
python scripts/build_gazetteer.py --refresh
```

Measure place search coverage against the Mysuru checklist at any time:

```bash
python scripts/gazetteer_coverage_report.py
```

### 2. Frontend Tile Provider Configuration (`frontend/.env`)

Tile URL, attribution, zoom, and subdomains are configured entirely via environment variables so switching from OSM pilot tiles to another provider requires zero code changes:

- `VITE_MAP_TILE_URL=https://tile.openstreetmap.org/{z}/{x}/{y}.png`
- `VITE_MAP_ATTRIBUTION=&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors`
- `VITE_MAP_MAX_ZOOM=19`
- `VITE_MAP_SUBDOMAINS=` (optional comma-separated subdomains, e.g. `a,b,c`)

> **Tile Usage & Referrer Policy:** OpenStreetMap standard tiles require a valid `Referer` header and disallow bulk/offline scraping or excessive traffic. Go-24 sets `Referrer-Policy: strict-origin-when-cross-origin` globally and on the Leaflet tile layer so OSM receives only the origin (`https://your-domain.gov.in`) and never tracking IDs. Update `frontend/index.html` `img-src` CSP if you switch to a custom tile CDN domain.

### 3. Backend Search & Geocoding Environment (`backend/.env`)

- `PLACE_SEARCH_RATE_LIMIT_PER_MIN=60`
- `REVERSE_GEOCODE_RATE_LIMIT_PER_MIN=30`
- `PHOTON_ENABLED=false` (optional Photon fallback; off by default)
- `PHOTON_BASE_URL=https://photon.komoot.io`
- `NOMINATIM_REVERSE_ENABLED=false` (optional server-side reverse lookup fallback; off by default, globally locked to `<= 1 req/s`)
- `GEOCODER_USER_AGENT=Go24-Mysuru/0.2`
- `GEOCODER_CONTACT_EMAIL=support@go24.in` (required whenever optional Nominatim/Photon fallbacks are enabled)

## Local AI Vision Model Serving & Operations

Go-24 runs vision triage locally inside the FastAPI process using CPU `onnxruntime` with zero PyTorch dependency in production:

### Environment Variables
- `AI_ENABLED=true`
- `AI_PROVIDER=local` (`local`, `fake`, `gemini`, or `off`)
- `AI_MODEL_DIR=models/current` (directory containing `model.onnx` and `manifest.json`)
- `AI_LOCAL_MAX_CONCURRENCY=2`, `AI_LOCAL_MAX_QUEUE=16`, `AI_LOCAL_TIMEOUT_SECONDS=5`
- `AI_CATEGORY_MISMATCH_THRESHOLD=` (optional override; defaults to `manifest.json` calibrated threshold, then `0.7`)

### Provisioning & Security Verification
1. Only deploy a model promoted via `python ml/promote.py --export-dir ml/exports/<version> --dest-dir backend/models/current` (which refuses exit if quality/latency/memory gates fail).
2. At startup, `LocalVisionProvider` verifies `model.onnx` against `manifest.json` `onnx_sha256` before initializing `onnxruntime.InferenceSession`. Hash mismatch or missing files refuse loading cleanly and mark incoming complaints `ai.status = "skipped"` without blocking submissions.
3. Verify readiness via `GET /readyz` -> `ai.model_loaded == true` and expected `ai.model_version` (no filesystem paths are returned).

### Monitoring & Rollback
- Run `python ml/monitor_report.py --days 30` to inspect prediction class balance, mismatch flag rate, skipped/failed counts, and officer agreement rates (`ai_feedback` collection).
- **Safe Rollback:** Set `AI_PROVIDER=off` (instant skip with zero downtime), restore the previous `backend/models/` snapshot, or set `AI_PROVIDER=gemini` with `GEMINI_API_KEY` if external triage is desired and reflected in `/privacy`.
- **Feedback Retraining:** Follow `docs/ML_RETRAINING.md`; only complaints matching legally approved `privacy_policy_version` values may be exported via `ml/data/export_feedback.py`.
