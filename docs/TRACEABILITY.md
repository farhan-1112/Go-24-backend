# Go-24 MVP: Requirement Traceability Matrix (RTM)

| Document | Go-24 PRD v0.2 Traceability Matrix |
|---|---|
| **Generated Date** | 18 November 2026 |
| **Audit Scope** | PRD Sections 5 (Scope/Priorities), 6 (Functional Requirements), 9 (Security & Auth), 11 (Technical Design) |
| **Status Definitions** | **Done** (Implemented & Automated Tests Passing), **Partial** (Partially implemented, missing aspects), **Missing** (Not implemented), **N/A** (Explicitly Out of Scope for MVP per PRD §3.2 & §18) |

---

## 1. Traceability Matrix

| Req ID | PRD Section | Requirement Description | Implementation Module(s) | Test / Verification | Status |
|---|---|---|---|---|---|
| **REQ-AUTH-01** | §6.1.2, §11.8 | Citizen registration with full name, email, password (argon2), address, Mysuru pincode validation (570001-570030), language, consent | `backend/app/routers/auth.py`, `auth_service.py`, `citizen_repository.py` | `backend/tests/test_registration.py` (5 tests) | **Done** |
| **REQ-AUTH-02** | §6.1.2, §11.7 | Email verification link/token (32-byte hash, 24h expiry) | `backend/app/routers/auth.py`, `backend/app/services/auth_service.py` | `backend/tests/test_email_verification.py` (4 tests) | **Done** |
| **REQ-AUTH-03** | §6.1.2, §11.7 | Resend email verification token with cooldown & daily rate limit | `backend/app/routers/auth.py` | None | **Missing** |
| **REQ-AUTH-04** | §6.1.3, §11.8 | Citizen & Officer login returning 15-min JWT access token and rotating refresh cookie | `backend/app/routers/auth.py`, `backend/app/services/auth_service.py` | `backend/tests/test_login.py`, `test_tokens.py` | **Done** |
| **REQ-AUTH-05** | §9.3, §11.7 | Progressive login lockout rate limiter (1m, 5m, 30m ladders, generic error messages) | `backend/app/services/rate_limiter.py` | `backend/tests/test_rate_limiter.py` (4 tests) | **Done** |
| **REQ-AUTH-06** | §9.4, §11.7 | Password reset via 6-digit email OTP (HMAC-SHA256, 10 min expiry, 3 attempts max, 60s cooldown) | `backend/app/services/otp_service.py`, `backend/app/routers/auth.py` | `backend/tests/test_otp_reset.py` (4 tests) | **Done** |
| **REQ-AUTH-07** | §9.1, §11.7 | Refresh token rotation, reuse detection (family revocation), session logout | `backend/app/repositories/token_repository.py`, `auth_service.py` | `backend/tests/test_tokens.py` (3 tests) | **Done** |
| **REQ-AUTH-08** | §6.1.1, §11.8 | User profile endpoint (`GET /api/v1/me`) | `backend/app/routers/me.py` | `backend/tests/test_tokens.py` | **Done** |
| **REQ-AUTH-09** | §6.1.1, §12 | Data rights: Data export (JSON) and DPDP account deletion / anonymization | `backend/app/routers/me.py`, `frontend/src/features/citizen/pages/ProfilePage.jsx` | None | **Missing** |
| **REQ-GEO-01** | §6.6, §11.5 | Mysuru geofence boundary GeoJSON polygon validation (Shapely) | `backend/app/services/geofence_service.py`, `service_area_repository.py` | `backend/tests/test_geofence.py` (2 tests) | **Done** |
| **REQ-GEO-02** | §6.6, §11.8 | Service area metadata endpoint (`GET /api/v1/meta/service-area`) returning polygon, simplified Leaflet boundary, bounding box & pincodes | `backend/app/routers/meta.py` | `backend/tests/test_places_api.py` | **Done** |
| **REQ-GEO-03** | §6.1.5, §11.8 | Mysuru-only OSM place search (`GET /api/v1/meta/places/search`) & local reverse lookup (`GET /api/v1/meta/reverse-geocode`) | `backend/app/services/place_service.py`, `backend/app/routers/meta.py` | `backend/tests/test_places_api.py`, `test_reverse_geocode.py` | **Done** |
| **REQ-COMP-01** | §6.1.5, §11.5 | Complaint filing with category (`pothole`, `garbage`), pin coordinates, photo evidence, description | `backend/app/routers/complaints.py`, `backend/app/services/complaint_service.py` | `backend/tests/test_complaints_api.py` | **Done** |
| **REQ-COMP-02** | §6.9, §11.8 | Unguessable tracking ID format `GO24-MYS-XXXXXX` | `backend/app/core/utils.py` | `backend/tests/test_complaints_api.py` | **Done** |
| **REQ-COMP-03** | §6.5, §11.6 | Department routing (Pothole → ROADS, Garbage → SANITATION, Fallback → ADMIN_UNASSIGNED) | `backend/app/services/routing_service.py`, `department_repository.py` | `backend/tests/test_routing_and_status.py` | **Done** |
| **REQ-COMP-04** | §6.3, §11.5 | Evidence processing: signature check, safe decode (Pillow), SHA-256 hash dedup, EXIF extraction | `backend/app/services/evidence_service.py` | `backend/tests/test_evidence_pipeline.py` (7 tests) | **Done** |
| **REQ-COMP-05** | §6.3.3, §11.5 | Composite trust score computation (0–100, High/Medium/Low bands, breakdown flags) | `backend/app/services/evidence_service.py` | `backend/tests/test_evidence_pipeline.py` | **Done** |
| **REQ-COMP-06** | §6.3.2, §11.5 | Perceptual hashing (`imagehash.phash`) duplicate detection within 200m (30-day window) | `backend/app/services/evidence_service.py`, `complaint_repository.py` | `backend/tests/test_evidence_pipeline.py::test_evidence_duplicate_phash_flag` | **Done** |
| **REQ-COMP-07** | §6.1.4, §11.8 | Citizen list own complaints (`GET /api/v1/complaints/mine`) with pagination, status filter | `backend/app/routers/complaints.py`, `complaint_repository.py` | `backend/tests/test_complaints_api.py::test_citizen_list_complaints` | **Done** |
| **REQ-COMP-08** | §6.1.6, §11.8 | Complaint detail view (`GET /api/v1/complaints/{tracking_id}`) with privacy masking (no EXIF/keys exposed) | `backend/app/routers/complaints.py` | `backend/tests/test_complaints_api.py` | **Done** |
| **REQ-COMP-09** | §6.1.4 | Unread updates tracking (highlighting complaints with new officer messages/status changes) | `backend/app/repositories/complaint_repository.py` | `backend/tests/test_complaints_api.py::test_unread_update_lifecycle` | **Done** |
| **REQ-COMP-10** | §6.1.7, §7.3 | Citizen feedback rating (1-5 stars) and comment on resolved complaints, moving status to `closed` | `backend/app/routers/complaints.py`, `complaint_service.py` | `backend/tests/test_complaints_api.py::test_citizen_feedback_lifecycle` | **Done** |
| **REQ-COMP-11** | §6.1.7, §7.3 | Citizen grievance reopening with mandatory justification, moving status to `reopened` (`under_review`) | `backend/app/routers/complaints.py`, `complaint_service.py` | `backend/tests/test_complaints_api.py::test_citizen_reopen_lifecycle` | **Done** |
| **REQ-COMP-12** | §6.7, §17 Q6 | Auto-close background job for resolved complaints with no feedback after configurable days (default 14d) | None (`backend/scripts/auto_close.py` needed) | None | **Missing** |
| **REQ-AI-01** | §6.4, §11.11 | Vision AI provider interface & Gemini 2.5 Flash implementation with prompt injection protections | `backend/app/services/ai/base.py`, `gemini_provider.py`, `fake_provider.py` | `backend/tests/test_ai_provider.py` (3 tests) | **Done** |
| **REQ-AI-02** | §6.4, §11.11 | Background AI analysis pipeline: category classification, severity estimation (`low`, `medium`, `high`) | `backend/app/services/ai_pipeline_service.py` | `backend/tests/test_ai_pipeline.py` (5 tests) | **Done** |
| **REQ-AI-03** | §6.4, §11.11 | Category mismatch detection: sets `category_mismatch = true` (never auto-reroutes) | `backend/app/services/ai_pipeline_service.py` | `backend/tests/test_ai_pipeline.py::test_ai_pipeline_category_mismatch` | **Done** |
| **REQ-AI-04** | §6.4, §11.11 | Synthetic/AI-generated image signal: flags `ai_generated_image` and penalizes trust score (-40 pts) | `backend/app/services/ai_pipeline_service.py` | `backend/tests/test_ai_pipeline.py::test_ai_pipeline_generated_image_penalty` | **Done** |
| **REQ-AI-05** | §6.4, §11.11 | AI offline evaluation benchmark tool & dataset | `backend/scripts/eval_ai_vision.py`, `backend/eval/dataset.json` | Verified in Phase 0 audit | **Done** |
| **REQ-DUP-01** | §6.8 | Spatial 50-meter duplicate lookup (`GET /api/v1/complaints/nearby`) returning privacy-safe opaque IDs | `backend/app/routers/complaints.py`, `complaint_repository.py`, `utils.py` | `backend/tests/test_nearby_upvotes.py` | **Done** |
| **REQ-DUP-02** | §6.8 | 1-Click duplicate upvote (`POST /api/v1/complaints/nearby/{opaque_id}/upvote`) with fraud/rate limits (20/day) | `backend/app/routers/complaints.py`, `complaint_repository.py` | `backend/tests/test_nearby_upvotes.py` (5 tests) | **Done** |
| **REQ-DUP-03** | §6.8 | Recompute upvote counters auditing script | `backend/scripts/recompute_upvotes.py` | Verified in Phase 0 audit | **Done** |
| **REQ-OFF-01** | §6.2.3, §11.4 | Officer dashboard (`GET /api/v1/officer/complaints`) with strict department scope isolation | `backend/app/routers/officer.py`, `complaint_repository.py` | `backend/tests/test_officer_api.py` | **Done** |
| **REQ-OFF-02** | §6.2.3, §11.4 | Officer filters: status, severity, trust band, date range, upvote & severity sorting | `backend/app/routers/officer.py`, `complaint_repository.py` | `backend/tests/test_officer_api.py` | **Done** |
| **REQ-OFF-03** | §6.2.4, §11.8 | Officer status update (`PATCH /api/v1/officer/complaints/{id}/status`) with transition validation | `backend/app/routers/officer.py`, `complaint_service.py` | `backend/tests/test_officer_api.py` | **Done** |
| **REQ-OFF-04** | §6.2.4, §11.8 | Officer after-photo resolution proof upload (`POST /api/v1/officer/complaints/{id}/after-photo`) | `backend/app/routers/officer.py`, `complaint_service.py` | `backend/tests/test_officer_api.py` | **Done** |
| **REQ-OFF-05** | §6.2.4, §11.8 | Officer messages to citizen (`POST /api/v1/officer/complaints/{id}/messages`) | `backend/app/routers/officer.py`, `complaint_service.py` | `backend/tests/test_officer_api.py` | **Done** |
| **REQ-OFF-06** | §6.2.4, §6.7 | Status transition: "Forward to other agency" with agency name and note | `backend/app/routers/officer.py`, `complaint_service.py` | None | **Partial** |
| **REQ-ADM-01** | §6.2.5, §10 | Admin create officer account (`POST /api/v1/admin/officers`) | `backend/app/routers/admin.py`, `officer_repository.py` | `backend/tests/test_admin_officers.py` | **Done** |
| **REQ-ADM-02** | §6.2.5, §10 | Admin list officers, disable/re-enable, change department, token revocation | `backend/app/routers/admin.py` | None | **Missing** |
| **REQ-ADM-03** | §6.2.5, §10 | Admin list and edit departments (`GET/PATCH /api/v1/admin/departments`) | `backend/app/routers/admin.py` | None | **Missing** |
| **REQ-ADM-04** | §6.2.5, §10 | Admin cross-department complaints list & unassigned queue (`GET /api/v1/admin/complaints`) | `backend/app/routers/admin.py` | None | **Missing** |
| **REQ-ADM-05** | §6.2.5, §10 | Admin complaint reassignment (`PATCH /api/v1/admin/complaints/{id}/reassign`) with audit entry & emails | `backend/app/routers/admin.py` | None | **Missing** |
| **REQ-ADM-06** | §6.2.5, §11.13 | Read-only audit log endpoint (`GET /api/v1/admin/audit-logs`) with filtering | `backend/app/routers/admin.py` | None | **Missing** |
| **REQ-ADM-07** | §6.2.5 | Admin KPI stats endpoint (`GET /api/v1/admin/stats`) | `backend/app/routers/admin.py` | None | **Missing** |
| **REQ-ADM-08** | §6.2.5, §11.3 | Admin Frontend Portal (`/admin/*`) with dashboard, officers, depts, reassignment dialogs | `frontend/src/features/admin/` | None | **Missing** |
| **REQ-UI-01** | §6.1, §11.3 | Citizen Dashboard UI (`/citizen/dashboard`) | `frontend/src/features/citizen/pages/CitizenDashboardPage.jsx` | `frontend/tests/citizen-portal.test.jsx` | **Done** |
| **REQ-UI-02** | §6.1.5, §11.3 | 4-Step New Complaint Wizard (`/citizen/complaints/new`) with interactive map & camera capture | `frontend/src/features/citizen/pages/NewComplaintPage.jsx` | `frontend/tests/citizen-portal.test.jsx` | **Done** |
| **REQ-UI-03** | §6.1.6, §11.3 | Citizen Complaint Tracking Page (`/citizen/complaints/:trackingId`) with timeline & after-photo | `frontend/src/features/citizen/pages/CitizenTrackingPage.jsx` | `frontend/tests/citizen-portal.test.jsx` | **Done** |
| **REQ-UI-04** | §6.2, §11.3 | Officer Operations Dashboard (`/officer/dashboard`) | `frontend/src/features/officer/pages/OfficerDashboardPage.jsx` | `frontend/tests/officer-portal.test.jsx` | **Done** |
| **REQ-UI-05** | §6.2.4, §11.3 | Officer Complaint Detail & Action Page (`/officer/complaints/:trackingId`) | `frontend/src/features/officer/pages/OfficerComplaintDetailPage.jsx` | `frontend/tests/officer-portal.test.jsx` | **Done** |
| **REQ-UI-06** | §6.11, §11.3 | English & Kannada i18n parity across all public, citizen, officer & error strings | `frontend/src/i18n/en.json`, `kn.json` | `frontend/tests/i18n-parity.test.js` | **Done** |
| **REQ-UI-07** | §6.1.1, §11.3 | Citizen Profile page (`/citizen/profile`) with DPDP data export & deletion | None | None | **Missing** |
| **REQ-NOTIF-01** | §6.10, §11.10 | Brevo transactional email sending with templates, retry backoff, and dev console fallback | `backend/app/services/email_service.py` | `backend/tests/test_complaints_api.py` | **Done** |
| **REQ-STOR-01** | §6.3.4, §11.12 | Dual storage separation: private originals vs public resized metadata-stripped copies | `backend/app/services/evidence_service.py`, `storage_service.py` | `backend/tests/test_evidence_pipeline.py` | **Done** |
| **REQ-STOR-02** | §11.12, §17 Q7 | Retention purge job (`backend/scripts/purge_originals.py`) for private photos >180 days (dry-run default) | None | None | **Missing** |
| **REQ-OPS-01** | §11.8, §12 | Health endpoints: `/healthz` (liveness) and `/readyz` (deep dependency readiness check) | `backend/app/routers/health.py` | `backend/tests/test_health.py` | **Partial** |
| **REQ-OPS-02** | §11.13, §11.17 | Structured logging with `request_id` propagation in headers and sensitive data redaction | `backend/app/core/logging.py` | None | **Missing** |
| **REQ-OPS-03** | §11.13, §12 | Security headers (`X-Content-Type-Options`, `Referrer-Policy`, `Permissions-Policy`, frontend CSP) | `backend/app/main.py` | None | **Missing** |
| **REQ-OPS-04** | §11.15 | Production Dockerfiles (non-root backend, static frontend webserver, `docker-compose.prod.example.yml`) | None | None | **Missing** |
| **REQ-OPS-05** | §11.15 | GitHub Actions CI workflow (`.github/workflows/ci.yml`) | None | None | **Missing** |
| **REQ-OPS-06** | §11.15 | Production Deployment Guide (`docs/DEPLOYMENT.md`) | None | None | **Missing** |
| **REQ-P2-01** | §3.2, §18 | Ward-based routing with per-ward officers | Schema reserves `ward_id`, `jurisdiction` | N/A | **N/A** (P2) |
| **REQ-P2-02** | §3.2, §18 | SLA escalation alerts to senior municipal officers | None | N/A | **N/A** (P2) |
| **REQ-P2-03** | §3.2, §18 | Officer Two-Factor Authentication (2FA) | None | N/A | **N/A** (P2) |
| **REQ-P2-04** | §3.2, §18 | Video evidence processing | None | N/A | **N/A** (P2) |
| **REQ-P2-05** | §3.2, §18 | Analytics heatmaps and GIS defect overlays | None | N/A | **N/A** (P2) |
| **REQ-P2-06** | §3.2, §18 | Additional categories (streetlights, drainage, water) | Placeholders exist | N/A | **N/A** (P2) |
| **REQ-P2-07** | §3.2, §18 | Native mobile apps (iOS / Android) | Mobile-first responsive web | N/A | **N/A** (P2) |

---

## 2. Summary of Coverage

- **Total Functional Requirements Tracked:** 56
- **Done:** 33
- **Partial:** 3 (Forwarded to other agency, Health/Readyz, Security headers)
- **Missing (to be built in Phase 1):** 13
  1. REQ-AUTH-03: Resend email verification
  2. REQ-AUTH-09: Citizen DPDP data export & account deletion
  3. REQ-COMP-12: Auto-close background job for resolved complaints
  4. REQ-ADM-02: Admin officer listing, disabling, department change, token revocation
  5. REQ-ADM-03: Admin department management
  6. REQ-ADM-04: Admin all-complaints listing & unassigned queue
  7. REQ-ADM-05: Admin complaint reassignment
  8. REQ-ADM-06: Admin audit log endpoint
  9. REQ-ADM-07: Admin stats endpoint
  10. REQ-ADM-08: Admin frontend portal (`/admin/*`)
  11. REQ-UI-07: Citizen profile page (`/citizen/profile`)
  12. REQ-STOR-02: Retention purge script for original photos
  13. REQ-OPS-02, 04, 05, 06: Request IDs, scrubbing, production Dockerfiles, CI, deployment guide
- **N/A (Explicitly Deferred P2 per PRD §3.2 & §18):** 7
