# Go-24: Product Requirements Document (MVP)

| | |
|---|---|
| **Product** | Go-24, AI-powered civic complaint management system |
| **Version** | 0.2 (adds full technical design) |
| **Date** | 13 November 2026 |
| **Service area** | Mysuru, Karnataka, India (single city) |
| **Platform** | Responsive website (mobile first) |
| **Status** | Draft for review |

**Changes in v0.2**
- Section 11 (Technical Design) is new and detailed: architecture, repo layout, frontend and backend design, evidence pipeline, trust score algorithm, auth and rate limiting, email, AI service, API contracts, database indexes, environments, deployment, testing and observability.
- Evidence capture rules corrected (see 6.3.1 and 11.5): canvas-based capture and client-side compression can strip EXIF, so the design now uses the native camera input, EXIF-preserving compression, and server-side extraction from the original.
- Section 12 (Non-functional requirements) now has measurable targets.

---

## 1. Overview

Go-24 lets citizens of Mysuru report civic problems with photo evidence, track them with a unique ID, and see when an officer acts. Officers receive complaints in a dashboard and by email, update the status, and message the citizen. Both portals read and write the same backend, so every update appears on both sides.

**MVP focus: two problem types only**
1. Road potholes → Roads department
2. Garbage collection → Sanitation department

## 2. Problem Statement

- Citizens have no simple, transparent way to report civic issues and see what happened afterwards.
- Complaints without proof are hard for officers to verify and prioritise.
- Officers get duplicates, false reports and no clear view of status or workload.
- Citizens lose trust when reports disappear without a response.

## 3. Goals and Non-Goals

### 3.1 Goals (MVP)
- G1. A citizen can file a verified complaint (category, map pin, photo) in under 2 minutes.
- G2. The complaint is routed automatically to the correct department by category.
- G3. Evidence is checked with metadata and live-capture signals and given a trust score.
- G4. Citizen and officer portals stay linked: every officer action is visible to the citizen, and every new complaint reaches the officer by portal and email.
- G5. The citizen gets a tracking ID, a status timeline, and can give feedback after resolution.
- G6. The product works in English and Kannada.

### 3.2 Non-Goals (MVP)
- Cities other than Mysuru.
- Categories other than pothole and garbage.
- Video evidence.
- Ward-level routing and real per-ward officers (fields are reserved).
- Native mobile apps.
- Replying to complaints by email (officers act in the portal).
- SLA escalation, officer 2FA, analytics heatmaps.

## 4. Users and Roles

| Role | Description | Created by |
|---|---|---|
| **Citizen** | Mysuru resident who reports and tracks complaints | Self-registration with email verification |
| **Officer** | Department staff who review and act on complaints | Admin only |
| **Admin** | Product owner or operator; manages officers, departments, reassignment | Seeded manually |

**Persona: Citizen (Asha, 32, Udayagiri).** Uses a phone, prefers Kannada, wants proof that her report was received and acted on.

**Persona: Roads Officer (Ravi).** Handles many reports, needs filters, evidence quality signals and a clear status workflow.

## 5. Scope Summary and Priorities

**P0 (must have)**
- Citizen registration, login, email verification, JWT auth with role-based access
- Login rate limiter and email OTP password reset
- Mysuru geofence and Mysuru pincode validation
- Complaint form: category, map pin, photo evidence
- Category → department routing (two department emails)
- Evidence trust score (EXIF, live capture, geolocation, duplicate hash)
- Status workflow, status history, tracking ID
- Emails to department and citizen (Brevo)
- Officer dashboard (department-scoped, with filters), citizen dashboard and tracking page
- English and Kannada UI

**P1 (should have)**
- After-photo on resolution; citizen feedback and reopen
- Duplicate detection and upvotes
- AI photo check (category match and severity)
- Admin reassign and "Forward to other agency"

**P2 (later)**
- Ward-based routing, SLA escalation, officer 2FA, video evidence, heatmaps, more categories and cities

## 6. Functional Requirements

### 6.1 Citizen Portal

#### 6.1.1 Pages
Home, Register, Verify Email, Login, Forgot Password, Dashboard, New Complaint, Complaint Details / Tracking, Feedback, Profile.

#### 6.1.2 Registration
| Field | Rules |
|---|---|
| Full name | Required, 2-80 characters |
| Email | Required, unique, verified by link or OTP |
| Password | Required, minimum 8 characters, mixed character types, hashed with argon2 |
| Gender | **Optional** (collect only what is needed under the DPDP Act) |
| Address | Required, Google Places Autocomplete restricted to Mysuru |
| City | Fixed to Mysuru, read-only |
| Pincode | Required, 6 digits, validated against a Mysuru pincode allow-list in the database |
| Preferred language | English or Kannada |
| Consent | Mandatory checkbox with link to privacy policy |

Acceptance criteria
- AC1. An account cannot log in until the email is verified.
- AC2. A pincode outside the allow-list is rejected with a clear message.
- AC3. Duplicate email returns a generic, non-enumerating message where possible.

#### 6.1.3 Login
- Fields: email and password.
- Error message is always "Invalid email or password".
- Rate limiting as in section 9.3.

#### 6.1.4 Citizen Dashboard
- List of own complaints with tracking ID, category, status, date.
- Filter by status and date; search by tracking ID.
- Counters: total, in progress, resolved.
- Unread update indicator for officer messages and status changes.

#### 6.1.5 New Complaint
1. Select category: Pothole or Garbage.
2. Drop a pin on the map (Google Maps restricted to Mysuru bounds). Locality, pincode and city are filled by reverse geocoding.
3. Capture a photo (see 6.3). Optional short description in English or Kannada (max 500 characters).
4. Review and submit.
5. Receive a tracking ID on screen and by email.

Acceptance criteria
- AC1. Pin outside the Mysuru geofence blocks submission: "Go-24 currently serves Mysuru only".
- AC2. Photo is mandatory; only jpg, png, webp accepted; size limit enforced.
- AC3. A per-user daily complaint cap applies (default 10, configurable).
- AC4. A failed email never fails the submission.

#### 6.1.6 Tracking Page
- Tracking ID, category, department, location on map, evidence thumbnail (metadata-stripped copy).
- Status timeline built from `status_history`.
- Officer messages thread and the after-photo when resolved.
- Updates by polling every 15-30 seconds (SSE later).

#### 6.1.7 Feedback and Reopen (P1)
- Allowed once, only after status = Resolved, only by the complaint owner.
- Rating 1-5, optional comment, and a "Not fixed, reopen" option that moves the status to Reopened.

### 6.2 Officer Portal

#### 6.2.1 Pages
Login, Forgot Password, Dashboard, Complaint Details.

#### 6.2.2 Login
- Email and password; same rate limiter as citizens.
- Officers are created by the admin and linked to one department. No self-registration.

#### 6.2.3 Dashboard
- Shows only complaints of the officer's own department (enforced in backend queries).
- Filters: date and time range (IST day boundaries), status, severity, trust level, locality, pincode.
- Search by tracking ID; sort by newest, severity, upvote count; pagination.
- Badges: "Unverified evidence", "Category mismatch", "Duplicate of GO24-...".

#### 6.2.4 Complaint Details and Actions
Officer can:
- Change status: **Under Review, In Progress, Resolved, Rejected (reason required)**, and (P1) **Forwarded to other agency**.
- Send a message to the citizen (visible in the portal and emailed).
- Upload an after-photo (required to mark Resolved in P1).
- Mark a complaint as false or spam.

Acceptance criteria
- AC1. Each action writes an entry to `status_history` (who, when, from, to, note).
- AC2. The citizen sees the update in the portal and receives an email.
- AC3. An officer cannot read or change another department's complaints (HTTP 403).

#### 6.2.5 Admin Functions (minimal for MVP)
- Create and disable officers; assign department.
- Edit departments (name, email, active flag).
- Reassign a complaint to another department.
- View the unassigned bucket (fallback).

### 6.3 Evidence Capture and Validation

**Principle:** EXIF metadata is a signal, not proof. The system produces a **trust score** and the officer makes the final decision.

#### 6.3.1 Capture rules
- Primary method: native camera input (`<input type="file" accept="image/*" capture="environment">`). Photos taken this way keep device EXIF (make, model, time). On mobile the user may still choose from the gallery, so this is a nudge, not enforcement.
- At the moment the photo is chosen, the client reads the browser Geolocation API (`lat, lng, accuracy`) and sends it with the upload.
- Images drawn to a canvas (for example via `getUserMedia`) lose EXIF. If an in-page camera is added later, those photos are marked `capture_method = "web_camera"` and rely on browser geolocation and server time instead of EXIF.
- Accept photos only (jpg, png, webp). Videos, screenshots and downloaded images are not accepted in the MVP.
- Compress on the client to about 1-2 MB using a library that **preserves EXIF**, and let the server extract EXIF from the uploaded file. If EXIF preservation fails on a device, the photo is accepted with a lower trust score.
- Validate file type by file signature, not extension.
- Server time is the source of truth. Store timestamps in UTC and display in IST.

#### 6.3.2 Metadata extracted
Capture date and time, GPS coordinates, device make and model, image dimensions, software tag, presence of C2PA content credentials, perceptual hash (pHash), SHA-256.

#### 6.3.3 Trust score signals
| Signal | Effect |
|---|---|
| EXIF time within 30 minutes of server upload time | + |
| EXIF GPS within about 100 m of the map pin | + |
| Browser geolocation within about 100 m of the pin | + |
| Camera make and model present | + |
| EXIF GPS or browser location outside Mysuru | − (flag) |
| No EXIF at all | − |
| Editing software tag, social-media signature, or screenshot dimensions | − |
| Duplicate pHash from another complaint | − (flag) |
| C2PA indicates AI generation | strong − (flag) |
| C2PA absent | neutral |

Outcome bands: High, Medium, Low. Low is shown to the officer as "Unverified". Hard blocks are limited to: invalid file type, pin outside Mysuru, and an exact duplicate (same SHA-256) by the same user.

#### 6.3.4 Privacy
- Original photo (with GPS) is kept in a private bucket for verification only.
- A metadata-stripped, resized copy is served to officers and citizens.

### 6.4 AI Features

| Feature | Priority | Behaviour |
|---|---|---|
| Category match | P1 | Vision model checks whether the photo shows a pothole or garbage. Mismatch sets `category_mismatch = true`; the complaint is **not** silently rerouted. |
| Severity estimate | P1 | Low, Medium or High, shown to officers and used for sorting. |
| AI-generated image signal | P1 | One input to the trust score, never the sole reason to reject. |

Requirements
- Store output with confidence and model version.
- AI failure or timeout must not block submission; the complaint proceeds with "AI check pending".
- Evaluate on real Mysuru photos before launch.

### 6.5 Department Routing

Flow
1. Citizen chooses a category.
2. Backend maps category → department from the `departments` collection (no hard-coded emails).
3. Backend reverse-geocodes the pin and stores locality, pincode and city.
4. Complaint is saved with `department_id`; an email is queued to the department address.

| Code | Name | Category | Email |
|---|---|---|---|
| ROADS | Roads & Potholes (Mysuru) | pothole | test inbox 1 (replace later) |
| SANITATION | Garbage Collection (Mysuru) | garbage | test inbox 2 (replace later) |
| ADMIN_UNASSIGNED | Fallback bucket | any | admin inbox |

Rules
- Routing depends on **category**, not place name.
- Missing or inactive department → ADMIN_UNASSIGNED.
- `jurisdiction` and `ward_id` fields exist now (empty in MVP) so ward routing and "Forward to other agency" can be added without migration.

### 6.6 Geofence (Mysuru)
- Mysuru boundary stored as a GeoJSON polygon in `service_areas`.
- Pin, EXIF GPS and browser geolocation are each checked against it.
- Pin outside → block. EXIF or browser outside → lower trust score and flag.
- Map UI restricted to Mysuru bounds; Places Autocomplete biased to Mysuru.

### 6.7 Complaint Status Workflow

```
Submitted → Under Review → In Progress → Resolved → Closed
                 │              │            │
                 └→ Rejected    └→ Forwarded └→ Reopened (citizen feedback) → Under Review
```

- `Rejected` requires a reason. `Resolved` requires an after-photo (P1).
- `Closed` is set after feedback or automatically after a configurable number of days.
- Every transition is stored in `status_history`.

### 6.8 Duplicate Handling (P1)
- A new complaint within about 50 m, same category and department, and still open, is linked to the existing one or offered as an upvote.
- Upvote count feeds officer priority.

### 6.9 Tracking ID
- Format `GO24-MYS-XXXXXX`, random and unguessable (not sequential), with no personal data. Uses an unambiguous alphabet (no 0, O, 1, I).

### 6.10 Notifications (Brevo)

| Trigger | Recipient | Content |
|---|---|---|
| Complaint created | Department email | Tracking ID, category, locality, map link, photo link, trust score, severity, link to officer portal |
| Complaint created | Citizen | Tracking ID and tracking link |
| Status change | Citizen | New status and note |
| Officer message | Citizen | Message text and link |
| Email verification and OTP | Citizen / Officer | Code or link |

- Sent asynchronously with logging and retry; email failure never fails a request.
- English and Kannada templates based on user preference.
- Replies by email do not update status in the MVP.

### 6.11 Internationalisation
- English and Kannada via `react-i18next` from day one; status names, errors, emails and labels are translatable.
- Kannada-supporting font (for example Noto Sans Kannada). User-entered text stays as typed.

## 7. User Flows

### 7.1 Citizen files a complaint
```
Login → New Complaint → choose category → drop pin (geofence check)
→ take photo (native camera) + browser location read → submit
→ backend: validate file, extract EXIF, trust score, pHash, (AI check),
  reverse-geocode, route to department, save, generate tracking ID
→ queue emails (department + citizen) → citizen sees tracking ID
```

### 7.2 Officer acts
```
Officer logs in → dashboard (own department, filters) → opens complaint
→ reviews evidence and trust score → sets status / writes message / uploads after-photo
→ backend writes status_history → citizen portal updates, citizen emailed
```

### 7.3 Citizen gives feedback
```
Status = Resolved → citizen sees after-photo → rates (once) → satisfied: Closed
→ not fixed: Reopened → returns to officer queue
```

## 8. Data Model

Two MongoDB databases in one Atlas cluster (AWS Mumbai region, `ap-south-1`).

### 8.1 `go24_auth`

**citizens**
```json
{
  "_id": "ObjectId",
  "full_name": "string",
  "email": "string (unique, lowercase)",
  "password_hash": "string",
  "gender": "string | null",
  "address": "string",
  "pincode": "string (6 digits)",
  "city": "Mysuru",
  "language": "en | kn",
  "email_verified": true,
  "consent": { "accepted": true, "at": "ISODate", "policy_version": "1.0" },
  "status": "active | disabled",
  "created_at": "ISODate"
}
```

**officers** (admins live here with `role: "admin"`)
```json
{
  "_id": "ObjectId",
  "name": "string",
  "email": "string (unique)",
  "password_hash": "string",
  "department_id": "string (department code, e.g. ROADS)",
  "role": "officer | admin",
  "status": "active | disabled",
  "created_by": "ObjectId",
  "created_at": "ISODate"
}
```

**otp_requests**: `{ email, role, purpose, otp_hash, expires_at, attempts, used, created_at }`
**login_attempts**: `{ key, count, level, locked_until, updated_at }`
**refresh_tokens**: `{ user_id, role, token_hash, family_id, expires_at, revoked, created_at }`
**email_verifications**: `{ email, token_hash, expires_at, used }`

### 8.2 `go24_complaints`

**departments**
```json
{ "code": "ROADS", "name": "Roads & Potholes (Mysuru)", "categories": ["pothole"],
  "email": "dept-inbox@example.com", "service_area": "mysuru", "active": true }
```

**service_areas**: `{ code: "mysuru", name, polygon (GeoJSON), pincodes: [...], bounds: {...} }`

**complaints**
```json
{
  "_id": "ObjectId",
  "tracking_id": "GO24-MYS-8F3K9Q",
  "citizen_id": "string",
  "category": "pothole | garbage",
  "department_code": "ROADS",
  "ward_id": null,
  "jurisdiction": null,
  "description": "string",
  "location": { "type": "Point", "coordinates": [76.65, 12.30] },
  "locality": "string",
  "pincode": "string",
  "status": "submitted",
  "priority": "normal",
  "severity": "low | medium | high | pending",
  "category_mismatch": false,
  "duplicate_of": null,
  "upvotes": 0,
  "evidence": [
    {
      "key_original": "private/2026/11/abc.jpg",
      "key_public": "public/2026/11/abc.jpg",
      "sha256": "string",
      "phash": "string",
      "mime": "image/jpeg",
      "size_bytes": 0,
      "capture_method": "native_camera | gallery_or_unknown | web_camera",
      "exif": { "captured_at": "ISODate|null", "gps": [0, 0], "make": "", "model": "", "software": "" },
      "browser_location": { "lat": 0, "lng": 0, "accuracy_m": 0 },
      "trust": { "score": 0, "band": "high|medium|low", "flags": ["no_exif"], "breakdown": {} },
      "ai": { "category": "pothole", "confidence": 0.0, "severity": "medium", "model_version": "v1" }
    }
  ],
  "after_evidence": [],
  "status_history": [
    { "from": null, "to": "submitted", "by": "string", "role": "citizen", "note": "", "at": "ISODate" }
  ],
  "messages": [
    { "from_role": "officer", "from": "string", "text": "string", "at": "ISODate" }
  ],
  "feedback": { "rating": 4, "comment": "", "at": "ISODate" },
  "created_at": "ISODate",
  "updated_at": "ISODate"
}
```

Media itself is stored in object storage, not MongoDB.

## 9. Authentication and Security (requirements)

### 9.1 Tokens
- Short-lived access token (about 15 minutes) with `role` claim.
- Refresh token in an `httpOnly`, `Secure`, `SameSite` cookie, rotated on use, revocable server-side.
- No tokens in `localStorage`.

### 9.2 Authorisation
- Role checks in backend dependencies (citizen, officer, admin).
- Citizens access only their own complaints; officers only their department's (prevents IDOR).
- Officers cannot self-register.

### 9.3 Login rate limiter
- Limits per IP and per account, tracked separately.
- Progressive lockout after wrong passwords: 1 minute, then 5 minutes, then 30 minutes.
- CAPTCHA after 3 failures.
- Generic error "Invalid email or password".
- Counters in Redis or a TTL collection (not app memory).

> Original idea: 5-hour lock after 4 wrong attempts. Replaced because attackers could lock any victim out. See open question Q1.

### 9.4 Forgot password (email OTP)
- 6-digit OTP, valid 10 minutes, hashed, single-use.
- Maximum 3 wrong attempts per OTP, then invalidated.
- 60-second resend cooldown; maximum 3 OTPs per hour per email.
- Always respond "If this email exists, an OTP was sent".
- Successful reset revokes all refresh tokens.

### 9.5 Other
- Passwords hashed with argon2; all input validated with Pydantic; no raw request bodies in Mongo queries.
- File signature validation, size limits, renamed files, upload rate limits.
- CORS restricted to known origins; HTTPS everywhere; secrets in environment variables.
- Google Maps key restricted by domain and API with a billing cap.
- Audit log for officer and admin actions.

## 10. API Overview

| Method | Endpoint | Role | Purpose |
|---|---|---|---|
| POST | `/api/v1/auth/register` | public | Citizen registration |
| POST | `/api/v1/auth/verify-email` | public | Verify email |
| POST | `/api/v1/auth/login` | public | Login (citizen or officer) |
| POST | `/api/v1/auth/refresh` | any | Rotate tokens |
| POST | `/api/v1/auth/logout` | any | Revoke refresh token |
| POST | `/api/v1/auth/forgot-password` | public | Send OTP |
| POST | `/api/v1/auth/reset-password` | public | Verify OTP and set password |
| GET | `/api/v1/me` | any | Profile |
| POST | `/api/v1/complaints` | citizen | Create complaint with evidence |
| GET | `/api/v1/complaints/mine` | citizen | List own complaints |
| GET | `/api/v1/complaints/{tracking_id}` | owner / dept officer / admin | Complaint detail |
| POST | `/api/v1/complaints/{tracking_id}/feedback` | citizen | Feedback or reopen |
| POST | `/api/v1/complaints/{tracking_id}/upvote` | citizen | Upvote duplicate (P1) |
| GET | `/api/v1/officer/complaints` | officer | Department-scoped list with filters |
| PATCH | `/api/v1/officer/complaints/{tracking_id}/status` | officer | Change status |
| POST | `/api/v1/officer/complaints/{tracking_id}/messages` | officer | Message citizen |
| POST | `/api/v1/officer/complaints/{tracking_id}/after-photo` | officer | Resolution proof |
| POST | `/api/v1/admin/officers` | admin | Create officer |
| PATCH | `/api/v1/admin/complaints/{tracking_id}/reassign` | admin | Move to other department |
| GET/PATCH | `/api/v1/admin/departments` | admin | Manage departments |
| GET | `/api/v1/meta/service-area` | public | Mysuru bounds and pincode list |

Detailed contracts are in section 11.8.

---

## 11. Technical Design

### 11.1 Architecture

```
                        ┌──────────────────────────────────────────┐
 Browser (mobile/desktop)│  React SPA (Vite) + Tailwind + i18next   │
 /citizen/*  /officer/*  │  Google Maps JS, native camera input     │
                        └───────────────┬──────────────────────────┘
                                        │ HTTPS (JSON, multipart)
                        ┌───────────────▼──────────────────────────┐
                        │ FastAPI (Uvicorn/Gunicorn)               │
                        │  routers → services → repositories       │
                        │  middleware: CORS, rate limit, auth/RBAC │
                        │  BackgroundTasks → email, AI, thumbnails │
                        └─┬──────┬───────┬────────┬────────┬───────┘
                          │      │       │        │        │
                  MongoDB Atlas  │   Object     Brevo    Vision AI
                  go24_auth      │   storage    (email)   service
                  go24_complaints│   (R2/S3/    API       (HTTP API)
                                 │   Cloudinary)
                              Redis (rate limits, optional;
                               TTL collection fallback)
                          Google Maps Platform: Maps JS, Places, Geocoding
```

**Style:** modular monolith. One deployable backend with clear module boundaries, so it can be split later if needed.

**Key decisions**
| Decision | Choice | Reason |
|---|---|---|
| Backend framework | FastAPI (Python 3.12) | Async, Pydantic validation, auto-generated OpenAPI docs |
| Mongo driver | Motor (async) or PyMongo async API | Non-blocking I/O with FastAPI |
| Frontend build | Vite + React 18 | Fast dev and build |
| Frontend/backend hosting | Same parent domain (`app.go24.in`, `api.go24.in`) | Lets refresh cookies use `SameSite=Lax` instead of cross-site cookies |
| Real-time | Polling every 15-30 s | Simple; SSE later |
| Background work | FastAPI `BackgroundTasks` (MVP) → Celery or RQ with Redis later | Keeps MVP simple, upgrade path clear |
| Media | Object storage with signed URLs | Cheap, scalable; keeps MongoDB small |

### 11.2 Repository Layout (monorepo)

```
go24/
├── frontend/
│   ├── src/
│   │   ├── app/                # router, providers, route guards
│   │   ├── api/                # axios client, endpoint modules
│   │   ├── features/
│   │   │   ├── auth/           # login, register, otp, verify-email
│   │   │   ├── complaints/     # form, map picker, camera input, tracking, timeline
│   │   │   ├── officer/        # dashboard, filters, complaint actions
│   │   │   └── admin/
│   │   ├── components/         # shared UI (Button, Input, Badge, Modal, Toast)
│   │   ├── i18n/               # en.json, kn.json
│   │   ├── hooks/              # useAuth, usePolling, useGeolocation
│   │   ├── lib/                # image compression, exif helpers, formatters (IST)
│   │   └── main.jsx
│   ├── tailwind.config.js
│   └── vite.config.js
├── backend/
│   ├── app/
│   │   ├── main.py             # app factory, middleware, routers
│   │   ├── core/               # config.py, security.py, logging.py, errors.py
│   │   ├── db/                 # mongo.py (clients), indexes.py, seed.py
│   │   ├── models/             # Pydantic schemas (request/response/db)
│   │   ├── routers/            # auth.py, complaints.py, officer.py, admin.py, meta.py
│   │   ├── services/
│   │   │   ├── auth_service.py
│   │   │   ├── rate_limiter.py
│   │   │   ├── otp_service.py
│   │   │   ├── complaint_service.py
│   │   │   ├── routing_service.py
│   │   │   ├── geofence_service.py
│   │   │   ├── evidence_service.py     # validation, EXIF, hashing, trust score
│   │   │   ├── ai_service.py
│   │   │   ├── storage_service.py
│   │   │   ├── email_service.py        # Brevo client + templates
│   │   │   └── geocode_service.py
│   │   ├── repositories/       # all Mongo queries live here
│   │   ├── templates/email/    # en/ and kn/ HTML templates
│   │   └── tasks/              # background jobs
│   ├── tests/
│   ├── requirements.txt
│   └── Dockerfile
├── docs/                       # PRD, API notes, runbooks
├── docker-compose.yml          # api, mongo (dev), redis
└── .github/workflows/ci.yml
```

### 11.3 Frontend Design

**Libraries**
| Purpose | Library |
|---|---|
| Routing | `react-router-dom` |
| Server state and polling | `@tanstack/react-query` (refetch interval 15-30 s on tracking and dashboard) |
| Forms and validation | `react-hook-form` + `zod` |
| HTTP | `axios` with interceptor for 401 → silent refresh |
| Maps | `@vis.gl/react-google-maps` or `@react-google-maps/api` |
| i18n | `react-i18next` |
| Image compression | `browser-image-compression` (with EXIF preservation enabled; verify on iOS and Android) |
| Dates | `date-fns-tz` (IST display and filter boundaries) |
| Styling | Tailwind CSS; Noto Sans Kannada font |

**Routes**
```
/                         Home
/register  /verify-email  /login  /forgot-password
/citizen/dashboard
/citizen/complaints/new
/citizen/complaints/:trackingId
/citizen/profile
/officer/login            (separate login page, same auth API)
/officer/dashboard
/officer/complaints/:trackingId
/admin/*                  (minimal)
```

**State and auth**
- Access token is kept in memory (React context), never in `localStorage`.
- Refresh token is an `httpOnly` cookie; on app load the client calls `/auth/refresh` to restore the session.
- `ProtectedRoute` guards pages by role, but the backend enforces access regardless.

**New Complaint form (steps)**
1. Category selector.
2. Map picker: default center on Mysuru, `restriction.latLngBounds` set to the Mysuru bounding box from `/meta/service-area`, click-to-pin, draggable marker, client-side polygon check for instant feedback (server check is authoritative).
3. Photo step: native camera input; compress with EXIF preserved; read `navigator.geolocation.getCurrentPosition` (high accuracy, 10 s timeout) when the photo is selected; show preview; handle permission denied with a clear message (submission allowed, trust score lower).
4. Review and submit as `multipart/form-data`.
5. Success screen with tracking ID and copy button.

**UX rules:** mobile-first layouts, large touch targets, offline/slow-network messages, upload progress bar, retry on failure, Kannada and English labels for every string.

### 11.4 Backend Design

**Layering:** `router` (HTTP, validation) → `service` (business logic) → `repository` (Mongo queries). Routers never touch the database directly.

**Core dependencies (indicative)**
```
fastapi, uvicorn[standard], gunicorn
pydantic>=2, pydantic-settings
motor (or PyMongo async)
PyJWT, argon2-cffi
redis (optional), slowapi or custom limiter
Pillow, ExifRead (or piexif), imagehash, python-magic
shapely
httpx                      # Brevo, Google Geocoding, AI service
boto3                      # if S3 or R2
c2pa-python                # optional, for content credentials
python-multipart
pytest, pytest-asyncio, httpx (test client)
```
Pin exact versions in `requirements.txt` and verify them at build time.

**Auth dependencies**
```python
async def current_user(request) -> TokenPayload: ...      # verify JWT, load user, check status
def require_role(*roles): ...                              # dependency factory
async def officer_scope(user = Depends(require_role("officer"))):
    return {"department_code": user.department_code}      # injected into every officer query
```

**Time:** all datetimes are timezone-aware UTC in the database; the API returns ISO-8601 UTC; the frontend converts to IST. The officer date filter converts IST day start/end to UTC before querying.

### 11.5 Evidence Processing Pipeline

Runs inside `POST /complaints` before the complaint is saved. Steps 1-8 are synchronous (target under 3 s); AI check and thumbnailing run in the background.

| # | Step | Detail |
|---|---|---|
| 1 | Receive | `multipart/form-data`: `category`, `description`, `lat`, `lng`, `photo`, `browser_lat`, `browser_lng`, `browser_accuracy`, `capture_method` |
| 2 | Size and type check | Max 10 MB before processing; detect type by signature (`python-magic`); allow jpeg, png, webp; reject everything else |
| 3 | Decode safely | Open with Pillow in a try block; reject decompression bombs (set `Image.MAX_IMAGE_PIXELS`); reject if dimensions are below a minimum (for example 400 px) |
| 4 | Hash | SHA-256 of the bytes; reject an identical hash from the same citizen; flag identical hash from others |
| 5 | EXIF extraction | Read capture time (`DateTimeOriginal`), GPS (convert DMS to decimal), make, model, software; handle missing or corrupt EXIF without failing |
| 6 | Perceptual hash | `imagehash.phash`; compare with recent complaints within 200 m and last 30 days using a Hamming-distance threshold (for example ≤ 6); flag duplicates |
| 7 | Content credentials | If `c2pa-python` is available, read the manifest; AI-generation assertion → strong flag; no manifest → neutral |
| 8 | Trust score | Compute from signals (below) and store the breakdown |
| 9 | Store | Upload the original to the private bucket; create a resized, EXIF-stripped copy (max 1600 px, quality about 80) for the public bucket |
| 10 | Background | AI category and severity check; update the complaint when done |

**Trust score algorithm (start values, tune with pilot data)**

Start at 50, clamp to 0-100.

| Signal | Points |
|---|---|
| EXIF time within 30 min of server time | +15 |
| EXIF time older than 24 h | −20 |
| EXIF GPS within 100 m of pin | +20 |
| EXIF GPS 100-500 m from pin | +5 |
| EXIF GPS more than 500 m from pin | −20 |
| Browser location within 100 m of pin (accuracy ≤ 100 m) | +15 |
| Browser location more than 500 m from pin | −15 |
| Browser location denied or missing | −5 |
| Camera make and model present | +5 |
| No EXIF at all | −15 |
| Editing software in EXIF, or screenshot-like dimensions | −15 |
| Duplicate pHash found | −30 and flag `duplicate_image` |
| EXIF or browser location outside Mysuru | −25 and flag `outside_service_area` |
| C2PA AI-generation assertion | −40 and flag `ai_generated` |

Bands: **High ≥ 70, Medium 40-69, Low < 40.** The officer sees the band, the flags and the full breakdown.

**Geofence check (Python)**
```python
from shapely.geometry import shape, Point

def inside_service_area(polygon_geojson: dict, lat: float, lng: float) -> bool:
    return shape(polygon_geojson).contains(Point(lng, lat))   # GeoJSON order is lng, lat
```
Load the polygon once at startup and cache it; refresh when the `service_areas` document changes.

**Distance check:** use the haversine formula in a helper; never compare raw lat/lng differences.

### 11.6 Routing Service

```python
CATEGORY_TO_DEPT = {"pothole": "ROADS", "garbage": "SANITATION"}   # default map, overridden by departments collection

async def route_complaint(category: str):
    dept = await departments.find_one({"categories": category, "active": True})
    return dept or await departments.find_one({"code": "ADMIN_UNASSIGNED"})
```
Routing reads only the category. Location is stored but not used for routing in the MVP.

### 11.7 Authentication, Rate Limiting and OTP (implementation)

**JWT**
| Item | Value |
|---|---|
| Algorithm | HS256 with a long random secret (rotate by key id) or RS256 if keys are managed |
| Access token TTL | 15 minutes |
| Refresh token TTL | 7 days, rotating, stored hashed with a `family_id` |
| Claims | `sub`, `role`, `dept` (officers), `iat`, `exp`, `jti` |
| Reuse detection | If a rotated refresh token is presented again, revoke the whole family |
| Cookie | `httpOnly; Secure; SameSite=Lax; Path=/api/v1/auth` |
| CSRF | Refresh and logout endpoints require a custom header (for example `X-Requested-With`) and a strict CORS allow-list |

**Password hashing:** `argon2-cffi` with default `PasswordHasher` parameters; rehash on login if parameters change.

**Rate limiter (login)**
```
keys:   ip:{ip}          account:{role}:{email_hash}
on failure: count += 1
delay ladder: failures 4 → lock 1 min, 6 → 5 min, 8+ → 30 min
CAPTCHA required once account or IP count ≥ 3
on success: reset the account counter (IP counter decays by TTL)
response: 429 with Retry-After, same generic message for all cases
storage: Redis INCR + EXPIRE, or MongoDB with a TTL index on login_attempts.updated_at
```
Apply separate global limits to other endpoints: complaint creation (per user per day), upload endpoints, OTP endpoints and `/auth/register` (per IP).

**OTP**
```
generate: secrets.randbelow(10**6) zero-padded to 6 digits
store: HMAC-SHA256(otp, server_secret) in otp_requests, with expires_at = now + 10 min
verify: constant-time compare; attempts += 1; after 3 wrong → used = true
limits: 60 s resend cooldown, max 3 OTPs per hour per email
reset: after a valid OTP, accept the new password once, then revoke all refresh tokens
response: always "If this email exists, an OTP was sent"
```

**Email verification:** random 32-byte token (stored hashed), valid 24 hours, sent in a link to the frontend `/verify-email?token=...`.

### 11.8 API Contracts (key endpoints)

**Conventions**
- Base path `/api/v1`; JSON except uploads (`multipart/form-data`).
- Auth: `Authorization: Bearer <access_token>`; refresh via cookie.
- Pagination: `?page=1&page_size=20`; response `{ "items": [], "page": 1, "page_size": 20, "total": 0 }`.
- Error format:
```json
{ "error": { "code": "OUTSIDE_SERVICE_AREA", "message": "Go-24 currently serves Mysuru only", "details": {} } }
```

**POST `/auth/register`**
```json
{
  "full_name": "Asha K", "email": "asha@example.com", "password": "********",
  "gender": null, "address": "…", "pincode": "570019",
  "language": "kn", "consent": true
}
```
→ `201 { "message": "Verification email sent" }`

**POST `/auth/login`** `{ "email": "…", "password": "…", "captcha_token": null }`
→ `200 { "access_token": "…", "role": "citizen", "user": { "name": "…", "language": "kn" } }` plus refresh cookie
→ `401 INVALID_CREDENTIALS` | `429 TOO_MANY_ATTEMPTS` (with `Retry-After`) | `403 EMAIL_NOT_VERIFIED`

**POST `/complaints`** (multipart)
| Field | Type | Notes |
|---|---|---|
| category | string | `pothole` or `garbage` |
| description | string | optional, max 500 |
| lat, lng | float | map pin |
| browser_lat, browser_lng, browser_accuracy | float | optional |
| capture_method | string | `native_camera` or `gallery_or_unknown` |
| photo | file | jpg, png, webp |

→ `201`
```json
{
  "tracking_id": "GO24-MYS-8F3K9Q",
  "status": "submitted",
  "department": "Roads & Potholes (Mysuru)",
  "trust_band": "medium",
  "created_at": "2026-11-13T09:41:00Z"
}
```
→ `422 OUTSIDE_SERVICE_AREA` | `415 UNSUPPORTED_FILE` | `413 FILE_TOO_LARGE` | `429 DAILY_LIMIT_REACHED`

**GET `/officer/complaints`**
Query: `from`, `to` (IST dates), `status`, `severity`, `trust_band`, `pincode`, `q` (tracking ID), `sort`, `page`, `page_size`. The department filter comes from the officer's token, never from the query string.

**PATCH `/officer/complaints/{tracking_id}/status`**
```json
{ "status": "in_progress", "note": "Crew assigned for tomorrow" }
```
Rules: allowed transitions are checked against a transition table; `rejected` requires `note`; `resolved` requires an after-photo (P1). → `200` updated complaint, `409 INVALID_TRANSITION`.

**Allowed transitions**
```
submitted    → under_review, rejected
under_review → in_progress, rejected, forwarded
in_progress  → resolved, forwarded
resolved     → closed, reopened
reopened     → under_review
```

**GET `/complaints/{tracking_id}`**: returns the complaint, `status_history`, public evidence URLs (signed, short-lived), messages and after-photo. Owner, same-department officer or admin only; otherwise `404` (avoids confirming existence).

### 11.9 Database Indexes

```
go24_auth.citizens         unique(email)
go24_auth.officers         unique(email), (department_id)
go24_auth.otp_requests     (email, purpose), TTL on expires_at
go24_auth.login_attempts   unique(key), TTL on updated_at (24 h)
go24_auth.refresh_tokens   (user_id), (family_id), TTL on expires_at
go24_auth.email_verifications  TTL on expires_at

go24_complaints.complaints
  unique(tracking_id)
  (citizen_id, created_at desc)
  (department_code, status, created_at desc)
  (department_code, severity, created_at desc)
  (pincode, created_at desc)
  2dsphere(location)
  (evidence.phash)
  (evidence.sha256)
go24_complaints.departments     unique(code)
go24_complaints.service_areas   unique(code)
```
Create indexes in `db/indexes.py` at startup (idempotent).

### 11.10 Email Service (Brevo)

- Endpoint: `POST https://api.brevo.com/v3/smtp/email` with header `api-key: <BREVO_API_KEY>`; body includes `sender`, `to`, `subject`, `htmlContent` (or a template id and `params`).
- Wrapped in `email_service.send(template, to, lang, params)`.
- Retry up to 3 times with exponential backoff; on final failure write to an `email_log` collection with status `failed` so it can be retried by an admin or a scheduled task.
- Templates in `templates/email/{en,kn}/`; each has subject and HTML with the tracking ID, status and portal link.
- Verify the sender in Brevo and set SPF and DKIM if a domain is used.
- Deliverability testing: send to both test inboxes, check spam folders.

### 11.11 AI Service (P1)

**Interface**
```python
class VisionResult(BaseModel):
    category: Literal["pothole", "garbage", "other"]
    confidence: float
    severity: Literal["low", "medium", "high"]
    model_version: str

async def analyse(image_bytes: bytes, claimed_category: str) -> VisionResult: ...
```
- Implemented behind an interface so the provider (a hosted vision model API or a small fine-tuned classifier) can change without touching routers.
- Runs in a background task on the resized copy. Timeout about 20 s; on failure set `severity = "pending"` and retry once.
- If `category != claimed_category` and `confidence ≥ 0.7`, set `category_mismatch = true`. Never auto-reroute.
- Severity is a rough guide for sorting, not a decision.
- Log prompts, outputs and versions for evaluation.
- Store no personal data in prompts.

### 11.12 Storage

| Item | Detail |
|---|---|
| Buckets | `go24-evidence-private` (originals, no public access), `go24-evidence-public` (resized, stripped) served via signed URLs or CDN |
| Key format | `{private|public}/{yyyy}/{mm}/{uuid4}.{ext}` (random names; never the user's filename) |
| Access | Backend generates short-lived signed URLs (for example 15 minutes); the frontend never gets storage credentials |
| Lifecycle | Retention policy for originals defined in open question Q7 |
| Limits | 10 MB per upload before compression checks; one photo per complaint in MVP (schema allows more) |

### 11.13 Security Checklist (implementation)

- [ ] Pydantic models with `extra = "forbid"` on request bodies
- [ ] Build Mongo filters from typed fields only; reject operator keys (`$…`) in user input
- [ ] Every complaint query includes the owner or department scope
- [ ] Security headers (HSTS, X-Content-Type-Options, a strict CSP on the frontend)
- [ ] CORS allow-list from environment, `allow_credentials=True` only for known origins
- [ ] Upload endpoint behind rate limit; image decoding in a try block with pixel limit
- [ ] Generic auth error messages; constant-time comparisons for OTP and tokens
- [ ] Secrets only in environment or a secret manager; none in the repository
- [ ] Dependency scanning (`pip-audit`, `npm audit`) in CI
- [ ] Audit log entries for login, status change, reassign, officer creation
- [ ] Logs exclude passwords, OTPs, tokens and full email addresses where possible

### 11.14 Configuration (environment variables)

```
APP_ENV=dev|staging|prod
API_BASE_URL=            FRONTEND_ORIGIN=
MONGO_URI=               MONGO_DB_AUTH=go24_auth    MONGO_DB_COMPLAINTS=go24_complaints
REDIS_URL=               (optional)
JWT_SECRET=              JWT_ACCESS_TTL_MIN=15      JWT_REFRESH_TTL_DAYS=7
OTP_HMAC_SECRET=
BREVO_API_KEY=           EMAIL_SENDER_NAME=Go-24    EMAIL_SENDER_ADDRESS=
GOOGLE_MAPS_BROWSER_KEY=  (frontend, restricted by domain)
GOOGLE_GEOCODING_SERVER_KEY=  (backend, restricted by API and IP)
STORAGE_PROVIDER=r2|s3|cloudinary   STORAGE_BUCKET_PRIVATE=   STORAGE_BUCKET_PUBLIC=
AI_PROVIDER_URL=         AI_API_KEY=
CAPTCHA_SECRET=
DAILY_COMPLAINT_LIMIT=10
```
Frontend variables use the `VITE_` prefix and contain only public values.

### 11.15 Environments, Deployment and CI/CD

| Environment | Purpose | Notes |
|---|---|---|
| Local | Development | `docker-compose up` runs API, Mongo and Redis; frontend with `vite dev` |
| Staging | Testing with test inboxes | Own Mongo database names and storage buckets, test keys |
| Production | Pilot | HTTPS, India region database and storage, billing caps on Maps and AI |

**Suggested hosting (MVP):** frontend on Vercel, Netlify or Cloudflare Pages; backend container on Render, Railway or a small VM; MongoDB Atlas in Mumbai; Cloudflare R2 or S3 `ap-south-1` for media. Verify the free-tier limits and latency from Mysuru before committing.

**Backend container:** `python:3.12-slim`, install libmagic, run `gunicorn -k uvicorn.workers.UvicornWorker app.main:app`, health endpoint `/healthz`.

**CI (GitHub Actions)**
1. Lint (`ruff`, `eslint`), type check (`mypy` optional)
2. Unit and API tests (`pytest`) with a Mongo service container
3. Frontend build and tests
4. Dependency audit
5. On `main`: deploy to staging; manual approval for production

### 11.16 Testing Strategy

| Level | What | Tools |
|---|---|---|
| Unit | Trust score, EXIF parsing (sample images with and without EXIF), haversine, geofence edge cases, status transitions, OTP logic | pytest |
| API | Auth flows, rate limiter ladder, IDOR (citizen A cannot read citizen B; roads officer cannot read sanitation), upload validation (wrong type, oversize, corrupt file) | pytest + httpx |
| Integration | Mongo indexes, Brevo (sandbox or mocked), storage (mocked or test bucket) | pytest |
| Frontend | Form validation, route guards, i18n key coverage | Vitest, React Testing Library |
| End-to-end | Register → verify → file complaint → officer sees it → status change → citizen sees it | Playwright (mobile viewport) |
| Manual device tests | Android Chrome and iOS Safari: camera input, EXIF preservation, geolocation permission, Kannada rendering | Real phones |
| Image test set | Real camera photos, WhatsApp-forwarded photos, screenshots, edited images, AI-generated images, photos from outside Mysuru | Curated folder |

### 11.17 Observability and Operations

- Structured JSON logs with request id and user id (no sensitive data).
- Error tracking (for example Sentry) on frontend and backend.
- Metrics: request latency, error rate, upload success rate, email send success, AI call latency and failure rate, count of low-trust complaints.
- Alerts: email failures above a threshold, 5xx spike, database connection errors.
- Backups: Atlas daily backups; test a restore before the pilot.
- Runbook entries: rotate secrets, disable an officer, replace a department email, retry failed emails.

### 11.18 Performance and Capacity (pilot assumptions)

- 50-500 users, up to 100 complaints per day.
- Complaint creation p95 under 5 s (excluding background tasks); list endpoints p95 under 500 ms.
- Image processing capped by size limits; run heavy steps in a thread pool (`run_in_executor`) so the event loop is not blocked.
- Pagination mandatory on all lists; indexes in 11.9 cover the officer filters.

### 11.19 Technical Risks

| Risk | Mitigation |
|---|---|
| EXIF stripped by browser or compression on some devices | Test on target phones; EXIF-preserving compression; server fallback to browser geolocation signals; lower score instead of rejecting |
| iOS and Android differences in camera and geolocation behaviour | Device test matrix before pilot |
| Event loop blocked by image processing | Thread pool for Pillow, imagehash and C2PA |
| Cross-site cookie problems | Same parent domain for frontend and API |
| AI false positives or negatives | Advisory only; officer decides; evaluate on Mysuru photos |
| Vendor outages (Brevo, Maps, AI, storage) | Async tasks, retries, graceful degradation, failure logs |
| Cost growth (Maps, AI, storage) | Billing caps, bounds restriction, debounced autocomplete, image resizing |

---

## 12. Non-Functional Requirements

| Area | Requirement |
|---|---|
| Performance | Page load under 3 s on 4G; complaint submit p95 under 5 s; list APIs p95 under 500 ms |
| Availability | Target 99% during pilot |
| Mobile | Mobile-first; tested on current Android Chrome and iOS Safari |
| Accessibility | Keyboard navigable, labelled inputs, sufficient contrast |
| Privacy | DPDP-aligned: data minimisation, consent record, privacy policy, account deletion path; EXIF stripped from served images |
| Data residency | Database and storage in an India region |
| Time | Store UTC, display and filter in IST |
| Security | Controls in sections 9 and 11.13 |
| Observability | Logs, error tracking, metrics and alerts in 11.17 |
| Backup | Daily database backups; tested restore |
| Testing | Coverage per section 11.16 |

## 13. Success Metrics (pilot)

| Metric | Target |
|---|---|
| Complaint submission success rate | above 95% |
| Median time to file a complaint | under 2 minutes |
| Share of complaints with High or Medium trust | above 70% |
| Department email delivery rate | above 98% |
| Median time to first officer action | agreed with the civic body (for example under 48 hours) |
| Resolution rate within agreed period | tracked weekly |
| Citizen feedback response rate | above 30% of resolved complaints |
| Duplicate and false-report rate | tracked and reduced over time |

## 14. Milestones (suggested)

| Phase | Scope | Duration |
|---|---|---|
| 0. Setup | Repo, CI, environments, MongoDB, storage, Brevo and Maps keys, Mysuru polygon and pincode list, seed data | 1 week |
| 1. Auth | Registration, email verification, login, JWT, RBAC, rate limiter, OTP reset | 2 weeks |
| 2. Complaint core | Form, map, geofence, evidence pipeline, trust score, routing, tracking ID | 3 weeks |
| 3. Officer portal and email | Dashboard, filters, status workflow, messages, Brevo emails | 2 weeks |
| 4. Kannada and polish | i18n, responsive QA, device tests, accessibility, error states | 1 week |
| 5. P1 features | After-photo, feedback and reopen, duplicates, AI check, admin tools | 2-3 weeks |
| 6. Pilot | A few localities (for example Udayagiri), 20-50 users, fixes | 2-4 weeks |

## 15. Product Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| EXIF treated as proof | Fake complaints pass | Trust score, browser location, pHash, officer final decision |
| Complaints from outside Mysuru | Irrelevant reports | Geofence on pin, flags on EXIF and browser location |
| Not all roads belong to the city body | Wrong department blamed | `jurisdiction` field and "Forward to other agency" |
| Lockout abuse | Victim accounts locked | Progressive delays, per-IP and per-account limits, CAPTCHA |
| Brevo or AI outage | Failed submissions | Async tasks, retries, "AI check pending" fallback |
| Hard-coded department emails | Costly changes | `departments` collection |
| No real officer adoption | Complaints unanswered, trust lost | Engage the civic body early; pilot with a committed officer |
| Maps API cost | Unexpected bills | Restricted key, billing cap, bounds, debounced autocomplete |
| Privacy (GPS in photos) | Data protection issues | Private originals, stripped public copies, consent and retention policy |

## 16. Assumptions and Dependencies

- Two test email inboxes act as the Roads and Sanitation department addresses during the MVP.
- Official Mysuru boundary, pincode list and (later) ward data are sourced from authoritative records.
- Brevo sender is verified before launch.
- Google Maps, Brevo, object storage and the vision AI service are available and within budget.
- A civic body contact is identified for the pilot, and existing Mysuru grievance channels are reviewed so Go-24 is positioned as faster and more transparent.

## 17. Open Questions

1. **Login lockout:** accept progressive delays (1, 5, 30 minutes) instead of a 5-hour lock after 4 attempts?
2. **OTP policy:** original idea was "2 resets, then wait 30 minutes". Is the proposed rule (3 OTPs per hour, 3 attempts each) acceptable?
3. Which vision model or service will be used for category and severity, and what is the budget?
4. Which object storage provider (Cloudinary, S3 or R2)?
5. Is the pilot area fixed (for example Udayagiri first)?
6. How many days after Resolved should a complaint auto-close without feedback?
7. Retention period for original evidence photos and personal data?
8. Which officer or office will be the real contact once test inboxes are replaced?
9. Hosting choice and monthly budget for the pilot?
10. Is a custom domain available so frontend and API can share a parent domain?

## 18. Out of Scope for the MVP, Planned Next

- Ward-based routing with per-ward officers
- SLA tracking and escalation to senior officers
- Officer two-factor authentication
- Video evidence
- Analytics dashboard and heatmaps
- Additional categories (streetlights, drainage, water supply) and additional cities
- Native mobile apps and push notifications

## 19. Appendix: Status Reference

| Status | Set by | Visible to citizen | Notes |
|---|---|---|---|
| Submitted | System | Yes | Initial state |
| Under Review | Officer | Yes | Officer has opened it |
| In Progress | Officer | Yes | Work started |
| Resolved | Officer | Yes | After-photo required (P1) |
| Closed | System / Citizen | Yes | After feedback or auto-close |
| Rejected | Officer | Yes | Reason required |
| Reopened | Citizen | Yes | From "not fixed" feedback |
| Forwarded to other agency | Officer / Admin | Yes | P1 |
