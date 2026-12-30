# Go-24 Pre-Create Evidence Authenticity & Capture Policy

This policy defines how Go-24 verifies citizen complaint photographs **before** creating any complaint record, writing image bytes to storage, or sending notification emails (`backend/app/services/evidence_policy.py`, `backend/app/services/evidence_markers.json`).

## Accepted Capture Paths

Every submission to `POST /api/v1/complaints` must pass one of two server-validated paths:

1. **`camera_original` (Native Camera EXIF):**
   - Contains non-empty camera `Image Make`, `Image Model`, and `EXIF DateTimeOriginal`.
   - Timestamp parsed via `EXIF OffsetTimeOriginal` (or `OffsetTimeDigitized` / `Image OffsetTime`) when present, defaulting naive camera timestamps to `Asia/Kolkata` (`IST`), and converting to UTC.
   - Capture time must be within `24 hours` (`EVIDENCE_MAX_AGE_HOURS = 24.0`) and no more than `10 minutes` in the future (`EVIDENCE_MAX_FUTURE_SKEW_MINUTES = 10.0`).
   - When EXIF GPS is present, coordinates must fall inside the Mysuru Urban polygon (`GeofenceService`) and within `1000 m` of the selected map pin (`EVIDENCE_GPS_MAX_DISTANCE_M = 1000.0`). When EXIF GPS is present and verified near the pin, a differing desktop/IP browser location produces a soft flag (`location_match: flag`) unless it claims an out-of-area defect without EXIF GPS.
   - When EXIF GPS is absent, capture-time browser location (`browser_lat`, `browser_lng`) is required inside Mysuru within `1000 m` of the pin.

2. **`live_session` (In-App Live Camera Capture):**
   - Uses a short-lived, single-use capture token minted by `POST /api/v1/complaints/capture-sessions` (`EVIDENCE_CAPTURE_SESSION_TTL_MINUTES = 10`), bound to the authenticated citizen and Mysuru map pin, and atomically consumed (`used=True`) on acceptance via `find_one_and_update`.
   - Reused, expired, or foreign-citizen tokens are rejected (`CAPTURE_SESSION_USED`, `CAPTURE_SESSION_EXPIRED`, `INVALID_CAPTURE_SESSION`).
   - Browser capture-time geolocation (`browser_lat`, `browser_lng`) is mandatory, must be inside Mysuru, and within `1000 m` of the pinned location (`MISSING_LOCATION_PROOF`, `OUTSIDE_SERVICE_AREA`, `LOCATION_MISMATCH`).

## Hard Rejections (Before Storage, DB Creation, or Email)

The following fail with `HTTP 422` (or `429` for quota/rate caps, `413` for size > `10 MB`, `415` for non-JPEG/PNG/WebP MIME):

- **AI-Generated Markers (`AI_GENERATED_IMAGE`):** PNG generation chunks (`parameters`, `prompt`, `workflow`, `sd-metadata`, etc.), XMP/IPTC `DigitalSourceType` (`trainedAlgorithmicMedia`, `compositeWithTrainedAlgorithmicMedia`, `algorithmicMedia`) parsed safely with `defusedxml`, C2PA Content Credentials (`c2pa-python` when runnable on host + structural JUMBF/APP11 `c2pa` fallback), or AI generator software tags.
- **Screenshots (`SCREENSHOT_REJECTED`):** Screenshot filename prefixes, PNG files without an active `live_session`, or exact known phone/desktop screen dimensions without camera exposure tags (`ExposureTime`/`FNumber`/`ISOSpeedRatings`/`FocalLength`) outside an active `live_session`.
- **Edited / Inconsistent Images (`EDITED_IMAGE`):** Editing software tags (`Photoshop`, `Snapseed`, `Canva`, `Lightroom`, `GIMP`, etc.), EXIF `PixelXDimension`/`PixelYDimension` diverging `> 2%` from decoded image dimensions, or `ModifyDate` (`Image DateTime`) diverging `> 6 hours` after `DateTimeOriginal`.
- **Messaging / Social Forwards (`MESSAGING_FORWARD_REJECTED`):** Messaging filename patterns (`WhatsApp`, `-wa0...`, `FB_IMG_`, `received_`, `telegram`, `ig_`) or stripped-EXIF uploads matching common messaging recompression edges (`1280`, `1600`, `2048`) without a valid `live_session`.
- **Stale / Future Captures (`STALE_PHOTO`, `FUTURE_TIMESTAMP`):** EXIF capture timestamp `> 24h` old or `> 10m` in the future.
- **Location Failures (`OUTSIDE_SERVICE_AREA`, `LOCATION_MISMATCH`, `MISSING_LOCATION_PROOF`).**
- **Missing Origin Proof (`MISSING_CAPTURE_PROOF`):** Any stripped/unverified photo lacking both valid `camera_original` metadata and a valid `live_session`.
- **Duplicates & Repeat Rejections (`DUPLICATE_IMAGE`, `PREVIOUSLY_REJECTED_IMAGE`, `EVIDENCE_REJECTION_LIMIT`):** Identical SHA-256 submitted previously by the citizen, re-submission of a recently rejected SHA-256 (or perceptual hash within Hamming distance `<= 4` when not a valid `camera_original`), or exceeding `15` rejections per `24 hours`.

## Privacy & Data Minimization

- Rejected uploads write **zero image bytes** to storage (`media_files` / `storage/`).
- `evidence_rejections` records contain only the rejection code, truncated/safe metadata (`rules_version`, `sha256`, `phash`, `exif_make`, `exif_model`, `exif_software`, coarse pin/browser lat-lng), and expire automatically via MongoDB TTL after `90 days` (`EVIDENCE_REJECTION_RETENTION_DAYS = 90`).
- Aggregated non-PII rejection summaries can be inspected with `python backend/scripts/evidence_rejection_report.py --days 7`.
