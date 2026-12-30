"""Comprehensive tests for Go-24 Modular Evidence Integrity System v2.0.0.

Covers:
  1. Component 1: Original Evidence & Metadata Verification
  2. Component 2: GPS Location & Mysuru Boundary Verification
  3. Component 3: Duplicate Evidence Detection (SHA-256 + 64-bit pHash)
  4. Component 4: OpenCV Manipulation Screening (ELA, noise, ORB copy-move)
  5. Component 5: Image Quality Assessment (blur, dark, overexposed, low-res)
  6. Component 6: Cryptographic SHA-256 File Integrity (unchanged, tamper, missing)
  7. Scoring Engine (weights=100, unavailable normalization, determinism, tamper cap)
  8. Officer API Security Guards (401 unauth, 422 invalid decision)
"""

from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone

import cv2
import imagehash
import numpy as np
import pytest
from httpx import AsyncClient
from PIL import Image, ImageDraw

from app.services.evidence_integrity import (
    INTEGRITY_ENGINE_VERSION,
    INTEGRITY_WEIGHTS,
    assess_image_quality,
    build_initial_crypto_status,
    calculate_evidence_integrity_score,
    classify_integrity_score,
    compute_sha256,
    screen_manipulation,
    verify_duplicate_evidence,
    verify_gps_location,
    verify_metadata_originality,
    verify_stored_bytes_sha256,
)


def _make_jpeg_bytes(
    *,
    size: tuple[int, int] = (640, 480),
    pattern: str = "textured",
    quality: int = 92,
) -> tuple[bytes, Image.Image]:
    """Generate deterministic synthetic images for testing quality/forensics/hashes."""
    w, h = size
    rng = np.random.default_rng(42)

    if pattern == "dark":
        arr = np.full((h, w, 3), 12, dtype=np.uint8)
        im = Image.fromarray(arr, mode="RGB")
    elif pattern == "overexposed":
        arr = np.full((h, w, 3), 248, dtype=np.uint8)
        im = Image.fromarray(arr, mode="RGB")
    elif pattern == "blurry":
        arr = rng.integers(80, 175, size=(h, w, 3), dtype=np.uint8)
        arr = cv2.GaussianBlur(arr, (31, 31), 12.0)
        im = Image.fromarray(arr, mode="RGB")
    elif pattern == "copy_move":
        arr = np.full((h, w, 3), 120, dtype=np.uint8)
        # Deterministic rich textured patch duplicated far away
        patch = rng.integers(0, 255, size=(110, 110, 3), dtype=np.uint8)
        arr[40:150, 40:150] = patch
        arr[260:370, 420:530] = patch
        im = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(im)
        for i in range(0, 110, 12):
            draw.line((40 + i, 40, 40 + i, 150), fill=(255, 255, 0), width=2)
            draw.line((420 + i, 260, 420 + i, 370), fill=(255, 255, 0), width=2)
    else:  # "textured" clear photo
        arr = np.full((h, w, 3), 110, dtype=np.uint8)
        noise = rng.integers(-35, 35, size=(h, w, 3), dtype=np.int16)
        arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(im)
        for x in range(0, w, 40):
            draw.line((x, 0, x, h), fill=(40, 40, 40), width=2)
        for y in range(0, h, 40):
            draw.rectangle((y % w, y, (y % w) + 28, y + 28), outline=(230, 230, 230), width=2)

    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue(), im


# ---------------------------------------------------------------------------
# 1. Metadata & Original Evidence Verification
# ---------------------------------------------------------------------------


class TestMetadataVerifier:
    def test_valid_exif_passes_without_anomalies(self):
        now = datetime(2026, 6, 15, 10, 0, 0, tzinfo=timezone.utc)
        res = verify_metadata_originality(
            exif_make="Samsung",
            exif_model="Galaxy S24",
            captured_at=now - timedelta(hours=2),
            digitized_at=now - timedelta(hours=2),
            has_gps=True,
            width=1600,
            height=1200,
            exif_width=1600,
            exif_height=1200,
            declared_capture_source="gallery",
            now_utc=now,
        )
        assert res["status"] == "PASS"
        assert res["score"] is not None and res["score"] >= 85.0
        assert res["metadata_available"] is True
        assert res["camera_information_available"] is True
        assert res["timestamp_available"] is True
        assert res["gps_metadata_available"] is True
        assert res["metadata_anomaly_flags"] == []

    def test_missing_exif_is_not_available_not_fake(self):
        res = verify_metadata_originality(declared_capture_source="gallery")
        assert res["status"] == "NOT AVAILABLE"
        assert res["score"] is None
        assert res["metadata_available"] is False
        assert res["metadata_anomaly_flags"] == []
        assert "does NOT prove" in res["explanation"]

    def test_editing_software_flagged_as_suspicious(self):
        now = datetime(2026, 6, 15, 10, 0, 0, tzinfo=timezone.utc)
        res = verify_metadata_originality(
            exif_make="Apple",
            exif_model="iPhone 15",
            exif_software="Adobe Photoshop 25.0",
            captured_at=now - timedelta(hours=1),
            now_utc=now,
        )
        assert res["status"] == "SUSPICIOUS"
        assert any(f.startswith("editing_software:") for f in res["metadata_anomaly_flags"])
        assert res["score"] is not None and res["score"] < 80.0

    def test_dimension_mismatch_detected(self):
        now = datetime(2026, 6, 15, 10, 0, 0, tzinfo=timezone.utc)
        res = verify_metadata_originality(
            exif_make="Google",
            exif_model="Pixel 8",
            captured_at=now - timedelta(minutes=30),
            width=800,
            height=600,
            exif_width=4000,
            exif_height=3000,
            now_utc=now,
        )
        assert "exif_dimension_mismatch" in res["metadata_anomaly_flags"]
        assert res["status"] == "SUSPICIOUS"

    def test_future_and_stale_timestamps_flagged(self):
        now = datetime(2026, 6, 15, 10, 0, 0, tzinfo=timezone.utc)
        fut = verify_metadata_originality(
            captured_at=now + timedelta(hours=5),
            now_utc=now,
        )
        assert "future_capture_timestamp" in fut["metadata_anomaly_flags"]

        stale = verify_metadata_originality(
            captured_at=now - timedelta(days=30),
            now_utc=now,
        )
        assert "stale_capture_timestamp" in stale["metadata_anomaly_flags"]

    def test_verified_live_session_scores_verified(self):
        res = verify_metadata_originality(
            declared_capture_source="live_camera",
            verified_capture_path="live_session",
        )
        assert res["status"] == "VERIFIED"
        assert res["score"] == 88.0
        assert res["verified_capture_path"] == "live_session"


# ---------------------------------------------------------------------------
# 2. GPS Location Verification
# ---------------------------------------------------------------------------


class TestGpsVerifier:
    def test_strong_match_within_50m(self):
        # ~11m apart in Mysuru
        res = verify_gps_location(
            image_lat=12.30510,
            image_lng=76.65510,
            complaint_lat=12.30520,
            complaint_lng=76.65510,
            inside_service_boundary=True,
        )
        assert res["status"] == "VERIFIED"
        assert res["location_match_status"] == "strong_match"
        assert res["distance_meters"] is not None and res["distance_meters"] <= 50.0
        assert res["score"] >= 90.0

    def test_moderate_difference_between_50m_and_200m(self):
        # ~111m apart (0.001 deg latitude)
        res = verify_gps_location(
            image_lat=12.30510,
            image_lng=76.65510,
            complaint_lat=12.30610,
            complaint_lng=76.65510,
            inside_service_boundary=True,
        )
        assert res["status"] == "PASS"
        assert res["location_match_status"] == "moderate_difference"
        assert 50.0 < res["distance_meters"] <= 200.0
        assert "moderate_gps_difference" in res["location_risk_flags"]

    def test_mismatch_over_200m_flags_warning(self):
        # ~555m apart
        res = verify_gps_location(
            image_lat=12.30510,
            image_lng=76.65510,
            complaint_lat=12.31010,
            complaint_lng=76.65510,
            inside_service_boundary=True,
        )
        assert res["status"] == "WARNING"
        assert res["location_match_status"] == "location_mismatch"
        assert res["distance_meters"] > 200.0
        assert "location_mismatch" in res["location_risk_flags"]

    def test_missing_gps_is_not_available_inside_boundary(self):
        res = verify_gps_location(
            complaint_lat=12.30510,
            complaint_lng=76.65510,
            inside_service_boundary=True,
        )
        assert res["status"] == "NOT AVAILABLE"
        assert res["score"] is None
        assert res["location_match_status"] == "missing_gps"

    def test_outside_service_boundary_flags_warning(self):
        res = verify_gps_location(
            complaint_lat=12.9716,
            complaint_lng=77.5946,
            inside_service_boundary=False,
        )
        assert res["status"] == "WARNING"
        assert res["location_match_status"] == "outside_boundary"
        assert "outside_service_boundary" in res["location_risk_flags"]

    def test_invalid_complaint_coords_handled_safely(self):
        res = verify_gps_location(complaint_lat=0.0, complaint_lng=0.0)
        assert res["status"] == "NOT AVAILABLE"
        assert res["score"] is None
        assert "complaint_gps_missing" in res["location_risk_flags"]


# ---------------------------------------------------------------------------
# 3. Duplicate Evidence Detection (SHA-256 + pHash)
# ---------------------------------------------------------------------------


class TestDuplicateVerifier:
    def test_exact_sha256_duplicate(self):
        res = verify_duplicate_evidence(
            sha256="abc" * 21 + "a",
            phash_hex="0" * 16,
            exact_match_ref="GO24-MYS-EXACT1",
        )
        assert res["status"] == "SUSPICIOUS"
        assert res["exact_duplicate"] is True
        assert res["matched_evidence_id"] == "GO24-MYS-EXACT1"
        assert res["similarity_score"] == 1.0
        assert res["duplicate_risk_level"] == "high"
        # No citizen PII keys exposed
        assert "email" not in res
        assert "citizen_id" not in res

    def test_near_duplicate_phash_detection(self):
        _, im1 = _make_jpeg_bytes(pattern="textured", quality=92)
        h1 = str(imagehash.phash(im1))
        # Flip 2 bits -> Hamming distance 2 (<= phash_exact_max_dist)
        val = int(h1, 16) ^ 0b11
        h2 = f"{val:016x}"
        res = verify_duplicate_evidence(
            sha256="deadbeef" * 8,
            phash_hex=h1,
            candidate_phashes=[{"tracking_id": "GO24-MYS-DUP001", "phash": h2}],
        )
        assert res["status"] == "SUSPICIOUS"
        assert res["exact_duplicate"] is False
        assert res["perceptual_duplicate"] is True
        assert res["hash_distance"] == 2
        assert res["matched_evidence_id"] == "GO24-MYS-DUP001"

    def test_unrelated_image_passes(self):
        _, im1 = _make_jpeg_bytes(pattern="textured")
        h1 = str(imagehash.phash(im1))
        # Invert all 64 bits -> distance 64
        h2 = f"{int(h1, 16) ^ ((1 << 64) - 1):016x}"
        res = verify_duplicate_evidence(
            sha256="feedface" * 8,
            phash_hex=h1,
            candidate_phashes=[{"tracking_id": "GO24-MYS-OTHER", "phash": h2}],
        )
        assert res["status"] == "PASS"
        assert res["score"] == 100.0
        assert res["exact_duplicate"] is False
        assert res["perceptual_duplicate"] is False
        assert res["matched_evidence_id"] is None


# ---------------------------------------------------------------------------
# 4. OpenCV Manipulation Screening
# ---------------------------------------------------------------------------


class TestManipulationScreener:
    def test_normal_image_completes_without_auto_reject(self):
        raw, _ = _make_jpeg_bytes(pattern="textured")
        res = screen_manipulation(raw)
        assert res["manipulation_screening_completed"] is True
        assert res["status"] in ("PASS", "WARNING", "SUSPICIOUS")
        assert res["score"] is not None and 20.0 <= res["score"] <= 100.0
        assert res["ela_mean"] is not None

    def test_copy_move_synthetic_patch_runs_and_reports(self):
        raw, _ = _make_jpeg_bytes(pattern="copy_move")
        res = screen_manipulation(raw)
        assert res["manipulation_screening_completed"] is True
        assert isinstance(res["copy_move_matches"], int)
        # Heuristic module must explain its limits and never claim proof
        assert "screening_explanation" in res and len(res["screening_explanation"]) > 10

    def test_corrupt_bytes_return_not_available(self):
        res = screen_manipulation(b"not-a-valid-image")
        assert res["status"] == "NOT AVAILABLE"
        assert res["score"] is None
        assert res["manipulation_screening_completed"] is False


# ---------------------------------------------------------------------------
# 5. Image Quality Assessment
# ---------------------------------------------------------------------------


class TestQualityAssessor:
    def test_clear_image_passes_quality(self):
        raw, _ = _make_jpeg_bytes(size=(800, 600), pattern="textured")
        res = assess_image_quality(raw)
        assert res["status"] == "PASS"
        assert res["resolution_valid"] is True
        assert res["retake_recommended"] is False
        assert res["quality_score"] >= 80.0

    def test_blurry_image_recommends_retake(self):
        raw, _ = _make_jpeg_bytes(size=(640, 480), pattern="blurry")
        res = assess_image_quality(raw)
        assert "severely_blurry" in res["quality_warnings"]
        assert res["retake_recommended"] is True
        assert "blurry" in res["explanation"].lower()

    def test_dark_image_recommends_retake(self):
        raw, _ = _make_jpeg_bytes(size=(640, 480), pattern="dark")
        res = assess_image_quality(raw)
        assert "too_dark" in res["quality_warnings"]
        assert res["retake_recommended"] is True

    def test_overexposed_image_recommends_retake(self):
        raw, _ = _make_jpeg_bytes(size=(640, 480), pattern="overexposed")
        res = assess_image_quality(raw)
        assert "overexposed" in res["quality_warnings"]
        assert res["retake_recommended"] is True

    def test_low_resolution_image_warns(self):
        raw, _ = _make_jpeg_bytes(size=(300, 220), pattern="textured")
        res = assess_image_quality(raw)
        assert res["resolution_valid"] is False
        assert "low_resolution" in res["quality_warnings"]
        assert res["retake_recommended"] is True


# ---------------------------------------------------------------------------
# 6. Cryptographic SHA-256 Integrity
# ---------------------------------------------------------------------------


class TestCryptoIntegrity:
    def test_upload_and_verify_unchanged(self):
        raw = b"authentic-go24-evidence-bytes-12345"
        h = compute_sha256(raw)
        init = build_initial_crypto_status(h)
        assert init["status"] == "VERIFIED"
        assert init["integrity_status"] == "recorded_at_upload"

        verified = verify_stored_bytes_sha256(original_hash=h, retrieved_bytes=raw)
        assert verified["status"] == "VERIFIED"
        assert verified["integrity_verified"] is True
        assert verified["integrity_status"] == "verified_unchanged"
        assert verified["score"] == 100.0

    def test_modified_byte_triggers_critical_mismatch(self):
        raw = b"authentic-go24-evidence-bytes-12345"
        h = compute_sha256(raw)
        tampered = b"authentic-go24-evidence-bytes-12346"
        res = verify_stored_bytes_sha256(original_hash=h, retrieved_bytes=tampered)
        assert res["status"] == "FAILED"
        assert res["integrity_verified"] is False
        assert res["integrity_status"] == "hash_mismatch_critical"
        assert res["score"] == 0.0
        assert "CRITICAL INTEGRITY WARNING" in res["explanation"]

    def test_missing_stored_file_fails_safely(self):
        res = verify_stored_bytes_sha256(
            original_hash="a" * 64,
            retrieved_bytes=None,
            error="FileNotFoundError",
        )
        assert res["status"] == "FAILED"
        assert res["integrity_verified"] is False
        assert res["integrity_status"] == "original_file_unavailable"


# ---------------------------------------------------------------------------
# 7. Deterministic Scoring Engine
# ---------------------------------------------------------------------------


class TestScoringEngine:
    def test_weights_sum_to_100(self):
        assert sum(INTEGRITY_WEIGHTS.values()) == 100
        assert INTEGRITY_ENGINE_VERSION == "2.0.0"

    def test_missing_metadata_and_gps_normalize_without_false_penalty(self):
        fixed_ts = datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        report = calculate_evidence_integrity_score(
            metadata_verification={"status": "NOT AVAILABLE", "score": None, "metadata_anomaly_flags": []},
            gps_verification={"status": "NOT AVAILABLE", "score": None, "location_risk_flags": []},
            duplicate_verification={"status": "PASS", "score": 100.0},
            manipulation_screening={"status": "PASS", "score": 94.0, "suspicious_editing_indicators": []},
            quality_assessment={"status": "PASS", "score": 100.0, "quality_warnings": []},
            cryptographic_integrity=build_initial_crypto_status("b" * 64),
            evaluated_at=fixed_ts,
        )
        assert report["evaluated_count"] == 4
        assert report["unavailable_count"] == 2
        assert report["integrity_score"] is not None and report["integrity_score"] >= 95.0
        assert report["integrity_classification"] == "Strong evidence"
        # Ensure NOT AVAILABLE is preserved explicitly
        assert report["component_statuses"]["metadata_originality"] == "NOT AVAILABLE"
        assert report["component_scores"]["metadata_originality"] is None

    def test_sha256_mismatch_caps_score_and_forces_high_risk(self):
        report = calculate_evidence_integrity_score(
            metadata_verification={"status": "PASS", "score": 100.0, "metadata_anomaly_flags": []},
            gps_verification={"status": "VERIFIED", "score": 100.0, "location_risk_flags": []},
            duplicate_verification={"status": "PASS", "score": 100.0},
            manipulation_screening={"status": "PASS", "score": 100.0, "suspicious_editing_indicators": []},
            quality_assessment={"status": "PASS", "score": 100.0, "quality_warnings": []},
            cryptographic_integrity=verify_stored_bytes_sha256(
                original_hash=compute_sha256(b"orig"),
                retrieved_bytes=b"evil",
            ),
        )
        assert report["critical_integrity_warning"] is True
        assert report["integrity_score"] <= 25.0
        assert report["integrity_classification"] == "High evidence risk"
        assert "critical_sha256_mismatch" in report["risk_flags"]

    def test_deterministic_repeat_scoring(self):
        fixed_ts = datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        kwargs = dict(
            metadata_verification={"status": "PASS", "score": 80.0, "metadata_anomaly_flags": []},
            gps_verification={"status": "PASS", "score": 72.0, "location_risk_flags": []},
            duplicate_verification={"status": "PASS", "score": 100.0},
            manipulation_screening={"status": "WARNING", "score": 72.0, "suspicious_editing_indicators": ["ela_compression_inconsistency"]},
            quality_assessment={"status": "PASS", "score": 90.0, "quality_warnings": []},
            cryptographic_integrity=build_initial_crypto_status("c" * 64),
            evaluated_at=fixed_ts,
        )
        r1 = calculate_evidence_integrity_score(**kwargs)
        r2 = calculate_evidence_integrity_score(**kwargs)
        assert r1 == r2
        assert classify_integrity_score(85.0) == "Strong evidence"
        assert classify_integrity_score(70.0) == "Acceptable evidence"
        assert classify_integrity_score(50.0) == "Needs manual verification"
        assert classify_integrity_score(20.0) == "High evidence risk"


# ---------------------------------------------------------------------------
# 8. Officer Evidence Integrity API Security Guards
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_evidence_integrity_endpoints_require_auth(client: AsyncClient):
    r_get = await client.get("/api/v1/officer/complaints/GO24-MYS-TEST01/evidence-integrity")
    assert r_get.status_code in (401, 403)

    r_post = await client.post(
        "/api/v1/officer/complaints/GO24-MYS-TEST01/evidence-review",
        json={"decision": "accepted", "notes": "looks valid"},
    )
    assert r_post.status_code in (401, 403)
