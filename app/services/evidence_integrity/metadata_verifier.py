"""Component 1: Original Evidence & Metadata Consistency Verification (weight 15%).

Accuracy rules:
  - Missing EXIF does NOT prove an image is fake (messaging apps/some phones strip it).
  - EXIF metadata is supporting evidence only — never cryptographic proof of authenticity.
  - Declared capture source (in-app camera vs gallery/file picker) is stored as declared,
    NOT treated as proof of origin unless backed by a verified server capture session.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from app.services.evidence_integrity.config import IntegrityConfig


def verify_metadata_originality(
    *,
    exif_make: Optional[str] = None,
    exif_model: Optional[str] = None,
    exif_software: Optional[str] = None,
    captured_at: Optional[datetime] = None,
    digitized_at: Optional[datetime] = None,
    offset_source: Optional[str] = None,
    has_gps: bool = False,
    width: Optional[int] = None,
    height: Optional[int] = None,
    exif_width: Optional[int] = None,
    exif_height: Optional[int] = None,
    orientation: Optional[Any] = None,
    declared_capture_source: str = "unknown",
    verified_capture_path: Optional[str] = None,
    now_utc: Optional[datetime] = None,
    config: Optional[IntegrityConfig] = None,
) -> Dict[str, Any]:
    cfg = config or IntegrityConfig()
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    camera_available = bool((exif_make or "").strip() or (exif_model or "").strip())
    timestamp_available = captured_at is not None
    software_clean = (exif_software or "").strip()
    software_detected = bool(software_clean)
    metadata_available = camera_available or timestamp_available or has_gps or software_detected

    anomalies: List[str] = []
    notes: List[str] = []

    # Editing software flag (supporting indicator, not proof of fraud)
    editing_sw_match = False
    if software_detected:
        sw_low = software_clean.lower()
        if any(k in sw_low for k in cfg.editing_software_keywords):
            editing_sw_match = True
            anomalies.append(f"editing_software:{software_clean[:40]}")
            notes.append(f"Software tag mentions editing tool '{software_clean[:40]}'.")

    # Dimension mismatch between EXIF and actual decoded pixels
    if (
        width is not None
        and height is not None
        and exif_width is not None
        and exif_height is not None
    ):
        actual_pair = tuple(sorted((int(width), int(height))))
        exif_pair = tuple(sorted((int(exif_width), int(exif_height))))
        if actual_pair != exif_pair:
            anomalies.append("exif_dimension_mismatch")
            notes.append("Image pixel dimensions differ from EXIF metadata (possible crop/resize/export).")

    # Timestamp sanity
    if captured_at is not None:
        cap = captured_at if captured_at.tzinfo else captured_at.replace(tzinfo=timezone.utc)
        if cap > now + timedelta(minutes=15):
            anomalies.append("future_capture_timestamp")
            notes.append("EXIF capture time is in the future relative to server UTC.")
        elif (now - cap).total_seconds() > 7 * 86400:
            anomalies.append("stale_capture_timestamp")
            notes.append("EXIF capture time is older than 7 days.")
        if digitized_at is not None:
            dig = digitized_at if digitized_at.tzinfo else digitized_at.replace(tzinfo=timezone.utc)
            if abs((cap - dig).total_seconds()) > 3600:
                anomalies.append("timestamp_digitized_mismatch")
                notes.append("DateTimeOriginal differs from DateTimeDigitized by more than 1 hour.")

    # Determine status & score (never marks missing EXIF alone as FAILED/fake!)
    if verified_capture_path == "live_session":
        score = 88.0 if not anomalies else max(45.0, 88.0 - 18.0 * len(anomalies))
        status = "VERIFIED" if not anomalies else "WARNING"
        risk_level = "low" if not anomalies else "medium"
        explanation = (
            "Captured through a server-verified in-app live camera session. "
            "Browser cameras commonly omit EXIF tags; this does not indicate manipulation."
        )
    elif not metadata_available:
        # Mark NOT AVAILABLE rather than accusing user of fakery!
        return {
            "status": "NOT AVAILABLE",
            "score": None,
            "risk_level": "unknown",
            "metadata_available": False,
            "camera_information_available": False,
            "timestamp_available": False,
            "gps_metadata_available": False,
            "software_metadata_detected": False,
            "metadata_anomaly_flags": [],
            "metadata_confidence": "unavailable",
            "declared_capture_source": declared_capture_source,
            "verified_capture_path": verified_capture_path,
            "camera_make": None,
            "camera_model": None,
            "software": None,
            "image_width": width,
            "image_height": height,
            "orientation": str(orientation) if orientation is not None else None,
            "offset_source": offset_source or "none",
            "explanation": (
                "No EXIF metadata present (common for stripped/compressed photos or some devices). "
                "Missing metadata alone does NOT prove the image is fake."
            ),
        }
    else:
        score = 55.0
        if camera_available:
            score += 20.0
        if timestamp_available:
            score += 15.0
        if has_gps:
            score += 10.0
        if editing_sw_match:
            score -= 22.0
        if "exif_dimension_mismatch" in anomalies:
            score -= 18.0
        if "future_capture_timestamp" in anomalies:
            score -= 20.0
        if "stale_capture_timestamp" in anomalies:
            score -= 12.0
        if "timestamp_digitized_mismatch" in anomalies:
            score -= 10.0
        score = round(max(10.0, min(100.0, score)), 2)

        if not anomalies and camera_available and timestamp_available:
            status, risk_level = "PASS", "low"
            explanation = "Camera and timestamp metadata are present and internally consistent (supporting evidence only)."
        elif anomalies:
            status = "SUSPICIOUS" if (editing_sw_match or "exif_dimension_mismatch" in anomalies) else "WARNING"
            risk_level = "medium" if score >= 45.0 else "high"
            explanation = " ".join(notes) + " EXIF can be modified, so manual review is advised."
        else:
            status, risk_level = "PASS", "low"
            explanation = "Partial metadata present with no detected internal inconsistencies."

    return {
        "status": status,
        "score": score,
        "risk_level": risk_level,
        "metadata_available": metadata_available,
        "camera_information_available": camera_available,
        "timestamp_available": timestamp_available,
        "gps_metadata_available": bool(has_gps),
        "software_metadata_detected": software_detected,
        "metadata_anomaly_flags": anomalies,
        "metadata_confidence": "moderate" if (camera_available and timestamp_available) else "limited",
        "declared_capture_source": declared_capture_source,
        "verified_capture_path": verified_capture_path,
        "camera_make": exif_make,
        "camera_model": exif_model,
        "software": software_clean or None,
        "image_width": width,
        "image_height": height,
        "orientation": str(orientation) if orientation is not None else None,
        "offset_source": offset_source or "none",
        "explanation": explanation,
    }
