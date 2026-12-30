"""Repeatable evaluation of Go-24's pre-create evidence policy.

Tests all available synthetic fixtures under ``backend/tests/fixtures/evidence_policy/``
plus programmatic edge cases (missing EXIF, missing GPS, resized/compressed JPEG,
blurry/dark image, unsupported format, corrupt bytes, oversize file) under BOTH:
  - STRICT production policy (location_gate=True, allow_social=False)
  - CURRENT configured policy (from backend/.env)

IMPORTANT: Fixtures under ``real_phone/`` named ``*synth*`` are SYNTHETIC test files,
NOT genuine Mysuru field-captured phone photos. Real-world field validation remains
BLOCKED until genuine phone photos are supplied.
"""

from __future__ import annotations

import asyncio
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageFilter

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.core.config import settings  # noqa: E402
from app.services.evidence_policy import evaluate_evidence  # noqa: E402
from app.services.evidence_service import _extract_exif_with_tags_sync  # noqa: E402
from app.services.geofence_service import GeofenceService  # noqa: E402

FIXTURES_DIR = _BACKEND_DIR / "tests" / "fixtures" / "evidence_policy"
MYSURU_PIN = (12.3052, 76.6552)


def _mime_for(path: Path) -> str:
    suf = path.suffix.lower()
    if suf in (".jpg", ".jpeg"):
        return "image/jpeg"
    if suf == ".png":
        return "image/png"
    if suf == ".webp":
        return "image/webp"
    return "application/octet-stream"


def _make_jpeg(size=(800, 600), quality=85, blur=False, dark=False) -> bytes:
    color = (18, 18, 18) if dark else (120, 125, 130)
    img = Image.new("RGB", size, color)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=6))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _eval_sample(
    label: str,
    raw: bytes,
    filename: str,
    mime_type: str,
    *,
    expect_accept_strict: bool,
    location_gate_enabled: bool,
    allow_social_or_downloaded: bool,
    geofence: GeofenceService,
    live_session_valid: bool = False,
    browser_lat: float | None = MYSURU_PIN[0],
    browser_lng: float | None = MYSURU_PIN[1],
    max_upload_mb: int = 10,
) -> Dict[str, Any]:
    # Pre-gate format/size/decode checks mirroring evidence_service.py
    if mime_type not in ("image/jpeg", "image/jpg", "image/png", "image/webp"):
        return {
            "sample": label,
            "expect_accept_strict": expect_accept_strict,
            "accepted": False,
            "capture_path": "rejected",
            "rejection_code": "UNSUPPORTED_FILE",
        }
    if len(raw) > max_upload_mb * 1024 * 1024:
        return {
            "sample": label,
            "expect_accept_strict": expect_accept_strict,
            "accepted": False,
            "capture_path": "rejected",
            "rejection_code": "FILE_TOO_LARGE",
        }
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception:
        return {
            "sample": label,
            "expect_accept_strict": expect_accept_strict,
            "accepted": False,
            "capture_path": "rejected",
            "rejection_code": "CORRUPT_IMAGE",
        }

    meta, exif_tags, exif_raw = _extract_exif_with_tags_sync(raw)
    exif_lat = meta.gps[0] if meta.gps and len(meta.gps) >= 2 else None
    exif_lng = meta.gps[1] if meta.gps and len(meta.gps) >= 2 else None
    exif_in_mysuru = None
    if exif_lat is not None and exif_lng is not None:
        exif_in_mysuru = asyncio.run(geofence.is_inside_mysuru(exif_lat, exif_lng))
    browser_in_mysuru = None
    if browser_lat is not None and browser_lng is not None:
        browser_in_mysuru = asyncio.run(geofence.is_inside_mysuru(browser_lat, browser_lng))

    eval_now = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc) if "20261207" in filename or "synth" in filename else datetime.now(timezone.utc)
    outcome = evaluate_evidence(
        image_bytes=raw,
        filename=filename,
        mime_type=mime_type,
        img=img,
        exif_tags=exif_tags,
        exif_make=meta.make,
        exif_model=meta.model,
        exif_software=meta.software,
        exif_lat=exif_lat,
        exif_lng=exif_lng,
        exif_raw_bytes=exif_raw,
        pin_lat=MYSURU_PIN[0],
        pin_lng=MYSURU_PIN[1],
        browser_lat=browser_lat,
        browser_lng=browser_lng,
        live_session_valid=live_session_valid,
        geofence_checker=geofence,
        exif_in_mysuru=exif_in_mysuru,
        browser_in_mysuru=browser_in_mysuru,
        location_gate_enabled=location_gate_enabled,
        allow_social_or_downloaded=allow_social_or_downloaded,
        now_utc=eval_now,
    )
    return {
        "sample": label,
        "expect_accept_strict": expect_accept_strict,
        "accepted": outcome.accepted,
        "capture_path": outcome.capture_path,
        "rejection_code": outcome.rejection_code,
    }


def run_suite(*, mode: str, location_gate: bool, allow_social: bool) -> Dict[str, Any]:
    geofence = GeofenceService()
    samples: List[Dict[str, Any]] = []

    folder_expectations = {
        "real_phone": True,
        "ai_generated": False,
        "screenshots": False,
        "messaging_and_social": False,
        "downloaded": False,
        "edited": False,
        "wrong_place": False,
    }
    for folder, expect_accept in folder_expectations.items():
        d = FIXTURES_DIR / folder
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if not f.is_file():
                continue
            samples.append(
                _eval_sample(
                    f"{folder}/{f.name}",
                    f.read_bytes(),
                    f.name,
                    _mime_for(f),
                    expect_accept_strict=expect_accept,
                    location_gate_enabled=location_gate,
                    allow_social_or_downloaded=allow_social,
                    geofence=geofence,
                )
            )

    edge_specs = [
        ("edge/no_exif_live_session", _make_jpeg((800, 600), quality=82), "live_capture.jpg", "image/jpeg", True, True, MYSURU_PIN[0], MYSURU_PIN[1]),
        ("edge/no_exif_no_live_session", _make_jpeg((800, 600), quality=82), "stripped.jpg", "image/jpeg", False, False, MYSURU_PIN[0], MYSURU_PIN[1]),
        ("edge/missing_browser_gps_live_session", _make_jpeg((800, 600), quality=82), "live_nogps.jpg", "image/jpeg", False, True, None, None),
        ("edge/compressed_live_session", _make_jpeg((1024, 768), quality=45), "compressed.jpg", "image/jpeg", True, True, MYSURU_PIN[0], MYSURU_PIN[1]),
        ("edge/blurry_live_session", _make_jpeg((800, 600), quality=75, blur=True), "blurry.jpg", "image/jpeg", True, True, MYSURU_PIN[0], MYSURU_PIN[1]),
        ("edge/dark_live_session", _make_jpeg((800, 600), quality=75, dark=True), "dark.jpg", "image/jpeg", True, True, MYSURU_PIN[0], MYSURU_PIN[1]),
        ("edge/unsupported_format_txt", b"not an image", "fake.txt", "text/plain", False, False, MYSURU_PIN[0], MYSURU_PIN[1]),
        ("edge/corrupt_jpeg", b"\x00\x00\x00\x00corrupt-bytes", "corrupt.jpg", "image/jpeg", False, False, MYSURU_PIN[0], MYSURU_PIN[1]),
        ("edge/oversize_11mb", b"\xff\xd8\xff" + b"0" * (11 * 1024 * 1024), "huge.jpg", "image/jpeg", False, False, MYSURU_PIN[0], MYSURU_PIN[1]),
    ]
    for lbl, raw, fn, mt, exp, live, blat, blng in edge_specs:
        samples.append(
            _eval_sample(
                lbl,
                raw,
                fn,
                mt,
                expect_accept_strict=exp,
                location_gate_enabled=location_gate,
                allow_social_or_downloaded=allow_social,
                geofence=geofence,
                live_session_valid=live,
                browser_lat=blat,
                browser_lng=blng,
            )
        )

    legit = [s for s in samples if s["expect_accept_strict"]]
    suspicious = [s for s in samples if not s["expect_accept_strict"]]
    return {
        "mode": mode,
        "location_gate_enabled": location_gate,
        "allow_social_or_downloaded": allow_social,
        "real_field_photos_note": "SYNTHETIC fixtures + programmatic samples only; real Mysuru phone-photo batch NOT supplied.",
        "legit_total": len(legit),
        "legit_accepted": sum(1 for s in legit if s["accepted"]),
        "legit_rejected": sum(1 for s in legit if not s["accepted"]),
        "suspicious_total": len(suspicious),
        "suspicious_rejected": sum(1 for s in suspicious if not s["accepted"]),
        "suspicious_accepted": sum(1 for s in suspicious if s["accepted"]),
        "details": [
            {
                "sample": s["sample"],
                "expect": "accept" if s["expect_accept_strict"] else "reject",
                "actual": "accept" if s["accepted"] else f"reject:{s['rejection_code']}",
                "path": s["capture_path"],
            }
            for s in samples
        ],
    }


def main() -> int:
    strict = run_suite(mode="strict_production", location_gate=True, allow_social=False)
    current = run_suite(
        mode="current_env",
        location_gate=bool(settings.EVIDENCE_LOCATION_GATE_ENABLED),
        allow_social=bool(settings.EVIDENCE_ALLOW_SOCIAL_OR_DOWNLOADED),
    )
    print(json.dumps({"strict_production": strict, "current_env": current}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
