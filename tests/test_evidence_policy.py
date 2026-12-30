import io
import logging
import struct
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from PIL import Image, ImageDraw, PngImagePlugin

from app.core.logging import JSONFormatter, scrub_sensitive_text
from app.core.security import create_access_token
from app.repositories.citizen_repository import CitizenRepository
from app.services.evidence_policy import evaluate_evidence, parse_exif_datetime_with_tz
from app.services.geofence_service import get_geofence_service
from tests.image_fixtures import build_exif_bytes, make_mysuru_jpeg


def _jpeg_bytes(
    width: int = 800,
    height: int = 600,
    exif_bytes: bytes = b"",
    pattern: int = 0,
) -> bytes:
    img = Image.new("RGB", (width, height), color=(65 + (pattern * 37) % 120, 110, 145))
    draw = ImageDraw.Draw(img)
    if pattern == 1:
        for i in range(0, width, 40):
            draw.rectangle([i, 20, i + 25, height - 20], fill=(220, 190 - (i % 90), 80))
    elif pattern == 2:
        for j in range(0, height, 45):
            draw.ellipse([30, j, width - 30, j + 25], fill=(40, 180, 110))
    elif pattern == 3:
        draw.polygon([(20, 20), (width - 20, 40), (width // 2, height - 20)], fill=(230, 80, 70))
    else:
        draw.line([(0, 0), (width, height)], fill=(240, 240, 240), width=18)
    buf = io.BytesIO()
    if exif_bytes:
        img.save(buf, format="JPEG", exif=exif_bytes, quality=90)
    else:
        img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _png_bytes(width: int = 800, height: int = 600, text_chunks: dict | None = None) -> bytes:
    img = Image.new("RGB", (width, height), color=(50, 90, 130))
    buf = io.BytesIO()
    if text_chunks:
        info = PngImagePlugin.PngInfo()
        for k, v in text_chunks.items():
            info.add_text(k, v)
        img.save(buf, format="PNG", pnginfo=info)
    else:
        img.save(buf, format="PNG")
    return buf.getvalue()


def _inject_xmp_into_jpeg(jpeg_bytes: bytes, xmp_xml: str) -> bytes:
    payload = b"http://ns.adobe.com/xap/1.0/\x00" + xmp_xml.encode("utf-8")
    seg_len = len(payload) + 2
    app1 = b"\xff\xe1" + struct.pack(">H", seg_len) + payload
    return jpeg_bytes[:2] + app1 + jpeg_bytes[2:]


def _inject_c2pa_app11_into_jpeg(jpeg_bytes: bytes, body: str) -> bytes:
    payload = b"JP\x00\x00jumbc2pa" + body.encode("utf-8")
    seg_len = len(payload) + 2
    app11 = b"\xff\xeb" + struct.pack(">H", seg_len) + payload
    return jpeg_bytes[:2] + app11 + jpeg_bytes[2:]


def _citizen_auth_header(citizen_id: str = "cit_policy_1") -> dict[str, str]:
    token = create_access_token(
        subject=citizen_id,
        role="citizen",
    )
    return {"Authorization": f"Bearer {token}"}


def test_exif_timezone_ist_default_and_offset_override():
    # Naive EXIF defaults to Asia/Kolkata (+05:30)
    dt_ist, src_ist = parse_exif_datetime_with_tz("2026:12:07 15:30:00", None)
    assert src_ist == "ist_default"
    assert dt_ist == datetime(2026, 12, 7, 10, 0, 0, tzinfo=timezone.utc)

    # OffsetTimeOriginal overrides default IST
    dt_utc, src_off = parse_exif_datetime_with_tz("2026:12:07 15:30:00", "+00:00")
    assert src_off == "offset_tag"
    assert dt_utc == datetime(2026, 12, 7, 15, 30, 0, tzinfo=timezone.utc)


def test_policy_rejects_screenshots_ai_editing_and_forwards():
    geo = get_geofence_service()

    # 1. PNG without live_session -> SCREENSHOT_REJECTED
    png = _png_bytes(800, 600)
    out = evaluate_evidence(
        image_bytes=png,
        filename="upload.png",
        mime_type="image/png",
        img=Image.open(io.BytesIO(png)),
        exif_tags={},
        exif_make=None,
        exif_model=None,
        exif_software=None,
        exif_lat=None,
        exif_lng=None,
        exif_raw_bytes=None,
        pin_lat=12.2850,
        pin_lng=76.6350,
        browser_lat=12.2850,
        browser_lng=76.6350,
        live_session_valid=False,
        exif_in_mysuru=True,
        browser_in_mysuru=True,
        geofence_checker=geo,
    )
    assert not out.accepted
    assert out.rejection_code == "SCREENSHOT_REJECTED"

    # 2. PNG with Stable Diffusion parameters -> AI_GENERATED_IMAGE
    sd_png = _png_bytes(600, 600, {"parameters": "pothole, Steps: 20, CFG scale: 7"})
    out_sd = evaluate_evidence(
        image_bytes=sd_png,
        filename="gen.png",
        mime_type="image/png",
        img=Image.open(io.BytesIO(sd_png)),
        exif_tags={},
        exif_make=None,
        exif_model=None,
        exif_software=None,
        exif_lat=None,
        exif_lng=None,
        exif_raw_bytes=None,
        pin_lat=12.2850,
        pin_lng=76.6350,
        browser_lat=12.2850,
        browser_lng=76.6350,
        live_session_valid=True,
        exif_in_mysuru=True,
        browser_in_mysuru=True,
    )
    assert not out_sd.accepted
    assert out_sd.rejection_code == "AI_GENERATED_IMAGE"

    # 3. JPEG with XMP IPTC DigitalSourceType trainedAlgorithmicMedia -> AI_GENERATED_IMAGE
    xmp = '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/></rdf:RDF></x:xmpmeta>'
    xmp_jpeg = _inject_xmp_into_jpeg(make_mysuru_jpeg(), xmp)
    out_xmp = evaluate_evidence(
        image_bytes=xmp_jpeg,
        filename="cam.jpg",
        mime_type="image/jpeg",
        img=Image.open(io.BytesIO(xmp_jpeg)),
        exif_tags={},
        exif_make="Xiaomi",
        exif_model="Redmi Note 13",
        exif_software="Camera",
        exif_lat=12.2850,
        exif_lng=76.6350,
        exif_raw_bytes=None,
        pin_lat=12.2850,
        pin_lng=76.6350,
        browser_lat=12.2850,
        browser_lng=76.6350,
        live_session_valid=False,
        exif_in_mysuru=True,
        browser_in_mysuru=True,
    )
    assert not out_xmp.accepted
    assert out_xmp.rejection_code == "AI_GENERATED_IMAGE"

    # 4. JPEG with C2PA JUMBF AI assertion -> AI_GENERATED_IMAGE
    c2pa_jpeg = _inject_c2pa_app11_into_jpeg(make_mysuru_jpeg(), '{"digitalSourceType":"trainedAlgorithmicMedia"}')
    out_c2pa = evaluate_evidence(
        image_bytes=c2pa_jpeg,
        filename="cam.jpg",
        mime_type="image/jpeg",
        img=Image.open(io.BytesIO(c2pa_jpeg)),
        exif_tags={},
        exif_make="Xiaomi",
        exif_model="Redmi Note 13",
        exif_software="Camera",
        exif_lat=12.2850,
        exif_lng=76.6350,
        exif_raw_bytes=None,
        pin_lat=12.2850,
        pin_lng=76.6350,
        browser_lat=12.2850,
        browser_lng=76.6350,
        live_session_valid=False,
        exif_in_mysuru=True,
        browser_in_mysuru=True,
    )
    assert not out_c2pa.accepted
    assert out_c2pa.rejection_code == "AI_GENERATED_IMAGE"

    # 5. JPEG cropped so PixelXDimension mismatches actual dims -> EDITED_IMAGE
    raw_exif = build_exif_bytes(lat=12.2850, lng=76.6350)
    cropped_jpg = _jpeg_bytes(600, 600, raw_exif)
    fake_tags = {
        "EXIF DateTimeOriginal": datetime.now(timezone.utc).strftime("%Y:%m:%d %H:%M:%S"),
        "EXIF OffsetTimeOriginal": "+00:00",
        "EXIF ExifImageWidth": 4000,
        "EXIF ExifImageLength": 3000,
    }
    out_dim = evaluate_evidence(
        image_bytes=cropped_jpg,
        filename="cropped.jpg",
        mime_type="image/jpeg",
        img=Image.open(io.BytesIO(cropped_jpg)),
        exif_tags=fake_tags,
        exif_make="Samsung",
        exif_model="Galaxy S23",
        exif_software="Camera v1.0",
        exif_lat=12.2850,
        exif_lng=76.6350,
        exif_raw_bytes=None,
        pin_lat=12.2850,
        pin_lng=76.6350,
        browser_lat=12.2850,
        browser_lng=76.6350,
        live_session_valid=False,
        exif_in_mysuru=True,
        browser_in_mysuru=True,
    )
    assert not out_dim.accepted
    assert out_dim.rejection_code == "EDITED_IMAGE"

    # 6. WhatsApp filename forward -> MESSAGING_FORWARD_REJECTED
    stripped_jpg = _jpeg_bytes(1600, 1200)
    out_wa = evaluate_evidence(
        image_bytes=stripped_jpg,
        filename="IMG-20261207-WA0004.jpg",
        mime_type="image/jpeg",
        img=Image.open(io.BytesIO(stripped_jpg)),
        exif_tags={},
        exif_make=None,
        exif_model=None,
        exif_software=None,
        exif_lat=None,
        exif_lng=None,
        exif_raw_bytes=None,
        pin_lat=12.2850,
        pin_lng=76.6350,
        browser_lat=12.2850,
        browser_lng=76.6350,
        live_session_valid=False,
        exif_in_mysuru=True,
        browser_in_mysuru=True,
    )
    assert not out_wa.accepted
    assert out_wa.rejection_code == "MESSAGING_FORWARD_REJECTED"


@pytest.mark.asyncio
async def test_api_rejects_bad_photos_before_db_storage_or_email(
    client, auth_database, complaints_database, monkeypatch
):
    await complaints_database.departments.insert_one(
        {"code": "PWD", "name": "Public Works Department", "email": "pwd@mysuru.gov.in"}
    )
    await complaints_database.departments.insert_one(
        {"code": "SWM", "name": "Solid Waste Management", "email": "swm@mysuru.gov.in"}
    )
    citizen_repo = CitizenRepository()
    await citizen_repo.create_citizen(
        full_name="Policy Tester",
        email="citizen.policy@example.com",
        password_hash="$argon2id$v=19$m=65536,t=3,p=4$fakehash",
        pincode="570001",
        address="123 Mysuru",
        language="en",
        policy_version="1.0",
    )
    await citizen_repo.col.update_one(
        {"email": "citizen.policy@example.com"},
        {"$set": {"email_verified": True}},
    )
    cit_doc = await citizen_repo.get_by_email("citizen.policy@example.com")
    cit_id = str(cit_doc["_id"])

    # Spy on email dispatch so we prove zero emails are sent on rejected uploads
    dept_email_spy = AsyncMock()
    cit_email_spy = AsyncMock()
    monkeypatch.setattr(
        "app.services.email_service.EmailService.send_complaint_filed_department_email",
        dept_email_spy,
    )
    monkeypatch.setattr(
        "app.services.email_service.EmailService.send_complaint_filed_citizen_email",
        cit_email_spy,
    )

    from app.core.config import settings

    headers = _citizen_auth_header(cit_id)
    monkeypatch.setattr(settings, "EVIDENCE_LOCATION_GATE_ENABLED", True)
    monkeypatch.setattr(settings, "EVIDENCE_ALLOW_SOCIAL_OR_DOWNLOADED", False)

    # 1. Stripped JPEG without capture session -> 422 MISSING_CAPTURE_PROOF / MESSAGING_FORWARD_REJECTED
    stripped = _jpeg_bytes(900, 700, pattern=1)
    resp = await client.post(
        "/api/v1/complaints",
        headers=headers,
        data={"category": "pothole", "lat": "12.2850", "lng": "76.6350"},
        files={"photo": ("downloaded_photo.jpg", stripped, "image/jpeg")},
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "MISSING_CAPTURE_PROOF"

    # Zero complaints, zero media bytes, zero emails, 1 zero-byte rejection logged
    assert await complaints_database.complaints.count_documents({}) == 0
    assert await complaints_database.media_files.count_documents({}) == 0
    assert await complaints_database.evidence_rejections.count_documents({}) == 1
    rej_doc = await complaints_database.evidence_rejections.find_one({})
    assert "bytes" not in rej_doc
    dept_email_spy.assert_not_awaited()
    cit_email_spy.assert_not_awaited()

    # 2. Same rejected file resubmitted -> PREVIOUSLY_REJECTED_IMAGE
    resp_repeat = await client.post(
        "/api/v1/complaints",
        headers=headers,
        data={"category": "pothole", "lat": "12.2850", "lng": "76.6350"},
        files={"photo": ("renamed.jpg", stripped, "image/jpeg")},
    )
    assert resp_repeat.status_code == 422
    assert resp_repeat.json()["error"]["code"] == "PREVIOUSLY_REJECTED_IMAGE"

    # 3. Valid capture session accepts EXIF-less live webcam JPEG at 1280x720 with near browser GPS
    sess_resp = await client.post(
        "/api/v1/complaints/capture-sessions",
        headers=headers,
        json={"pin_lat": 12.2850, "pin_lng": 76.6350},
    )
    assert sess_resp.status_code == 201
    session_id = sess_resp.json()["session_id"]

    live_jpg = _jpeg_bytes(1280, 720, pattern=2)
    live_resp = await client.post(
        "/api/v1/complaints",
        headers=headers,
        data={
            "category": "garbage",
            "lat": "12.2850",
            "lng": "76.6350",
            "browser_lat": "12.2851",
            "browser_lng": "76.6351",
            "capture_method": "web_camera",
            "capture_session_id": session_id,
        },
        files={"photo": ("live_capture.jpg", live_jpg, "image/jpeg")},
    )
    assert live_resp.status_code == 201
    assert await complaints_database.complaints.count_documents({}) == 1
    assert await complaints_database.media_files.count_documents({}) == 2

    # 4. Reusing the same capture session MUST fail
    live_jpg_2 = _jpeg_bytes(1280, 721, pattern=3)
    replay_resp = await client.post(
        "/api/v1/complaints",
        headers=headers,
        data={
            "category": "garbage",
            "lat": "12.2850",
            "lng": "76.6350",
            "browser_lat": "12.2851",
            "browser_lng": "76.6351",
            "capture_method": "web_camera",
            "capture_session_id": session_id,
        },
        files={"photo": ("live_capture_2.jpg", live_jpg_2, "image/jpeg")},
    )
    assert replay_resp.status_code == 422
    assert replay_resp.json()["error"]["code"] == "CAPTURE_SESSION_USED"

    # 5. Live session without browser location MUST fail
    sess_2 = (
        await client.post(
            "/api/v1/complaints/capture-sessions",
            headers=headers,
            json={"pin_lat": 12.2850, "pin_lng": 76.6350},
        )
    ).json()["session_id"]
    no_loc_resp = await client.post(
        "/api/v1/complaints",
        headers=headers,
        data={
            "category": "pothole",
            "lat": "12.2850",
            "lng": "76.6350",
            "capture_method": "web_camera",
            "capture_session_id": sess_2,
        },
        files={"photo": ("live_no_loc.jpg", _jpeg_bytes(1024, 768), "image/jpeg")},
    )
    assert no_loc_resp.status_code == 422
    assert no_loc_resp.json()["error"]["code"] == "MISSING_LOCATION_PROOF"

    # 6. Stale EXIF (>24h old) -> STALE_PHOTO
    stale_time = datetime.now(timezone.utc) - timedelta(hours=30)
    stale_jpg = _jpeg_bytes(800, 600, build_exif_bytes(captured_at=stale_time))
    stale_resp = await client.post(
        "/api/v1/complaints",
        headers=headers,
        data={"category": "pothole", "lat": "12.2850", "lng": "76.6350"},
        files={"photo": ("stale.jpg", stale_jpg, "image/jpeg")},
    )
    assert stale_resp.status_code == 422
    assert stale_resp.json()["error"]["code"] == "STALE_PHOTO"

    # 7. PNG with A1111 'parameters' chunk through full API -> AI_GENERATED_IMAGE
    ai_png = _png_bytes(800, 600, text_chunks={"parameters": "Steps: 25, Sampler: Euler a"})
    ai_resp = await client.post(
        "/api/v1/complaints",
        headers=headers,
        data={"category": "pothole", "lat": "12.2850", "lng": "76.6350"},
        files={"photo": ("ai_gen.png", ai_png, "image/png")},
    )
    assert ai_resp.status_code == 422
    assert ai_resp.json()["error"]["code"] == "AI_GENERATED_IMAGE"


def test_log_formatter_scrubs_secrets_and_emails():
    raw_msg = "Sent email to citizen.user@mysuru.gov.in using Bearer sk_test_abc123456"
    scrubbed = scrub_sensitive_text(raw_msg)
    assert "citizen.user@mysuru.gov.in" not in scrubbed
    assert "sk_test_abc123456" not in scrubbed

    formatter = JSONFormatter()
    record = logging.LogRecord(
        name="go24.test",
        level=logging.INFO,
        pathname="test.py",
        lineno=1,
        msg="Failed login for officer@mysuru.gov.in",
        args=(),
        exc_info=None,
    )
    record.token = "secret-jwt-value"
    record.email = "officer@mysuru.gov.in"
    out = formatter.format(record)
    assert "officer@mysuru.gov.in" not in out
    assert "secret-jwt-value" not in out


def test_evidence_rejection_report_summarizer_has_no_pii():
    from scripts.evidence_rejection_report import summarize_rejections

    docs = [
        {
            "reason_code": "SCREENSHOT_REJECTED",
            "rules_version": "1.0.0",
            "exif_software": "",
            "pin_lat": 12.2850,
            "pin_lng": 76.6350,
            "browser_lat": 12.2851,
            "browser_lng": 76.6351,
            "created_at": datetime(2026, 12, 7, 10, 0, tzinfo=timezone.utc),
        },
        {
            "reason_code": "LOCATION_MISMATCH",
            "rules_version": "1.0.0",
            "exif_software": "Snapseed",
            "pin_lat": 12.2850,
            "pin_lng": 76.6350,
            "browser_lat": 12.3500,
            "browser_lng": 76.7000,
            "created_at": datetime(2026, 12, 7, 11, 0, tzinfo=timezone.utc),
        },
    ]
    summary = summarize_rejections(docs)
    assert summary["total"] == 2
    assert summary["by_reason"]["SCREENSHOT_REJECTED"] == 1
    assert summary["by_reason"]["LOCATION_MISMATCH"] == 1
    assert summary["by_distance_bucket"]["<=100m"] == 1
    assert summary["by_distance_bucket"][">1000m"] == 1
    assert summary["top_software_tags"]["Snapseed"] == 1


def test_parse_ist_date_range_covers_ist_midnight_boundaries():
    from app.core.utils import parse_ist_date_range

    utc_from, utc_to = parse_ist_date_range("2026-12-07", "2026-12-07")
    assert utc_from == datetime(2026, 12, 6, 18, 30, 0, tzinfo=timezone.utc)
    assert utc_to == datetime(2026, 12, 7, 18, 29, 59, 999999, tzinfo=timezone.utc)

    # 00:05 IST on 2026-12-07 == 18:35Z on 2026-12-06 (must match 2026-12-07 IST)
    early_ist = datetime(2026, 12, 6, 18, 35, 0, tzinfo=timezone.utc)
    # 23:55 IST on 2026-12-07 == 18:25Z on 2026-12-07 (must match 2026-12-07 IST)
    late_ist = datetime(2026, 12, 7, 18, 25, 0, tzinfo=timezone.utc)
    assert utc_from <= early_ist <= utc_to
    assert utc_from <= late_ist <= utc_to


def test_relaxed_flags_allow_social_downloaded_and_off_location_while_rejecting_ai():
    img_bytes = _jpeg_bytes(900, 700, pattern=1)
    # 1. Social/downloaded WhatsApp photo with distant EXIF/browser GPS -> accepted when relaxed
    out_ok = evaluate_evidence(
        image_bytes=img_bytes,
        filename="WhatsApp Image 2026-12-08.jpg",
        mime_type="image/jpeg",
        img=Image.open(io.BytesIO(img_bytes)),
        exif_tags={},
        exif_make=None,
        exif_model=None,
        exif_software=None,
        exif_lat=12.9716,
        exif_lng=77.5946,
        exif_raw_bytes=None,
        pin_lat=12.2850,
        pin_lng=76.6350,
        browser_lat=None,
        browser_lng=None,
        live_session_valid=False,
        exif_in_mysuru=False,
        location_gate_enabled=False,
        allow_social_or_downloaded=True,
    )
    assert out_ok.accepted is True
    assert out_ok.capture_path == "unverified_upload"
    assert "location_gate_disabled_temp" in out_ok.signals
    assert "social_or_downloaded_allowed_temp" in out_ok.signals

    # 2. AI-generated marker -> STILL rejected even when relaxed
    out_ai = evaluate_evidence(
        image_bytes=img_bytes,
        filename="downloaded_ai.jpg",
        mime_type="image/jpeg",
        img=Image.open(io.BytesIO(img_bytes)),
        exif_tags={},
        exif_make=None,
        exif_model=None,
        exif_software="Midjourney v6",
        exif_lat=None,
        exif_lng=None,
        exif_raw_bytes=None,
        pin_lat=12.2850,
        pin_lng=76.6350,
        browser_lat=None,
        browser_lng=None,
        live_session_valid=False,
        location_gate_enabled=False,
        allow_social_or_downloaded=True,
    )
    assert out_ai.accepted is False
    assert out_ai.rejection_code == "AI_GENERATED_IMAGE"
    assert (
        out_ai.rejection_reason
        == "AI-generated images are not accepted. Please retry and use another image."
    )

    # 3. Downloaded PNG / screenshot filename / editing software -> ACCEPTED when relaxed
    png_buf = io.BytesIO()
    Image.new("RGB", (1080, 2400), color=(90, 120, 150)).save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()
    out_png = evaluate_evidence(
        image_bytes=png_bytes,
        filename="Screenshot_2026-12-30-social.png",
        mime_type="image/png",
        img=Image.open(io.BytesIO(png_bytes)),
        exif_tags={},
        exif_make=None,
        exif_model=None,
        exif_software="Adobe Photoshop 2025",
        exif_lat=None,
        exif_lng=None,
        exif_raw_bytes=None,
        pin_lat=12.2850,
        pin_lng=76.6350,
        browser_lat=None,
        browser_lng=None,
        live_session_valid=False,
        location_gate_enabled=False,
        allow_social_or_downloaded=True,
    )
    assert out_png.accepted is True
    assert out_png.capture_path == "unverified_upload"
    assert out_png.checks["editing_markers"] == "flag"

