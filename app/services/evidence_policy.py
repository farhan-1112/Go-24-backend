"""Pre-create evidence authenticity, capture provenance, and geo-temporal gate."""

import io
import json
import logging
import re
import struct
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import imagehash
from defusedxml import ElementTree as DefusedET
from PIL import Image, ImageOps

from app.core.utils import haversine_distance_meters

logger = logging.getLogger("go24.evidence.policy")

_MARKERS_PATH = Path(__file__).resolve().parent / "evidence_markers.json"
_IST_TZ = ZoneInfo("Asia/Kolkata")
_OFFSET_RE = re.compile(r"^([+-])(\d{2}):?(\d{2})$")
_MAX_METADATA_SCAN_BYTES = 512 * 1024


@lru_cache(maxsize=1)
def load_evidence_markers() -> Dict[str, Any]:
    """Loads externalized marker definitions and rules_version from JSON."""
    with _MARKERS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@dataclass
class EvidencePolicyOutcome:
    accepted: bool
    capture_path: str  # "camera_original", "live_session", or "rejected"
    rejection_code: Optional[str] = None
    rejection_reason: Optional[str] = None
    rules_version: str = "1.0.0"
    checks: Dict[str, str] = field(default_factory=dict)
    signals: List[str] = field(default_factory=list)
    gps_distance_m: Optional[float] = None
    browser_distance_m: Optional[float] = None
    exif_timezone_source: str = "none"
    resolved_captured_at: Optional[datetime] = None


def parse_exif_datetime_with_tz(
    dt_raw: Optional[str],
    offset_raw: Optional[str] = None,
) -> Tuple[Optional[datetime], str]:
    """Parses EXIF DateTimeOriginal using OffsetTimeOriginal or defaults naive to Asia/Kolkata."""
    if not dt_raw:
        return None, "none"

    cleaned = str(dt_raw).replace("\x00", "").strip()
    if not cleaned:
        return None, "none"

    parsed: Optional[datetime] = None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M"):
        try:
            parsed = datetime.strptime(cleaned, fmt)
            break
        except ValueError:
            continue
    if parsed is None:
        return None, "none"

    tz_source = "ist_default"
    tzinfo: Any = _IST_TZ
    if offset_raw:
        off_clean = str(offset_raw).replace("\x00", "").strip()
        if off_clean.upper() == "Z":
            tzinfo = timezone.utc
            tz_source = "offset_tag"
        else:
            match = _OFFSET_RE.match(off_clean)
            if match:
                sign = 1 if match.group(1) == "+" else -1
                hours = int(match.group(2))
                minutes = int(match.group(3))
                if hours <= 14 and minutes < 60:
                    tzinfo = timezone(sign * timedelta(hours=hours, minutes=minutes))
                    tz_source = "offset_tag"

    aware = parsed.replace(tzinfo=tzinfo)
    return aware.astimezone(timezone.utc), tz_source


def _extract_metadata_regions(image_bytes: bytes, mime_type: str) -> List[bytes]:
    """Extracts container metadata regions without scanning raw compressed pixel streams."""
    regions: List[bytes] = []
    if len(image_bytes) < 12:
        return regions

    if mime_type == "image/jpeg" and image_bytes.startswith(b"\xff\xd8"):
        pos = 2
        n = len(image_bytes)
        while pos + 4 <= n:
            if image_bytes[pos] != 0xFF:
                break
            marker = image_bytes[pos + 1]
            if marker in (0xDA, 0xD9):  # SOS or EOI: stop before pixel stream
                break
            if 0xD0 <= marker <= 0xD7 or marker == 0x01 or marker == 0x00:
                pos += 2
                continue
            seg_len = struct.unpack(">H", image_bytes[pos + 2 : pos + 4])[0]
            if seg_len < 2 or pos + 2 + seg_len > n:
                break
            if marker in (0xE1, 0xEB, 0xED, 0xFE):  # APP1, APP11(JUMBF), APP13(IPTC), COM
                regions.append(image_bytes[pos + 4 : pos + 2 + seg_len])
            pos += 2 + seg_len
            if sum(len(r) for r in regions) >= _MAX_METADATA_SCAN_BYTES:
                break
    elif mime_type == "image/png" and image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        pos = 8
        n = len(image_bytes)
        while pos + 12 <= n:
            chunk_len = struct.unpack(">I", image_bytes[pos : pos + 4])[0]
            chunk_type = image_bytes[pos + 4 : pos + 8]
            data_start = pos + 8
            data_end = data_start + chunk_len
            if data_end + 4 > n:
                break
            if chunk_type not in (b"IDAT", b"IEND"):
                regions.append(chunk_type + b":" + image_bytes[data_start:data_end])
            pos = data_end + 4
            if chunk_type == b"IEND" or sum(len(r) for r in regions) >= _MAX_METADATA_SCAN_BYTES:
                break
    elif mime_type == "image/webp" and image_bytes.startswith(b"RIFF"):
        pos = 12
        n = len(image_bytes)
        while pos + 8 <= n:
            chunk_id = image_bytes[pos : pos + 4]
            chunk_size = struct.unpack("<I", image_bytes[pos + 4 : pos + 8])[0]
            data_start = pos + 8
            data_end = data_start + chunk_size
            if data_end > n:
                break
            if chunk_id in (b"EXIF", b"XMP ", b"C2PA", b"c2pa"):
                regions.append(chunk_id + b":" + image_bytes[data_start:data_end])
            pos = data_end + (chunk_size % 2)
            if sum(len(r) for r in regions) >= _MAX_METADATA_SCAN_BYTES:
                break

    return regions


def _inspect_xmp_blocks(regions: List[bytes], markers: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """Parses XMP/XML fragments safely using defusedxml and scans for AI/editing markers."""
    ai_dst_values = set(markers.get("iptc_ai_digital_source_types", []))
    ai_keywords = [k.lower() for k in markers.get("ai_generator_keywords", [])]
    edit_keywords = [k.lower() for k in markers.get("editing_software_keywords", [])]

    for region in regions:
        text = region.decode("utf-8", errors="ignore")
        lower_text = text.lower()
        for dst in ai_dst_values:
            if dst in lower_text:
                return "ai_xmp_digital_source_type", dst

        for match in re.finditer(r"<(?:x:xmpmeta|rdf:RDF)\b.*?</(?:x:xmpmeta|rdf:RDF)>", text, re.DOTALL):
            xml_fragment = match.group(0)
            try:
                root = DefusedET.fromstring(xml_fragment)
            except Exception:
                continue
            for elem in root.iter():
                tag_lower = elem.tag.lower()
                val_text = (elem.text or "").strip().lower()
                if "digitalsourcetype" in tag_lower and val_text:
                    if any(dst in val_text for dst in ai_dst_values):
                        return "ai_xmp_digital_source_type", val_text
                if any(attr_k in tag_lower for attr_k in ("creatortool", "software", "history")):
                    if any(kw in val_text for kw in ai_keywords):
                        return "ai_xmp_generator", val_text
                    if any(kw in val_text for kw in edit_keywords):
                        return "edit_xmp_tool", val_text
                for attr_k, attr_v in elem.attrib.items():
                    ak_low = attr_k.lower()
                    av_low = str(attr_v).lower()
                    if "digitalsourcetype" in ak_low and any(dst in av_low for dst in ai_dst_values):
                        return "ai_xmp_digital_source_type", av_low
                    if any(k in ak_low for k in ("creatortool", "software", "history")):
                        if any(kw in av_low for kw in ai_keywords):
                            return "ai_xmp_generator", av_low
                        if any(kw in av_low for kw in edit_keywords):
                            return "edit_xmp_tool", av_low

        if any(kw in lower_text for kw in ai_keywords if len(kw) >= 5):
            # Guard against matching plain camera metadata by requiring XMP/IPTC context
            if "xmp" in lower_text or "iptc" in lower_text or "c2pa" in lower_text or "adobe" in lower_text:
                matched = next(kw for kw in ai_keywords if len(kw) >= 5 and kw in lower_text)
                return "ai_metadata_keyword", matched

    return None, None


_C2PA_PROBE_DONE = False
_C2PA_MODULE: Any = None


def _get_c2pa_module() -> Any:
    global _C2PA_PROBE_DONE, _C2PA_MODULE
    if _C2PA_PROBE_DONE:
        return _C2PA_MODULE
    _C2PA_PROBE_DONE = True
    c2pa_loggers = [logging.getLogger("c2pa"), logging.getLogger("c2pa.loader")]
    prev_states = [(lg, lg.disabled, lg.level) for lg in c2pa_loggers]
    for lg in c2pa_loggers:
        lg.disabled = True
        lg.setLevel(logging.CRITICAL)
    try:
        import c2pa  # type: ignore

        _C2PA_MODULE = c2pa
    except Exception:
        _C2PA_MODULE = None
    finally:
        for lg, prev_dis, prev_lvl in prev_states:
            lg.disabled = prev_dis
            lg.setLevel(prev_lvl)
    return _C2PA_MODULE


def _inspect_c2pa(
    image_bytes: bytes, mime_type: str, regions: List[bytes], markers: Dict[str, Any]
) -> Tuple[str, Optional[str]]:
    """Checks C2PA manifests via optional c2pa SDK when runnable plus structural JUMBF fallback.

    Returns (status, detail) where status is one of: 'none', 'ai_generated', 'camera_valid'.
    """
    ai_dst_values = set(markers.get("iptc_ai_digital_source_types", []))
    ai_keywords = [k.lower() for k in markers.get("ai_generator_keywords", [])]

    c2pa = _get_c2pa_module()
    if c2pa is not None:
        try:
            with c2pa.Reader(mime_type, io.BytesIO(image_bytes)) as reader:
                manifest_json = reader.json()
                if manifest_json:
                    mj_low = manifest_json.lower()
                    if any(dst in mj_low for dst in ai_dst_values) or any(
                        kw in mj_low for kw in ai_keywords
                    ):
                        return "ai_generated", "c2pa_sdk_ai_assertion"
                    return "camera_valid", "c2pa_sdk_verified"
        except Exception:
            pass

    for region in regions:
        head = region[:64]
        low = region.decode("utf-8", errors="ignore").lower()
        has_jumbf = (
            b"c2pa" in head
            or b"jumb" in head
            or b"caBX" in head
            or b"C2PA" in head
            or "c2pa" in low and ("jumb" in low or "claim" in low or "manifest" in low)
        )
        if not has_jumbf:
            continue
        if any(dst in low for dst in ai_dst_values) or any(kw in low for kw in ai_keywords):
            return "ai_generated", "c2pa_jumbf_ai_marker"
        return "camera_valid", "c2pa_jumbf_present"

    return "none", None


def _inspect_png_chunks(
    img: Image.Image,
    image_bytes: bytes,
    markers: Dict[str, Any],
    mime_type: str = "",
) -> Optional[str]:
    """Detects Stable Diffusion / ComfyUI / Midjourney / AI parameters in PNG text chunks."""
    fmt = (img.format or "").upper()
    if fmt != "PNG" and mime_type.lower() != "image/png" and not image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return None

    ai_keys = {k.lower() for k in markers.get("ai_png_chunk_keys", [])}
    ai_keywords = [k.lower() for k in markers.get("ai_generator_keywords", [])]

    text_map: Dict[str, str] = {}
    if hasattr(img, "text") and isinstance(img.text, dict):
        for k, v in img.text.items():
            text_map[str(k)] = str(v)
    for k, v in img.info.items():
        if isinstance(v, (str, bytes)):
            text_map[str(k)] = v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else v

    for k, v in text_map.items():
        kl = k.lower()
        vl = v.lower()
        if kl in ai_keys:
            return f"png_chunk:{kl}"
        if any(kw in vl for kw in ai_keywords):
            return f"png_text:{kl}"

    # Also inspect raw tEXt / iTXt chunk names directly in case Pillow skips non-standard keys
    pos = 8
    n = len(image_bytes)
    while pos + 12 <= n:
        clen = struct.unpack(">I", image_bytes[pos : pos + 4])[0]
        ctype = image_bytes[pos + 4 : pos + 8]
        dstart = pos + 8
        dend = dstart + clen
        if dend + 4 > n:
            break
        if ctype in (b"tEXt", b"iTXt", b"zTXt"):
            key_bytes = image_bytes[dstart:dend].split(b"\x00", 1)[0]
            key_str = key_bytes.decode("latin-1", errors="ignore").strip().lower()
            if key_str in ai_keys:
                return f"png_raw_chunk:{key_str}"
        pos = dend + 4
        if ctype == b"IEND":
            break

    return None


def _is_screenshot_resolution(width: int, height: int, markers: Dict[str, Any]) -> bool:
    pair = sorted((int(width), int(height)))
    for rw, rh in markers.get("phone_screenshot_resolutions", []):
        if pair == sorted((int(rw), int(rh))):
            return True
    return False


def _extract_exif_dims(exif_tags: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    def _to_int(tag_val: Any) -> Optional[int]:
        if tag_val is None:
            return None
        vals = getattr(tag_val, "values", None)
        if isinstance(vals, (list, tuple)) and vals:
            try:
                return int(vals[0])
            except (TypeError, ValueError):
                return None
        try:
            return int(str(tag_val).strip())
        except (TypeError, ValueError):
            return None

    w = _to_int(exif_tags.get("EXIF ExifImageWidth") or exif_tags.get("Image ImageWidth"))
    h = _to_int(exif_tags.get("EXIF ExifImageLength") or exif_tags.get("Image ImageLength"))
    if w and h and w > 0 and h > 0:
        return w, h
    return None


def evaluate_evidence(
    *,
    image_bytes: bytes,
    filename: str,
    mime_type: str,
    img: Image.Image,
    exif_tags: Dict[str, Any],
    exif_make: Optional[str],
    exif_model: Optional[str],
    exif_software: Optional[str],
    exif_lat: Optional[float],
    exif_lng: Optional[float],
    exif_raw_bytes: Optional[bytes],
    pin_lat: float,
    pin_lng: float,
    browser_lat: Optional[float],
    browser_lng: Optional[float],
    live_session_valid: bool,
    geofence_checker: Any = None,
    exif_in_mysuru: Optional[bool] = None,
    browser_in_mysuru: Optional[bool] = None,
    max_age_hours: float = 24.0,
    max_future_skew_minutes: float = 10.0,
    gps_max_distance_m: float = 1000.0,
    location_gate_enabled: bool = True,
    allow_social_or_downloaded: bool = False,
    now_utc: Optional[datetime] = None,
) -> EvidencePolicyOutcome:
    """Evaluates whether an uploaded complaint photo satisfies the strict authenticity gate."""
    markers = load_evidence_markers()
    rules_version = str(markers.get("rules_version", "1.0.0"))
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    raw_w, raw_h = img.size
    transposed = ImageOps.exif_transpose(img)
    actual_w, actual_h = transposed.size
    fname_lower = Path(filename or "").name.lower()
    img_format = (img.format or "").upper()
    if not img_format:
        if mime_type.lower() == "image/png" or image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            img_format = "PNG"
        elif mime_type.lower() == "image/webp":
            img_format = "WEBP"
        elif mime_type.lower() in ("image/jpeg", "image/jpg"):
            img_format = "JPEG"
    signals: List[str] = []
    checks: Dict[str, str] = {
        "capture_origin": "info",
        "ai_markers": "pass",
        "editing_markers": "pass",
        "exif_consistency": "info",
        "timestamp_freshness": "info",
        "location_match": "info",
        "c2pa_manifest": "info",
        "makernote_present": "info",
    }

    def _reject(code: str, reason: str, check_key: str) -> EvidencePolicyOutcome:
        checks[check_key] = "fail"
        return EvidencePolicyOutcome(
            accepted=False,
            capture_path="rejected",
            rejection_code=code,
            rejection_reason=reason,
            rules_version=rules_version,
            checks=checks,
            signals=signals,
            exif_timezone_source="none",
        )

    # 1. AI-generated markers (PNG chunks, XMP/IPTC DigitalSourceType, C2PA, Software)
    _AI_REJECT_MSG = (
        "AI-generated images are not accepted. Please retry and use another image."
    )
    png_ai = _inspect_png_chunks(img, image_bytes, markers, mime_type=mime_type)
    if png_ai:
        signals.append(png_ai)
        return _reject("AI_GENERATED_IMAGE", _AI_REJECT_MSG, "ai_markers")

    regions = _extract_metadata_regions(image_bytes, mime_type)
    xmp_flag, xmp_detail = _inspect_xmp_blocks(regions, markers)
    if xmp_flag and xmp_flag.startswith("ai_"):
        signals.append(f"{xmp_flag}:{xmp_detail}")
        return _reject("AI_GENERATED_IMAGE", _AI_REJECT_MSG, "ai_markers")

    c2pa_status, c2pa_detail = _inspect_c2pa(image_bytes, mime_type, regions, markers)
    if c2pa_status == "ai_generated":
        signals.append(c2pa_detail or "c2pa_ai_marker")
        checks["c2pa_manifest"] = "fail"
        return _reject("AI_GENERATED_IMAGE", _AI_REJECT_MSG, "ai_markers")
    if c2pa_status == "camera_valid":
        signals.append(c2pa_detail or "c2pa_verified")
        checks["c2pa_manifest"] = "pass"
    else:
        signals.append("c2pa_not_present")

    sw_low = (exif_software or "").lower()
    ai_kws = [k.lower() for k in markers.get("ai_generator_keywords", [])]
    desc_low = str(exif_tags.get("Image ImageDescription", "")).lower()
    comment_low = str(exif_tags.get("EXIF UserComment", "")).lower()
    if any(kw in sw_low or kw in desc_low or kw in comment_low for kw in ai_kws):
        signals.append("exif_ai_generator_keyword")
        return _reject("AI_GENERATED_IMAGE", _AI_REJECT_MSG, "ai_markers")

    # 2. Screenshot rejection (filename prefixes, PNG camera claims, exact screen dimensions)
    # Bypassed when allow_social_or_downloaded=True so non-AI downloads/social media images pass.
    ss_prefixes = [p.lower() for p in markers.get("screenshot_filename_prefixes", [])]
    if any(fname_lower.startswith(p) for p in ss_prefixes):
        signals.append("screenshot_filename")
        if not allow_social_or_downloaded:
            return _reject(
                "SCREENSHOT_REJECTED",
                "Screenshots cannot be used as complaint evidence. Please capture the issue directly with your camera.",
                "capture_origin",
            )
        checks["capture_origin"] = "flag"

    has_camera_make_model = bool(exif_make and exif_make.strip() and exif_model and exif_model.strip())
    has_exposure_tags = any(
        k in exif_tags
        for k in ("EXIF ExposureTime", "EXIF FNumber", "EXIF ISOSpeedRatings", "EXIF FocalLength")
    )

    if img_format == "PNG" and not live_session_valid:
        signals.append("png_without_live_session")
        if not allow_social_or_downloaded:
            return _reject(
                "SCREENSHOT_REJECTED",
                "PNG images and screenshots are not accepted directly. Use 'Take photo now' or your device camera.",
                "capture_origin",
            )
        checks["capture_origin"] = "flag"

    if _is_screenshot_resolution(actual_w, actual_h, markers) or _is_screenshot_resolution(
        raw_w, raw_h, markers
    ):
        if not live_session_valid and (not has_camera_make_model or not has_exposure_tags):
            signals.append(f"screenshot_resolution_{actual_w}x{actual_h}")
            if not allow_social_or_downloaded:
                return _reject(
                    "SCREENSHOT_REJECTED",
                    "This image matches a device screen resolution instead of a camera photo. Please take a fresh camera photo.",
                    "capture_origin",
                )
            checks["capture_origin"] = "flag"

    # 3. Editing software & EXIF internal consistency
    # In relaxed mode (allow_social_or_downloaded=True), flag instead of rejecting non-AI downloads.
    edit_kws = [k.lower() for k in markers.get("editing_software_keywords", [])]
    if sw_low and any(kw in sw_low for kw in edit_kws):
        signals.append(f"editing_software:{sw_low}")
        if not allow_social_or_downloaded:
            return _reject(
                "EDITED_IMAGE",
                "Photos saved by editing apps cannot be accepted. Please submit an unedited camera photo.",
                "editing_markers",
            )
        checks["editing_markers"] = "flag"
    if xmp_flag == "edit_xmp_tool":
        signals.append(f"xmp_edit_tool:{xmp_detail}")
        if not allow_social_or_downloaded:
            return _reject(
                "EDITED_IMAGE",
                "Image metadata shows editing-software processing. Please submit an unedited original photo.",
                "editing_markers",
            )
        checks["editing_markers"] = "flag"

    exif_dims = _extract_exif_dims(exif_tags)
    if exif_dims:
        ew, eh = exif_dims
        matches_raw = (
            abs(ew - raw_w) / max(ew, raw_w) <= 0.02 and abs(eh - raw_h) / max(eh, raw_h) <= 0.02
        )
        matches_transposed = (
            abs(ew - actual_w) / max(ew, actual_w) <= 0.02
            and abs(eh - actual_h) / max(eh, actual_h) <= 0.02
        )
        matches_swapped = (
            abs(ew - raw_h) / max(ew, raw_h) <= 0.02 and abs(eh - raw_w) / max(eh, raw_w) <= 0.02
        )
        if not (matches_raw or matches_transposed or matches_swapped):
            signals.append(f"exif_dims_{ew}x{eh}_vs_actual_{actual_w}x{actual_h}")
            if not allow_social_or_downloaded:
                checks["exif_consistency"] = "fail"
                return _reject(
                    "EDITED_IMAGE",
                    "Photo resolution does not match its EXIF metadata (cropped or altered image).",
                    "editing_markers",
                )
            checks["exif_consistency"] = "flag"
        else:
            checks["exif_consistency"] = "pass"

    # EXIF timestamp parsing (OffsetTimeOriginal if present, else Asia/Kolkata)
    dt_orig_raw = exif_tags.get("EXIF DateTimeOriginal")
    offset_raw = (
        exif_tags.get("EXIF OffsetTimeOriginal")
        or exif_tags.get("EXIF OffsetTimeDigitized")
        or exif_tags.get("Image OffsetTime")
    )
    dt_orig, tz_src = parse_exif_datetime_with_tz(
        str(dt_orig_raw) if dt_orig_raw else None,
        str(offset_raw) if offset_raw else None,
    )
    mod_dt_raw = exif_tags.get("Image DateTime")
    mod_offset = exif_tags.get("Image OffsetTime") or offset_raw
    mod_dt, _ = parse_exif_datetime_with_tz(
        str(mod_dt_raw) if mod_dt_raw else None,
        str(mod_offset) if mod_offset else None,
    )

    if dt_orig and mod_dt and (mod_dt - dt_orig) > timedelta(hours=6):
        signals.append("exif_modify_date_diverged")
        if not allow_social_or_downloaded:
            checks["exif_consistency"] = "fail"
            return _reject(
                "EDITED_IMAGE",
                "This photo appears modified well after it was captured. Please take a fresh unedited photo.",
                "editing_markers",
            )
        checks["exif_consistency"] = "flag"

    # Soft thumbnail pHash check (never false-reject camera thumbnails with aspect letterboxing)
    if exif_raw_bytes:
        try:
            import piexif

            loaded_exif = piexif.load(exif_raw_bytes)
            thumb_bytes = loaded_exif.get("thumbnail")
            if isinstance(thumb_bytes, (bytes, bytearray)) and len(thumb_bytes) > 200:
                thumb_img = Image.open(io.BytesIO(thumb_bytes)).convert("RGB")
                dist = imagehash.phash(transposed.convert("RGB")) - imagehash.phash(thumb_img)
                if dist > 26:
                    signals.append(f"thumbnail_phash_diverged:{dist}")
                    if checks["exif_consistency"] == "pass":
                        checks["exif_consistency"] = "flag"
        except Exception:
            pass

    if "EXIF MakerNote" in exif_tags:
        checks["makernote_present"] = "pass"
        signals.append("makernote_present")

    # 4. Messaging / social forward heuristics (when not a verified live_session)
    msg_prefixes = [p.lower() for p in markers.get("messaging_filename_prefixes", [])]
    msg_subs = [s.lower() for s in markers.get("messaging_filename_substrings", [])]
    if (
        not allow_social_or_downloaded
        and not live_session_valid
        and (
            any(fname_lower.startswith(p) for p in msg_prefixes)
            or any(s in fname_lower for s in msg_subs)
        )
    ):
        signals.append("messaging_filename")
        return _reject(
            "MESSAGING_FORWARD_REJECTED",
            "Photos forwarded through messaging or social apps strip camera proof and cannot be accepted. Please take a fresh photo.",
            "capture_origin",
        )

    # 5. Timestamp freshness (checked whenever EXIF DateTimeOriginal exists)
    if dt_orig is not None:
        signals.append(f"exif_tz_{tz_src}")
        if dt_orig > now + timedelta(minutes=max_future_skew_minutes):
            signals.append("future_exif_timestamp")
            if not allow_social_or_downloaded:
                return _reject(
                    "FUTURE_TIMESTAMP",
                    "Photo capture timestamp is in the future. Please check your phone clock and retake the photo.",
                    "timestamp_freshness",
                )
            checks["timestamp_freshness"] = "flag"
        elif (now - dt_orig).total_seconds() > max_age_hours * 3600.0:
            signals.append("stale_exif_timestamp")
            if not allow_social_or_downloaded:
                return _reject(
                    "STALE_PHOTO",
                    f"Photo is older than {int(max_age_hours)} hours. Please take a recent photo of the issue.",
                    "timestamp_freshness",
                )
            checks["timestamp_freshness"] = "flag"
        else:
            checks["timestamp_freshness"] = "pass"

    # 6. Capture path resolution: camera_original vs live_session
    is_camera_original = has_camera_make_model and dt_orig is not None
    if is_camera_original:
        capture_path = "camera_original"
        checks["capture_origin"] = "pass"
        signals.append("camera_exif_verified")
    elif live_session_valid:
        capture_path = "live_session"
        checks["capture_origin"] = "pass"
        signals.append("live_capture_session_verified")
        checks["timestamp_freshness"] = "pass"
    elif allow_social_or_downloaded:
        capture_path = "unverified_upload"
        checks["capture_origin"] = "flag"
        signals.append("social_or_downloaded_allowed_temp")
    else:
        max_edge = max(actual_w, actual_h)
        msg_edges = set(int(x) for x in markers.get("messaging_recompress_longest_edges", []))
        if not has_camera_make_model and max_edge in msg_edges:
            signals.append(f"stripped_exif_recompress_{max_edge}")
            return _reject(
                "MESSAGING_FORWARD_REJECTED",
                "This looks like a forwarded or social-media photo without original camera data. Please tap 'Take photo now'.",
                "capture_origin",
            )
        signals.append("missing_camera_exif_and_live_session")
        return _reject(
            "MISSING_CAPTURE_PROOF",
            "Only photos captured directly for this report or original camera photos with metadata are accepted. Please tap 'Take photo now'.",
            "capture_origin",
        )

    # 7. Geo-location gate
    gps_distance_m: Optional[float] = None
    browser_distance_m: Optional[float] = None

    if not location_gate_enabled:
        if exif_lat is not None and exif_lng is not None:
            gps_distance_m = haversine_distance_meters((exif_lat, exif_lng), (pin_lat, pin_lng))
        if browser_lat is not None and browser_lng is not None:
            browser_distance_m = haversine_distance_meters(
                (browser_lat, browser_lng), (pin_lat, pin_lng)
            )
        checks["location_match"] = "info"
        signals.append("location_gate_disabled_temp")
    else:
        if exif_lat is not None and exif_lng is not None:
            is_exif_inside = (
                exif_in_mysuru
                if exif_in_mysuru is not None
                else (geofence_checker.is_inside_mysuru(exif_lat, exif_lng) if geofence_checker else True)
            )
            if not is_exif_inside:
                signals.append("exif_gps_outside_mysuru")
                return _reject(
                    "OUTSIDE_SERVICE_AREA",
                    "Photo GPS location is outside Mysuru Urban limits.",
                    "location_match",
                )
            gps_distance_m = haversine_distance_meters((exif_lat, exif_lng), (pin_lat, pin_lng))
            if gps_distance_m > gps_max_distance_m:
                signals.append(f"exif_gps_far:{int(gps_distance_m)}m")
                return _reject(
                    "LOCATION_MISMATCH",
                    f"Photo GPS is {int(round(gps_distance_m))}m away from the pinned location (max {int(gps_max_distance_m)}m).",
                    "location_match",
                )
            checks["location_match"] = "pass"

        if browser_lat is not None and browser_lng is not None:
            browser_distance_m = haversine_distance_meters((browser_lat, browser_lng), (pin_lat, pin_lng))
            is_browser_inside = (
                browser_in_mysuru
                if browser_in_mysuru is not None
                else (
                    geofence_checker.is_inside_mysuru(browser_lat, browser_lng)
                    if geofence_checker
                    else True
                )
            )
            if not is_browser_inside:
                if capture_path == "live_session" or gps_distance_m is None:
                    signals.append("browser_gps_outside_mysuru")
                    return _reject(
                        "OUTSIDE_SERVICE_AREA",
                        "Your current device location is outside Mysuru Urban limits.",
                        "location_match",
                    )
                signals.append("browser_outside_mysuru_soft")
            elif browser_distance_m > gps_max_distance_m:
                if capture_path == "live_session" or gps_distance_m is None:
                    signals.append(f"browser_gps_far:{int(browser_distance_m)}m")
                    return _reject(
                        "LOCATION_MISMATCH",
                        f"Device location is {int(round(browser_distance_m))}m away from the selected map pin (max {int(gps_max_distance_m)}m).",
                        "location_match",
                    )
                signals.append("browser_gps_mismatch_soft")
                if checks["location_match"] == "pass":
                    checks["location_match"] = "flag"
        else:
            if capture_path == "live_session" or exif_lat is None or exif_lng is None:
                signals.append("missing_location_proof")
                return _reject(
                    "MISSING_LOCATION_PROOF",
                    "Live camera capture requires location access to verify you are near the pinned Mysuru site.",
                    "location_match",
                )

        if capture_path == "camera_original" and checks["location_match"] == "info":
            checks["location_match"] = "pass"

    return EvidencePolicyOutcome(
        accepted=True,
        capture_path=capture_path,
        rules_version=rules_version,
        checks=checks,
        signals=signals,
        gps_distance_m=gps_distance_m,
        browser_distance_m=browser_distance_m,
        exif_timezone_source=tz_src,
        resolved_captured_at=dt_orig,
    )
