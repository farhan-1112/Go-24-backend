import asyncio
import hashlib
import io
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import exifread
import imagehash
import magic
from PIL import Image, ImageOps

from app.core.config import settings
from app.core.errors import (
    PayloadTooLargeException,
    UnprocessableException,
    UnsupportedMediaTypeException,
)
from app.core.utils import haversine_distance_meters
from app.models.evidence import (
    BrowserLocation,
    EvidenceItem,
    EvidencePolicyMeta,
    ExifMetadata,
    TrustScoreResult,
)
from app.services.evidence_integrity import (
    assess_image_quality,
    build_initial_crypto_status,
    calculate_evidence_integrity_score,
    screen_manipulation,
    verify_duplicate_evidence,
    verify_gps_location,
    verify_metadata_originality,
)
from app.services.evidence_policy import (
    EvidencePolicyOutcome,
    evaluate_evidence,
    parse_exif_datetime_with_tz,
)
from app.services.geofence_service import GeofenceService, get_geofence_service
from app.services.storage.base import StorageService

logger = logging.getLogger("go24.evidence")

# Common mobile editing tools that flag modified photos
EDITING_SOFTWARE_KEYWORDS = [
    "photoshop",
    "gimp",
    "canva",
    "snapseed",
    "lightroom",
    "vsco",
    "pixlr",
    "facetune",
    "picsart",
    "meitu",
    "paint",
]


@dataclass
class TrustScoreConfig:
    base_score: int = 50
    exif_recent_pts: int = 15
    exif_stale_pts: int = -20
    gps_exact_pts: int = 20
    gps_close_pts: int = 5
    gps_far_pts: int = -20
    browser_exact_pts: int = 15
    browser_close_pts: int = 8
    browser_far_pts: int = -15
    browser_missing_pts: int = -5
    camera_present_pts: int = 5
    live_session_verified_pts: int = 20
    exif_same_day_pts: int = 10
    no_exif_pts: int = -15
    editing_software_pts: int = -15
    duplicate_phash_pts: int = -30
    outside_service_area_pts: int = -25
    ai_generated_pts: int = -40
    high_band_min: int = 70
    medium_band_min: int = 40


def compute_trust_band(
    score: int, config: Optional[TrustScoreConfig] = None
) -> str:
    """Canonical PRD 11.5 trust band thresholds (High >= 70, Medium 40-69, Low < 40)."""
    cfg = config or TrustScoreConfig()
    if score >= cfg.high_band_min:
        return "high"
    if score >= cfg.medium_band_min:
        return "medium"
    return "low"


def recompute_trust_score(
    existing_trust: Optional[Dict[str, Any]],
    penalty_key: str,
    penalty_pts: int,
    flag: str,
    config: Optional[TrustScoreConfig] = None,
) -> Dict[str, Any]:
    """Recomputes nested trust document using unified base_score and canonical band thresholds."""
    cfg = config or TrustScoreConfig()
    prior = existing_trust if isinstance(existing_trust, dict) else {}
    breakdown = dict(prior.get("breakdown", {}))
    flags = list(prior.get("flags", []))

    breakdown[penalty_key] = penalty_pts
    if flag not in flags:
        flags.append(flag)

    # New EvidenceItem documents store only modifier deltas in breakdown (omitting base_score),
    # while some test fixtures seed an explicit "base" entry. Avoid double-counting base_score.
    base_offset = 0 if ("base" in breakdown or "base_score" in breakdown) else cfg.base_score
    raw_score = base_offset + sum(
        int(v) for v in breakdown.values() if isinstance(v, (int, float))
    )
    new_score = max(0, min(100, raw_score))
    return {
        "score": new_score,
        "band": compute_trust_band(new_score, cfg),
        "flags": flags,
        "breakdown": breakdown,
    }


def extract_evidence_trust(ev: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Reads evidence trust data across canonical nested `evidence[i].trust` and legacy flat keys."""
    if not isinstance(ev, dict):
        return {
            "score": None,
            "band": None,
            "flags": [],
            "breakdown": {},
            "checks": {},
        }

    nested = ev.get("trust") if isinstance(ev.get("trust"), dict) else None
    if nested is not None:
        score = nested.get("score")
        flags = list(nested.get("flags", []))
        breakdown = dict(nested.get("breakdown", {}))
        band = nested.get("band") or (compute_trust_band(int(score)) if isinstance(score, (int, float)) else None)
    else:
        score = ev.get("trust_score")
        flags = list(ev.get("flags", []))
        breakdown = dict(ev.get("breakdown", {})) if isinstance(ev.get("breakdown"), dict) else {}
        band = ev.get("trust_band") or (compute_trust_band(int(score)) if isinstance(score, (int, float)) else None)

    raw_checks = ev.get("checks")
    if isinstance(raw_checks, dict) and raw_checks:
        checks = {str(k): bool(v) for k, v in raw_checks.items()}
    elif score is not None or nested is not None:
        flag_set = set(flags)
        checks = {
            "exif_metadata_present": "no_exif" not in flag_set,
            "exif_timestamp_fresh": "exif_stale" not in flag_set,
            "gps_pin_match": "exif_gps_mismatch" not in flag_set and "browser_location_mismatch" not in flag_set,
            "inside_service_area": "outside_service_area" not in flag_set,
            "no_editing_software": "editing_software" not in flag_set,
            "unique_image": "duplicate_image" not in flag_set and "duplicate_sha256" not in flag_set,
        }
    else:
        checks = {}

    return {
        "score": int(score) if isinstance(score, (int, float)) else None,
        "band": band,
        "flags": flags,
        "breakdown": breakdown,
        "checks": checks,
    }


def _parse_ratio(ratio: Any) -> float:
    try:
        if hasattr(ratio, "num") and hasattr(ratio, "den"):
            return float(ratio.num) / float(ratio.den)
        return float(ratio)
    except Exception:
        return 0.0


def _dms_to_decimal(dms_values: List[Any], ref: str) -> Optional[float]:
    """Converts EXIF degrees, minutes, seconds rational tuples to decimal degrees."""
    try:
        if len(dms_values) < 3:
            return None
        deg = _parse_ratio(dms_values[0])
        minute = _parse_ratio(dms_values[1])
        sec = _parse_ratio(dms_values[2])
        dec = deg + (minute / 60.0) + (sec / 3600.0)
        if ref.upper() in {"S", "W"}:
            dec = -dec
        return dec
    except Exception:
        return None


def _extract_exif_with_tags_sync(
    raw_bytes: bytes,
) -> Tuple[ExifMetadata, Dict[str, Any], Optional[bytes]]:
    """Synchronous CPU-bound extraction of EXIF tags, timezone-resolved timestamps, and raw EXIF bytes."""
    try:
        tags = exifread.process_file(io.BytesIO(raw_bytes), details=False)
    except Exception as exc:
        logger.debug("Failed parsing EXIF with exifread: %s", exc)
        return ExifMetadata(), {}, None

    exif_raw_bytes: Optional[bytes] = None
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe_img:
            info_exif = probe_img.info.get("exif")
            if isinstance(info_exif, (bytes, bytearray)):
                exif_raw_bytes = bytes(info_exif)
    except Exception:
        pass

    if not tags:
        return ExifMetadata(), {}, exif_raw_bytes

    # 1. Parse Capture Timestamp (uses OffsetTimeOriginal when present, else Asia/Kolkata)
    time_tag = tags.get("EXIF DateTimeOriginal") or tags.get("Image DateTime")
    offset_tag = (
        tags.get("EXIF OffsetTimeOriginal")
        or tags.get("EXIF OffsetTimeDigitized")
        or tags.get("Image OffsetTime")
    )
    captured_at, offset_source = parse_exif_datetime_with_tz(
        str(time_tag) if time_tag else None,
        str(offset_tag) if offset_tag else None,
    )

    # 2. Parse GPS Coordinates
    gps = None
    try:
        lat_tag = tags.get("GPS GPSLatitude")
        lat_ref = tags.get("GPS GPSLatitudeRef")
        lon_tag = tags.get("GPS GPSLongitude")
        lon_ref = tags.get("GPS GPSLongitudeRef")

        if lat_tag and lat_ref and lon_tag and lon_ref:
            lat_dec = _dms_to_decimal(lat_tag.values, str(lat_ref.values))
            lon_dec = _dms_to_decimal(lon_tag.values, str(lon_ref.values))

            if (
                lat_dec is not None
                and lon_dec is not None
                and -90.0 <= lat_dec <= 90.0
                and -180.0 <= lon_dec <= 180.0
                and not (lat_dec == 0.0 and lon_dec == 0.0)
            ):
                gps = [round(lat_dec, 6), round(lon_dec, 6)]
    except Exception as exc:
        logger.debug("Error converting EXIF GPS: %s", exc)
        gps = None

    # 3. Device Make / Model / Software
    make = str(tags.get("Image Make", "")).replace("\x00", "").strip() or None
    model = str(tags.get("Image Model", "")).replace("\x00", "").strip() or None
    software = str(tags.get("Image Software", "")).replace("\x00", "").strip() or None

    exif_meta = ExifMetadata(
        captured_at=captured_at,
        gps=gps,
        make=make,
        model=model,
        software=software,
        offset_source=offset_source,
    )
    return exif_meta, tags, exif_raw_bytes


def _extract_exif_sync(raw_bytes: bytes) -> ExifMetadata:
    """Synchronous CPU-bound extraction of EXIF tags from binary payload."""
    exif_meta, _, _ = _extract_exif_with_tags_sync(raw_bytes)
    return exif_meta


def _process_image_cpu_bound(raw_bytes: bytes) -> Tuple[Image.Image, str, bytes]:
    """Decodes, validates dimensions, computes pHash, and generates a metadata-stripped 1600px copy."""
    # Enforce decompression bomb safety
    Image.MAX_IMAGE_PIXELS = 50_000_000

    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img.load()  # Force full decode to detect truncated/corrupt files
    except Exception as exc:
        raise UnprocessableException(
            code="INVALID_IMAGE",
            message="Image file is corrupted, unreadable, or invalid",
            details={"error": str(exc)},
        )

    # Orientation correction based on EXIF tag before stripping
    try:
        pil_img = ImageOps.exif_transpose(pil_img)
    except Exception:
        pass

    # Reject tiny/icon images: short side must be at least 400px
    w, h = pil_img.size
    if min(w, h) < 400:
        raise UnprocessableException(
            code="IMAGE_TOO_SMALL",
            message="Image resolution too small. The shortest dimension must be at least 400 pixels.",
            details={"width": w, "height": h},
        )

    # Compute 64-bit perceptual hash
    phash_str = str(imagehash.phash(pil_img))

    # Create resized copy (max 1600px longest side)
    public_img = pil_img.copy()
    if max(w, h) > 1600:
        public_img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)

    # Ensure RGB mode for JPEG export
    if public_img.mode in ("RGBA", "P", "LA", "CMYK"):
        public_img = public_img.convert("RGB")

    out_buf = io.BytesIO()
    # Saving without 'exif' kwarg strips all metadata
    public_img.save(out_buf, format="JPEG", quality=80, optimize=True)
    resized_bytes = out_buf.getvalue()

    return pil_img, phash_str, resized_bytes


@dataclass
class PreparedEvidence:
    raw_bytes: bytes
    resized_bytes: bytes
    mime: str
    size_bytes: int
    sha256: str
    phash: str
    capture_method: str
    exif: ExifMetadata
    browser_location: Optional[BrowserLocation]
    map_pin: Tuple[float, float]
    exif_in_mysuru: bool
    browser_in_mysuru: bool
    outcome: EvidencePolicyOutcome
    capture_session_id: Optional[str] = None
    received_at: Optional[datetime] = None


def _process_image_and_policy_sync(
    *,
    raw_bytes: bytes,
    original_filename: str,
    mime: str,
    map_pin: Tuple[float, float],
    browser_location: Optional[BrowserLocation],
    live_session_valid: bool,
    exif_in_mysuru_override: Optional[bool],
    browser_in_mysuru_override: Optional[bool],
) -> Tuple[Image.Image, str, bytes, ExifMetadata, EvidencePolicyOutcome]:
    """Runs image decode, policy gate (before min-dim check), pHash, and resize off the event loop."""
    Image.MAX_IMAGE_PIXELS = 50_000_000
    try:
        raw_probe = Image.open(io.BytesIO(raw_bytes))
        raw_probe.load()
    except Exception as exc:
        raise UnprocessableException(
            code="INVALID_IMAGE",
            message="Image file is corrupted, unreadable, or invalid",
            details={"error": str(exc)},
        )

    exif, tags, exif_raw_bytes = _extract_exif_with_tags_sync(raw_bytes)
    try:
        outcome = evaluate_evidence(
            image_bytes=raw_bytes,
            filename=original_filename,
            mime_type=mime,
            img=raw_probe,
            exif_tags=tags,
            exif_make=exif.make,
            exif_model=exif.model,
            exif_software=exif.software,
            exif_lat=exif.gps[0] if exif.gps else None,
            exif_lng=exif.gps[1] if exif.gps else None,
            exif_raw_bytes=exif_raw_bytes,
            pin_lat=map_pin[0],
            pin_lng=map_pin[1],
            browser_lat=browser_location.lat if browser_location else None,
            browser_lng=browser_location.lng if browser_location else None,
            live_session_valid=live_session_valid,
            exif_in_mysuru=exif_in_mysuru_override,
            browser_in_mysuru=browser_in_mysuru_override,
            max_age_hours=settings.EVIDENCE_MAX_AGE_HOURS,
            max_future_skew_minutes=settings.EVIDENCE_MAX_FUTURE_SKEW_MINUTES,
            gps_max_distance_m=settings.EVIDENCE_GPS_MAX_DISTANCE_M,
            location_gate_enabled=settings.EVIDENCE_LOCATION_GATE_ENABLED,
            allow_social_or_downloaded=settings.EVIDENCE_ALLOW_SOCIAL_OR_DOWNLOADED,
        )
        if not outcome.accepted:
            phash_str = str(imagehash.phash(raw_probe))
            return raw_probe.copy(), phash_str, b"", exif, outcome
    finally:
        raw_probe.close()

    pil_img, phash_str, resized_bytes = _process_image_cpu_bound(raw_bytes)
    return pil_img, phash_str, resized_bytes, exif, outcome


class EvidenceService:
    """Synchronous & thread-pool evidence processing pipeline implementing PRD section 11.5."""

    def __init__(
        self,
        storage_service: StorageService,
        geofence_service: Optional[GeofenceService] = None,
        config: Optional[TrustScoreConfig] = None,
    ):
        self.storage = storage_service
        self.geofence = (
            geofence_service if geofence_service is not None else get_geofence_service()
        )
        self.config = config or TrustScoreConfig()

    def _validate_size_and_mime(self, raw_bytes: bytes) -> Tuple[int, str, str]:
        size_bytes = len(raw_bytes)
        max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
        if size_bytes > max_bytes:
            raise PayloadTooLargeException(
                message=f"File size ({size_bytes // (1024 * 1024)}MB) exceeds maximum limit of {settings.MAX_UPLOAD_MB}MB"
            )
        mime = magic.from_buffer(raw_bytes[:2048], mime=True).lower()
        allowed_mimes = {"image/jpeg", "image/png", "image/webp"}
        if mime not in allowed_mimes:
            raise UnsupportedMediaTypeException(
                message=f"Unsupported file MIME type '{mime}'. Only JPEG, PNG, and WebP are accepted."
            )
        return size_bytes, mime, hashlib.sha256(raw_bytes).hexdigest()

    def _compute_trust(
        self,
        *,
        exif: ExifMetadata,
        map_pin: Tuple[float, float],
        browser_location: Optional[BrowserLocation],
        exif_in_mysuru: bool,
        browser_in_mysuru: bool,
        is_duplicate_hash: bool,
        is_duplicate_phash: bool,
        policy_outcome: Optional[EvidencePolicyOutcome] = None,
    ) -> TrustScoreResult:
        score = self.config.base_score
        breakdown: Dict[str, int] = {}
        flags: List[str] = []
        now_utc = datetime.now(timezone.utc)

        if exif.captured_at:
            diff_seconds = abs((now_utc - exif.captured_at).total_seconds())
            if diff_seconds <= 1800:
                score += self.config.exif_recent_pts
                breakdown["exif_recent"] = self.config.exif_recent_pts
            elif diff_seconds <= 86400:
                score += self.config.exif_same_day_pts
                breakdown["exif_same_day"] = self.config.exif_same_day_pts
            else:
                score += self.config.exif_stale_pts
                breakdown["exif_stale"] = self.config.exif_stale_pts
                flags.append("exif_stale")

        if exif.gps:
            dist_exif = haversine_distance_meters(map_pin, (exif.gps[0], exif.gps[1]))
            if dist_exif <= 100:
                score += self.config.gps_exact_pts
                breakdown["gps_exact"] = self.config.gps_exact_pts
            elif dist_exif <= 500:
                score += self.config.gps_close_pts
                breakdown["gps_close"] = self.config.gps_close_pts
            else:
                score += self.config.gps_far_pts
                breakdown["gps_far"] = self.config.gps_far_pts
                flags.append("exif_gps_mismatch")

            if not exif_in_mysuru:
                score += self.config.outside_service_area_pts
                breakdown["exif_outside_mysuru"] = self.config.outside_service_area_pts
                flags.append("outside_service_area")

        if (
            browser_location
            and browser_location.lat is not None
            and browser_location.lng is not None
        ):
            b_coords = (browser_location.lat, browser_location.lng)
            dist_browser = haversine_distance_meters(map_pin, b_coords)
            acc = browser_location.accuracy_m or 100.0
            if dist_browser <= 100 and acc <= 100.0:
                score += self.config.browser_exact_pts
                breakdown["browser_exact"] = self.config.browser_exact_pts
            elif dist_browser <= 500:
                score += self.config.browser_close_pts
                breakdown["browser_close"] = self.config.browser_close_pts
            else:
                score += self.config.browser_far_pts
                breakdown["browser_far"] = self.config.browser_far_pts
                flags.append("browser_location_mismatch")

            if not browser_in_mysuru:
                score += self.config.outside_service_area_pts
                breakdown["browser_outside_mysuru"] = self.config.outside_service_area_pts
                if "outside_service_area" not in flags:
                    flags.append("outside_service_area")
        else:
            score += self.config.browser_missing_pts
            breakdown["browser_missing"] = self.config.browser_missing_pts

        has_device_info = bool(exif.make or exif.model)
        if has_device_info:
            score += self.config.camera_present_pts
            breakdown["camera_present"] = self.config.camera_present_pts

        has_any_exif = bool(exif.captured_at or exif.gps or has_device_info)
        if not has_any_exif:
            if policy_outcome and policy_outcome.capture_path == "live_session":
                # Browser canvas captures strip EXIF by design; verified live session earns provenance credit
                breakdown["live_session_verified"] = self.config.live_session_verified_pts
                score += self.config.live_session_verified_pts
            else:
                score += self.config.no_exif_pts
                breakdown["no_exif"] = self.config.no_exif_pts
                flags.append("no_exif")

        if exif.software:
            soft_lower = exif.software.lower()
            if any(k in soft_lower for k in EDITING_SOFTWARE_KEYWORDS):
                score += self.config.editing_software_pts
                breakdown["editing_software"] = self.config.editing_software_pts
                flags.append("editing_software")

        if is_duplicate_phash:
            score += self.config.duplicate_phash_pts
            breakdown["duplicate_phash"] = self.config.duplicate_phash_pts
            flags.append("duplicate_image")

        if is_duplicate_hash:
            flags.append("duplicate_sha256")

        final_score = max(0, min(100, score))
        band = compute_trust_band(final_score, self.config)
        return TrustScoreResult(score=final_score, band=band, flags=flags, breakdown=breakdown)

    async def prepare_for_submission(
        self,
        *,
        raw_bytes: bytes,
        original_filename: str,
        map_pin: Tuple[float, float],
        browser_location: Optional[BrowserLocation] = None,
        capture_method: str = "native_camera",
        capture_session_id: Optional[str] = None,
        live_session_valid: bool = False,
    ) -> PreparedEvidence:
        """Validates photo bytes and runs the pre-create policy gate BEFORE storing anything."""
        size_bytes, mime, sha256 = self._validate_size_and_mime(raw_bytes)

        # Precompute geofence checks on event loop before thread-pool policy evaluation
        exif_preview = await asyncio.to_thread(_extract_exif_sync, raw_bytes)
        exif_in_mysuru = (
            await self.geofence.is_inside_mysuru(exif_preview.gps[0], exif_preview.gps[1])
            if exif_preview.gps
            else True
        )
        browser_in_mysuru = (
            await self.geofence.is_inside_mysuru(browser_location.lat, browser_location.lng)
            if (browser_location and browser_location.lat is not None and browser_location.lng is not None)
            else True
        )

        _, phash, resized_bytes, exif, outcome = await asyncio.to_thread(
            _process_image_and_policy_sync,
            raw_bytes=raw_bytes,
            original_filename=original_filename,
            mime=mime,
            map_pin=map_pin,
            browser_location=browser_location,
            live_session_valid=live_session_valid,
            exif_in_mysuru_override=exif_in_mysuru,
            browser_in_mysuru_override=browser_in_mysuru,
        )

        return PreparedEvidence(
            raw_bytes=raw_bytes,
            resized_bytes=resized_bytes,
            mime=mime,
            size_bytes=size_bytes,
            sha256=sha256,
            phash=phash,
            capture_method=capture_method,
            exif=exif,
            browser_location=browser_location,
            map_pin=map_pin,
            exif_in_mysuru=exif_in_mysuru,
            browser_in_mysuru=browser_in_mysuru,
            outcome=outcome,
            capture_session_id=capture_session_id,
            received_at=datetime.now(timezone.utc),
        )

    async def finalize_prepared_evidence(
        self,
        prepared: PreparedEvidence,
        *,
        is_duplicate_hash: bool = False,
        is_duplicate_phash: bool = False,
    ) -> EvidenceItem:
        """Stores approved evidence bytes and builds the final EvidenceItem."""
        trust = self._compute_trust(
            exif=prepared.exif,
            map_pin=prepared.map_pin,
            browser_location=prepared.browser_location,
            exif_in_mysuru=prepared.exif_in_mysuru,
            browser_in_mysuru=prepared.browser_in_mysuru,
            is_duplicate_hash=is_duplicate_hash,
            is_duplicate_phash=is_duplicate_phash,
            policy_outcome=prepared.outcome,
        )
        ext = prepared.mime.split("/")[-1].replace("jpeg", "jpg")
        key_original = await self.storage.save_file(prepared.raw_bytes, "private", ext)
        key_public = await self.storage.save_file(prepared.resized_bytes, "public", "jpg")

        policy_meta = EvidencePolicyMeta(
            accepted=prepared.outcome.accepted,
            capture_path=prepared.outcome.capture_path,
            rules_version=prepared.outcome.rules_version,
            checks=prepared.outcome.checks,
            signals=prepared.outcome.signals,
            gps_distance_m=prepared.outcome.gps_distance_m,
            browser_distance_m=prepared.outcome.browser_distance_m,
            capture_session_id=prepared.capture_session_id,
        )
        integrity_report = await asyncio.to_thread(
            self._build_integrity_report_sync,
            prepared=prepared,
            is_duplicate_hash=is_duplicate_hash,
            is_duplicate_phash=is_duplicate_phash,
        )
        return EvidenceItem(
            key_original=key_original,
            key_public=key_public,
            sha256=prepared.sha256,
            phash=prepared.phash,
            mime=prepared.mime,
            size_bytes=prepared.size_bytes,
            capture_method=prepared.capture_method,
            exif=prepared.exif,
            browser_location=prepared.browser_location,
            trust=trust,
            policy=policy_meta,
            integrity_report=integrity_report,
            received_at=prepared.received_at or datetime.now(timezone.utc),
        )

    def _build_integrity_report_sync(
        self,
        *,
        prepared: PreparedEvidence,
        is_duplicate_hash: bool = False,
        is_duplicate_phash: bool = False,
        exact_match_ref: Optional[str] = None,
        candidate_phashes: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Runs all 6 explainable evidence integrity modules deterministically."""
        quality_res = assess_image_quality(prepared.raw_bytes)
        manip_res = screen_manipulation(prepared.raw_bytes, mime=prepared.mime)
        meta_res = verify_metadata_originality(
            exif_make=prepared.exif.make,
            exif_model=prepared.exif.model,
            exif_software=prepared.exif.software,
            captured_at=prepared.exif.captured_at,
            offset_source=prepared.exif.offset_source,
            has_gps=bool(prepared.exif.gps),
            width=quality_res.get("width") or None,
            height=quality_res.get("height") or None,
            declared_capture_source=prepared.capture_method,
            verified_capture_path=prepared.outcome.capture_path if prepared.outcome else None,
        )
        inside_boundary = (
            prepared.exif_in_mysuru if prepared.exif.gps else prepared.browser_in_mysuru
        )
        gps_res = verify_gps_location(
            image_lat=prepared.exif.gps[0] if prepared.exif.gps else None,
            image_lng=prepared.exif.gps[1] if prepared.exif.gps else None,
            complaint_lat=prepared.map_pin[0],
            complaint_lng=prepared.map_pin[1],
            browser_lat=prepared.browser_location.lat if prepared.browser_location else None,
            browser_lng=prepared.browser_location.lng if prepared.browser_location else None,
            browser_accuracy_m=prepared.browser_location.accuracy_m if prepared.browser_location else None,
            inside_service_boundary=inside_boundary,
            boundary_source_available=True,
        )
        dup_ref = exact_match_ref or ("prior_complaint" if is_duplicate_hash else None)
        cands = list(candidate_phashes or [])
        if is_duplicate_phash and not cands and not dup_ref:
            # Reflect upstream pHash flag honestly even without detailed candidate list
            dup_res: Dict[str, Any] = {
                "status": "WARNING",
                "score": 45.0,
                "exact_duplicate": False,
                "perceptual_duplicate": True,
                "matched_evidence_id": None,
                "similarity_score": None,
                "hash_distance": None,
                "duplicate_risk_level": "medium",
                "explanation": "Near-duplicate perceptual match detected against recent nearby complaint evidence.",
            }
        else:
            dup_res = verify_duplicate_evidence(
                sha256=prepared.sha256,
                phash_hex=prepared.phash,
                exact_match_ref=dup_ref,
                candidate_phashes=cands,
            )
        crypto_res = build_initial_crypto_status(prepared.sha256)
        return calculate_evidence_integrity_score(
            metadata_verification=meta_res,
            gps_verification=gps_res,
            duplicate_verification=dup_res,
            manipulation_screening=manip_res,
            quality_assessment=quality_res,
            cryptographic_integrity=crypto_res,
        )

    async def process_evidence(
        self,
        raw_bytes: bytes,
        original_filename: str,
        map_pin: Tuple[float, float],
        browser_location: Optional[BrowserLocation] = None,
        capture_method: str = "native_camera",
        is_duplicate_hash: bool = False,
        is_duplicate_phash: bool = False,
    ) -> EvidenceItem:
        """Legacy non-gating evidence processing used by existing unit tests and scoring checks."""
        size_bytes, mime, sha256 = self._validate_size_and_mime(raw_bytes)
        _, phash, resized_bytes = await asyncio.to_thread(_process_image_cpu_bound, raw_bytes)
        exif = await asyncio.to_thread(_extract_exif_sync, raw_bytes)

        exif_in_mysuru = (
            await self.geofence.is_inside_mysuru(exif.gps[0], exif.gps[1]) if exif.gps else True
        )
        browser_in_mysuru = (
            await self.geofence.is_inside_mysuru(browser_location.lat, browser_location.lng)
            if (browser_location and browser_location.lat is not None and browser_location.lng is not None)
            else True
        )

        trust = self._compute_trust(
            exif=exif,
            map_pin=map_pin,
            browser_location=browser_location,
            exif_in_mysuru=exif_in_mysuru,
            browser_in_mysuru=browser_in_mysuru,
            is_duplicate_hash=is_duplicate_hash,
            is_duplicate_phash=is_duplicate_phash,
        )

        ext = mime.split("/")[-1].replace("jpeg", "jpg")
        key_original = await self.storage.save_file(raw_bytes, "private", ext)
        key_public = await self.storage.save_file(resized_bytes, "public", "jpg")

        return EvidenceItem(
            key_original=key_original,
            key_public=key_public,
            sha256=sha256,
            phash=phash,
            mime=mime,
            size_bytes=size_bytes,
            capture_method=capture_method,
            exif=exif,
            browser_location=browser_location,
            trust=trust,
            received_at=datetime.now(timezone.utc),
        )
