import hashlib
import hmac
import time
from typing import Optional

from app.core.config import settings


def normalize_media_key(key: str) -> str:
    return key.replace("\\", "/").lstrip("/")


def _compute_media_signature(clean_key: str, exp: int) -> str:
    payload = f"go24-media-v1:{clean_key}:{exp}".encode("utf-8")
    return hmac.new(
        settings.JWT_SECRET.encode("utf-8"),
        payload,
        hashlib.sha256,
    ).hexdigest()


def build_signed_media_url(key: str, ttl_seconds: Optional[int] = None) -> str:
    """Returns a same-origin HMAC-signed URL for sanitized public evidence files.

    Hour-bucketing the expiry keeps responses deterministic within each hour so
    browser caching works and identical complaint views match byte-for-byte.
    """
    clean_key = normalize_media_key(key)
    if clean_key.startswith("private/") or not clean_key.startswith("public/"):
        raise ValueError(f"Only public media keys can be exposed by URL: {clean_key}")

    ttl = max(3600, int(ttl_seconds or settings.MEDIA_URL_TTL_SECONDS))
    ttl_hours = max(1, (ttl + 3599) // 3600)
    now = int(time.time())
    exp = ((now // 3600) + ttl_hours) * 3600
    sig = _compute_media_signature(clean_key, exp)
    return f"/api/v1/complaints/media/{clean_key}?exp={exp}&sig={sig}"


def verify_media_signature(key: str, exp: Optional[int], sig: Optional[str]) -> bool:
    """Verifies an HMAC-signed media URL token in constant time."""
    clean_key = normalize_media_key(key)
    if clean_key.startswith("private/") or not clean_key.startswith("public/"):
        return False
    if exp is None or not sig:
        return False
    if int(exp) < int(time.time()):
        return False
    expected = _compute_media_signature(clean_key, int(exp))
    return hmac.compare_digest(expected, sig)
