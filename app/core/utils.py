import base64
import hashlib
import hmac
import math
import time
from datetime import date, datetime, timezone
from datetime import time as dt_time
from typing import Optional, Tuple
from zoneinfo import ZoneInfo

from app.core.config import settings
from app.core.errors import UnprocessableException

IST_TZ = ZoneInfo("Asia/Kolkata")


def parse_ist_date_range(
    from_date_str: Optional[str], to_date_str: Optional[str]
) -> Tuple[Optional[datetime], Optional[datetime]]:
    """Parses YYYY-MM-DD (in Asia/Kolkata midnight bounds) or ISO-8601 datetimes into UTC."""

    def _parse_bound(raw: str, is_end: bool, field: str) -> datetime:
        cleaned = raw.strip()
        if len(cleaned) == 10:
            try:
                d = date.fromisoformat(cleaned)
                bound_t = dt_time.max if is_end else dt_time.min
                return datetime.combine(d, bound_t, tzinfo=IST_TZ).astimezone(timezone.utc)
            except ValueError:
                pass
        try:
            dt = datetime.fromisoformat(cleaned)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=IST_TZ)
            return dt.astimezone(timezone.utc)
        except ValueError:
            raise UnprocessableException(
                code="INVALID_DATE_FORMAT",
                message=f"{field} must be in YYYY-MM-DD format",
            )

    utc_from = _parse_bound(from_date_str, False, "from_date") if from_date_str else None
    utc_to = _parse_bound(to_date_str, True, "to_date") if to_date_str else None
    return utc_from, utc_to


def haversine_distance_meters(
    point1: Tuple[float, float], point2: Tuple[float, float]
) -> float:
    """Calculates great-circle distance between two (latitude, longitude) points in meters.

    Uses spherical earth radius R = 6,371,000 meters.
    """
    lat1, lon1 = point1
    lat2, lon2 = point2

    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * (math.sin(delta_lambda / 2.0) ** 2)
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return 6371000.0 * c


def create_opaque_id(tracking_id: str) -> str:
    """Creates a privacy-preserving, tamper-proof opaque ID for nearby upvote suggestions.

    Format: upv_<base64url(tracking_id|timestamp|hmac_signature)>.
    Valid for 2 hours. Ensures citizen clients never learn the underlying tracking ID.
    """
    ts = int(time.time())
    payload = f"{tracking_id}|{ts}"
    sig = hmac.new(settings.JWT_SECRET.encode(), payload.encode(), hashlib.sha256).hexdigest()[:16]
    token = f"{payload}|{sig}"
    b64 = base64.urlsafe_b64encode(token.encode()).decode().rstrip("=")
    return f"upv_{b64}"


def resolve_opaque_id(opaque_id: str, max_age_seconds: int = 7200) -> Optional[str]:
    """Resolves an opaque ID back to the canonical tracking_id if valid and not expired."""
    try:
        if not opaque_id or not opaque_id.startswith("upv_"):
            return None
        raw = opaque_id[4:]
        padding = "=" * ((4 - len(raw) % 4) % 4)
        decoded = base64.urlsafe_b64decode(raw + padding).decode()
        parts = decoded.split("|")
        if len(parts) != 3:
            return None
        tracking_id, ts_str, sig = parts
        ts = int(ts_str)
        if time.time() - ts > max_age_seconds:
            return None
        expected_payload = f"{tracking_id}|{ts_str}"
        expected_sig = hmac.new(
            settings.JWT_SECRET.encode(), expected_payload.encode(), hashlib.sha256
        ).hexdigest()[:16]
        if not hmac.compare_digest(sig, expected_sig):
            return None
        return tracking_id
    except Exception:
        return None
