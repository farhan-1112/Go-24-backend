import time
from collections import deque
from datetime import datetime, timezone
from typing import Deque, Dict, Optional, Tuple

from app.core.config import settings
from app.core.errors import RateLimitException
from app.db.mongo import get_complaints_db
from app.models.meta import PublicStatsResponse

# Module-level short TTL cache: (monotonic_expires_at, PublicStatsResponse)
_STATS_CACHE: Optional[Tuple[float, PublicStatsResponse]] = None


def reset_public_stats_cache() -> None:
    """Clear the cached public stats response (primarily for tests)."""
    global _STATS_CACHE
    _STATS_CACHE = None


def _ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


class PublicStatsRateLimiter:
    """Bounded in-memory sliding-window IP limiter for public metadata endpoints."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60, max_ips: int = 2048):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_ips = max_ips
        self._hits: Dict[str, Deque[float]] = {}

    def check(self, client_ip: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds

        bucket = self._hits.get(client_ip)
        if bucket is None:
            if len(self._hits) >= self.max_ips:
                # Evict oldest key to keep memory bounded
                oldest_ip = next(iter(self._hits))
                del self._hits[oldest_ip]
            bucket = deque()
            self._hits[client_ip] = bucket

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
            raise RateLimitException(
                retry_after=retry_after,
                code="RATE_LIMITED",
                message="Too many requests. Please try again later.",
            )

        bucket.append(now)

    def reset(self) -> None:
        self._hits.clear()


public_stats_rate_limiter = PublicStatsRateLimiter()


class PublicStatsService:
    """Computes privacy-safe aggregate public landing page metrics with threshold gating."""

    def __init__(self, db=None):
        self._db = db

    @property
    def col(self):
        db = self._db if self._db is not None else get_complaints_db()
        return db.complaints

    async def get_public_stats(self, bypass_cache: bool = False) -> PublicStatsResponse:
        global _STATS_CACHE

        ttl = max(0, settings.PUBLIC_STATS_CACHE_TTL_SECONDS)
        now = time.monotonic()

        if not bypass_cache and self._db is None and _STATS_CACHE is not None:
            expires_at, cached_payload = _STATS_CACHE
            if now < expires_at:
                return cached_payload

        total_complaints = await self.col.count_documents({})
        if total_complaints < settings.PUBLIC_STATS_MIN_COMPLAINTS:
            result = PublicStatsResponse(visible=False)
            if self._db is None and ttl > 0:
                _STATS_CACHE = (now + ttl, result)
            return result

        resolved_complaints = await self.col.count_documents(
            {"status": {"$in": ["resolved", "closed"]}}
        )

        # Project only timestamps and numeric rating; never read citizen IDs, locations, or descriptions.
        cursor = self.col.find(
            {},
            {"_id": 0, "created_at": 1, "status_history.at": 1, "feedback.rating": 1},
        )

        response_days_sum = 0.0
        response_count = 0
        rating_sum = 0
        rating_count = 0

        async for doc in cursor:
            created_at = _ensure_utc(doc.get("created_at"))
            history = doc.get("status_history") or []
            if created_at and len(history) > 1:
                first_at = _ensure_utc(history[1].get("at"))
                if first_at and first_at >= created_at:
                    diff_seconds = (first_at - created_at).total_seconds()
                    response_days_sum += diff_seconds / 86400.0
                    response_count += 1

            feedback = doc.get("feedback")
            if isinstance(feedback, dict):
                rating = feedback.get("rating")
                if isinstance(rating, (int, float)) and 1 <= rating <= 5:
                    rating_sum += int(rating)
                    rating_count += 1

        avg_first_response_days = (
            round(response_days_sum / response_count, 1) if response_count > 0 else None
        )

        if rating_count >= settings.PUBLIC_STATS_MIN_FEEDBACK:
            avg_rating: Optional[float] = round(rating_sum / rating_count, 1)
            visible_rating_count: Optional[int] = rating_count
        else:
            avg_rating = None
            visible_rating_count = None

        result = PublicStatsResponse(
            visible=True,
            total_complaints=total_complaints,
            resolved_complaints=resolved_complaints,
            avg_first_response_days=avg_first_response_days,
            avg_rating=avg_rating,
            rating_count=visible_rating_count,
        )

        if self._db is None and ttl > 0:
            _STATS_CACHE = (now + ttl, result)

        return result
