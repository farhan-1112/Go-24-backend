import logging
import math
from datetime import datetime, timezone
from typing import Optional

from app.core.errors import AppException, RateLimitException
from app.core.security import hash_token
from app.repositories.rate_limit_repository import RateLimitRepository
from app.services.captcha_service import CaptchaService

logger = logging.getLogger("go24.rate_limiter")


def calculate_lockout_seconds(failures: int) -> int:
    """Calculates progressive lockout duration based on failure count."""
    if failures >= 8:
        return 1800  # 30 minutes
    elif failures >= 6:
        return 300  # 5 minutes
    elif failures >= 4:
        return 60  # 1 minute
    return 0


class RateLimiter:
    """Coordinates IP and Account login rate limiting with progressive lockout."""

    def __init__(
        self,
        repository: Optional[RateLimitRepository] = None,
        captcha_service: Optional[CaptchaService] = None,
    ):
        self.repository = repository or RateLimitRepository()
        self.captcha_service = captcha_service or CaptchaService()

    def get_keys(self, ip: str, email: str) -> tuple[str, str]:
        normalized_email = email.strip().lower()
        ip_key = f"ip:{ip}"
        account_key = f"account:{hash_token(normalized_email)}"
        return ip_key, account_key

    async def check_login_allowed(
        self,
        ip: str,
        email: str,
        captcha_token: Optional[str] = None,
    ) -> None:
        """Verifies that neither the IP nor account is locked, and checks CAPTCHA if needed."""
        ip_key, account_key = self.get_keys(ip, email)
        now = datetime.now(timezone.utc)

        ip_record = await self.repository.get_record(ip_key)
        account_record = await self.repository.get_record(account_key)

        # Check lockouts
        for record, label in [(ip_record, "IP"), (account_record, "Account")]:
            if record and record.get("locked_until"):
                locked_until = record["locked_until"]
                if locked_until.tzinfo is None:
                    locked_until = locked_until.replace(tzinfo=timezone.utc)
                if locked_until > now:
                    retry_after = max(1, math.ceil((locked_until - now).total_seconds()))
                    logger.warning(
                        "%s lockout active. Retry-After: %d seconds.", label, retry_after
                    )
                    raise RateLimitException(
                        retry_after=retry_after,
                        code="TOO_MANY_ATTEMPTS",
                        message="Too many failed attempts. Please try again later.",
                    )

        # Check CAPTCHA requirement if 3 or more failed attempts
        ip_count = ip_record.get("count", 0) if ip_record else 0
        account_count = account_record.get("count", 0) if account_record else 0

        if ip_count >= 3 or account_count >= 3:
            logger.info(
                "CAPTCHA challenge triggered (ip_count=%d, account_count=%d)",
                ip_count,
                account_count,
            )
            is_valid = await self.captcha_service.verify(captcha_token)
            if not is_valid:
                raise AppException(
                    code="CAPTCHA_REQUIRED",
                    message="CAPTCHA verification required",
                    status_code=400,
                )

    async def record_login_failure(self, ip: str, email: str) -> None:
        """Increments failure counters for both IP and account, applying progressive delays."""
        ip_key, account_key = self.get_keys(ip, email)

        # Update IP failure count
        ip_record = await self.repository.get_record(ip_key)
        current_ip_count = (ip_record.get("count", 0) if ip_record else 0) + 1
        ip_lock = calculate_lockout_seconds(current_ip_count)
        await self.repository.record_failure(ip_key, ip_lock)

        # Update Account failure count
        account_record = await self.repository.get_record(account_key)
        current_account_count = (account_record.get("count", 0) if account_record else 0) + 1
        account_lock = calculate_lockout_seconds(current_account_count)
        await self.repository.record_failure(account_key, account_lock)

        logger.info(
            "Recorded login failure for %s / %s (ip_count=%d, account_count=%d)",
            ip,
            email,
            current_ip_count,
            current_account_count,
        )

    async def record_login_success(self, ip: str, email: str) -> None:
        """Resets the account failure counter upon successful authentication.

        The IP counter is deliberately NOT reset, allowing it to decay by TTL,
        which mitigates distributed credential stuffing against multiple accounts from one IP.
        """
        _, account_key = self.get_keys(ip, email)
        await self.repository.reset_key(account_key)
        logger.info("Reset account rate-limit counter on successful login: %s", email)
