import logging
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional

from fastapi import BackgroundTasks

from app.core.config import settings
from app.core.errors import AppException
from app.core.security import generate_otp_code, hash_otp, hash_password, verify_otp_hash
from app.repositories.citizen_repository import CitizenRepository
from app.repositories.officer_repository import OfficerRepository
from app.repositories.otp_repository import OtpRepository
from app.repositories.token_repository import TokenRepository
from app.services.email_service import EmailService

logger = logging.getLogger("go24.otp_service")


class OtpService:
    def __init__(
        self,
        otp_repo: Optional[OtpRepository] = None,
        citizen_repo: Optional[CitizenRepository] = None,
        officer_repo: Optional[OfficerRepository] = None,
        token_repo: Optional[TokenRepository] = None,
        email_service: Optional[EmailService] = None,
    ):
        self.otp_repo = otp_repo or OtpRepository()
        self.citizen_repo = citizen_repo or CitizenRepository()
        self.officer_repo = officer_repo or OfficerRepository()
        self.token_repo = token_repo or TokenRepository()
        self.email_service = email_service or EmailService()

    async def request_password_reset(
        self,
        email: str,
        background_tasks: BackgroundTasks,
    ) -> Dict[str, str]:
        normalized_email = email.strip().lower()
        generic_response = {"message": "If this email exists, an OTP was sent"}

        # 1. Check if account exists in citizens or officers
        citizen = await self.citizen_repo.get_by_email(normalized_email)
        officer = await self.officer_repo.get_by_email(normalized_email)

        # Anti-enumeration: If account does not exist, silently return generic response
        if not citizen and not officer:
            logger.info("Forgot password requested for non-existent email: %s", normalized_email)
            return generic_response

        language = "en"
        if citizen:
            language = citizen.get("language", "en")

        now = datetime.now(timezone.utc)

        # 2. Check 60-second resend cooldown
        cooldown_since = now - timedelta(seconds=settings.OTP_COOLDOWN_SECONDS)
        recent_in_cooldown = await self.otp_repo.get_recent_requests(
            normalized_email, since=cooldown_since
        )
        if recent_in_cooldown:
            logger.warning(
                "OTP requested within cooldown period for %s. Suppressing new email.",
                normalized_email,
            )
            return generic_response

        # 3. Check hourly limit: maximum 3 OTPs per hour per email
        hour_since = now - timedelta(hours=1)
        recent_in_hour = await self.otp_repo.get_recent_requests(normalized_email, since=hour_since)
        if len(recent_in_hour) >= settings.OTP_MAX_PER_HOUR:
            logger.warning(
                "Hourly OTP limit (%d) reached for %s. Suppressing new email.",
                settings.OTP_MAX_PER_HOUR,
                normalized_email,
            )
            return generic_response

        # 4. Generate 6-digit random OTP and store HMAC-SHA256
        otp = generate_otp_code()
        otp_hash = hash_otp(otp)
        expires_at = now + timedelta(minutes=settings.OTP_TTL_MINUTES)
        await self.otp_repo.create_otp(
            email=normalized_email,
            otp_hash=otp_hash,
            expires_at=expires_at,
            purpose="password_reset",
        )

        # 5. Dispatch OTP via background task
        background_tasks.add_task(
            self.email_service.send_otp_email,
            to_email=normalized_email,
            otp=otp,
            language=language,
        )

        logger.info("Generated and dispatched password reset OTP for: %s", normalized_email)
        return generic_response

    async def reset_password(
        self,
        email: str,
        otp: str,
        new_password: str,
    ) -> Dict[str, str]:
        normalized_email = email.strip().lower()

        # 1. Resolve user account
        user_id: str
        is_officer = False
        officer = await self.officer_repo.get_by_email(normalized_email)
        if officer:
            user_id = str(officer["_id"])
            is_officer = True
        else:
            citizen = await self.citizen_repo.get_by_email(normalized_email)
            if not citizen:
                raise AppException(
                    code="INVALID_OTP",
                    message="Invalid or expired OTP",
                    status_code=400,
                )
            user_id = str(citizen["_id"])

        # 2. Fetch latest active OTP request
        record = await self.otp_repo.get_latest_active_otp(
            normalized_email, purpose="password_reset"
        )
        if not record or record.get("used"):
            raise AppException(
                code="INVALID_OTP",
                message="Invalid or expired OTP",
                status_code=400,
            )

        now = datetime.now(timezone.utc)
        expires_at = record["expires_at"]
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)

        # 3. Check expiration
        if expires_at < now:
            await self.otp_repo.mark_used(record["_id"])
            raise AppException(
                code="OTP_EXPIRED",
                message="OTP has expired. Please request a new one.",
                status_code=400,
            )

        # 4. Check attempts
        if record.get("attempts", 0) >= settings.OTP_MAX_ATTEMPTS:
            await self.otp_repo.mark_used(record["_id"])
            raise AppException(
                code="OTP_ATTEMPTS_EXCEEDED",
                message="Maximum OTP verification attempts exceeded. Please request a new OTP.",
                status_code=400,
            )

        # 5. Constant-time comparison
        is_valid = verify_otp_hash(record["otp_hash"], otp.strip())
        if not is_valid:
            attempts = await self.otp_repo.increment_attempts(record["_id"])
            if attempts >= settings.OTP_MAX_ATTEMPTS:
                await self.otp_repo.mark_used(record["_id"])
                raise AppException(
                    code="OTP_ATTEMPTS_EXCEEDED",
                    message="Maximum OTP verification attempts exceeded. Please request a new OTP.",
                    status_code=400,
                )
            raise AppException(
                code="INVALID_OTP",
                message=f"Invalid OTP code. {settings.OTP_MAX_ATTEMPTS - attempts} attempt(s) remaining.",
                status_code=400,
            )

        # 6. OTP is valid: mark single-use OTP as used
        await self.otp_repo.mark_used(record["_id"])

        # 7. Update password hash
        new_hash = hash_password(new_password)
        if is_officer:
            await self.officer_repo.update_password(normalized_email, new_hash)
        else:
            await self.citizen_repo.update_password(normalized_email, new_hash)

        # 8. Security requirement: revoke all active refresh tokens for this user
        revoked_count = await self.token_repo.revoke_all_user_tokens(user_id)
        logger.info(
            "Password reset successful for %s. Revoked %d refresh token(s).",
            normalized_email,
            revoked_count,
        )

        return {"message": "Password reset successfully. Please log in with your new password."}
