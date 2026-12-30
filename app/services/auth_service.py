import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from fastapi import BackgroundTasks, Response

from app.core.config import settings
from app.core.errors import (
    AppException,
    ForbiddenException,
    RateLimitException,
    UnauthorizedException,
    UnprocessableException,
)
from app.core.security import (
    create_access_token,
    generate_otp_code,
    generate_random_token,
    hash_otp,
    hash_password,
    hash_token,
    verify_otp_hash,
    verify_password,
)
from app.models.auth import LoginRequest, RegisterCitizenRequest, TokenResponse
from app.repositories.citizen_repository import CitizenRepository
from app.repositories.officer_repository import OfficerRepository
from app.repositories.otp_repository import OtpRepository
from app.repositories.service_area_repository import ServiceAreaRepository
from app.repositories.token_repository import TokenRepository
from app.services.email_service import EmailService
from app.services.rate_limiter import RateLimiter

logger = logging.getLogger("go24.auth_service")


class AuthService:
    def __init__(
        self,
        citizen_repo: Optional[CitizenRepository] = None,
        officer_repo: Optional[OfficerRepository] = None,
        service_area_repo: Optional[ServiceAreaRepository] = None,
        token_repo: Optional[TokenRepository] = None,
        otp_repo: Optional[OtpRepository] = None,
        email_service: Optional[EmailService] = None,
        rate_limiter: Optional[RateLimiter] = None,
    ):
        self.citizen_repo = citizen_repo or CitizenRepository()
        self.officer_repo = officer_repo or OfficerRepository()
        self.service_area_repo = service_area_repo or ServiceAreaRepository()
        self.token_repo = token_repo or TokenRepository()
        self.otp_repo = otp_repo or OtpRepository()
        self.email_service = email_service or EmailService()
        self.rate_limiter = rate_limiter or RateLimiter()

    async def register_citizen(
        self,
        req: RegisterCitizenRequest,
        background_tasks: BackgroundTasks,
    ) -> Dict[str, str]:
        # 1. Validate pincode against Mysuru allow-list in go24_complaints database
        is_allowed = await self.service_area_repo.is_pincode_allowed(req.pincode, "mysuru")
        if not is_allowed:
            raise UnprocessableException(
                code="OUTSIDE_SERVICE_AREA",
                message="Go-24 currently serves Mysuru only",
                details={"pincode": req.pincode},
            )

        email = req.email.strip().lower()

        # 2. Check if email already registered (Citizen or Officer)
        existing_citizen = await self.citizen_repo.get_by_email(email)
        existing_officer = await self.officer_repo.get_by_email(email)

        # Anti-enumeration: Return generic message if email already exists
        if existing_officer:
            logger.info(
                "Registration attempt for existing officer email: %s. Returning generic message.",
                email,
            )
            return {"message": "Verification email sent"}

        if existing_citizen:
            if existing_citizen.get("email_verified"):
                logger.info(
                    "Registration attempt for verified email: %s. Returning generic message.",
                    email,
                )
                return {"message": "Verification email sent"}

            # Unverified citizen re-submitting signup: dispatch a fresh OTP + link (within rate limits)
            now = datetime.now(timezone.utc)
            cooldown_since = now - timedelta(seconds=settings.OTP_COOLDOWN_SECONDS)
            hour_since = now - timedelta(hours=1)
            recent_cooldown = await self.otp_repo.get_recent_requests(email, since=cooldown_since)
            recent_hour = await self.otp_repo.get_recent_requests(email, since=hour_since)
            if not recent_cooldown and len(recent_hour) < settings.OTP_MAX_PER_HOUR:
                raw_token = generate_random_token(32)
                token_hash = hash_token(raw_token)
                expires_at = now + timedelta(hours=settings.EMAIL_VERIFICATION_TTL_HOURS)
                await self.token_repo.create_email_verification(email, token_hash, expires_at)

                signup_otp = generate_otp_code()
                otp_hash = hash_otp(signup_otp)
                otp_expires_at = now + timedelta(minutes=settings.OTP_TTL_MINUTES)
                await self.otp_repo.create_otp(
                    email=email,
                    otp_hash=otp_hash,
                    expires_at=otp_expires_at,
                    purpose="email_verification",
                )
                background_tasks.add_task(
                    self.email_service.send_verification_email,
                    to_email=email,
                    token=raw_token,
                    language=req.language,
                    otp=signup_otp,
                )
                logger.info("Dispatched fresh signup OTP for unverified email: %s", email)
            else:
                logger.info(
                    "Skipped duplicate signup OTP due to cooldown/rate limit for: %s", email
                )
            return {"message": "Verification email sent"}

        # 3. Create citizen with Argon2 password hash
        password_hash = hash_password(req.password)
        await self.citizen_repo.create_citizen(
            full_name=req.full_name,
            email=email,
            password_hash=password_hash,
            address=req.address,
            pincode=req.pincode,
            gender=req.gender,
            language=req.language,
            policy_version=settings.POLICY_VERSION,
        )

        # 4. Generate verification token (24h) and 6-digit signup OTP (10m)
        raw_token = generate_random_token(32)
        token_hash = hash_token(raw_token)
        expires_at = datetime.now(timezone.utc) + timedelta(
            hours=settings.EMAIL_VERIFICATION_TTL_HOURS
        )
        await self.token_repo.create_email_verification(email, token_hash, expires_at)

        signup_otp = generate_otp_code()
        otp_hash = hash_otp(signup_otp)
        otp_expires_at = datetime.now(timezone.utc) + timedelta(minutes=settings.OTP_TTL_MINUTES)
        await self.otp_repo.create_otp(
            email=email,
            otp_hash=otp_hash,
            expires_at=otp_expires_at,
            purpose="email_verification",
        )

        # 5. Dispatch verification email (OTP + link) via background task
        background_tasks.add_task(
            self.email_service.send_verification_email,
            to_email=email,
            token=raw_token,
            language=req.language,
            otp=signup_otp,
        )

        return {"message": "Verification email sent"}

    async def verify_email(self, token: str) -> Dict[str, str]:
        token_hash = hash_token(token.strip())
        record = await self.token_repo.get_email_verification(token_hash)

        now = datetime.now(timezone.utc)
        if not record or record.get("used"):
            raise AppException(
                code="INVALID_TOKEN",
                message="Verification token is invalid or has already been used",
                status_code=400,
            )

        expires_at = record["expires_at"]
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)

        if expires_at < now:
            raise AppException(
                code="INVALID_TOKEN",
                message="Verification token has expired",
                status_code=400,
            )

        # Atomically mark verification token used and set citizen email_verified
        await self.token_repo.mark_email_verification_used(token_hash)
        await self.citizen_repo.mark_email_verified(record["email"])

        logger.info("Email verified successfully for: %s", record["email"])
        return {"message": "Email verified successfully"}

    async def verify_signup_otp(self, email: str, otp: str) -> Dict[str, str]:
        normalized_email = email.strip().lower()
        record = await self.otp_repo.get_latest_active_otp(
            normalized_email, purpose="email_verification"
        )
        now = datetime.now(timezone.utc)

        if not record:
            raise AppException(
                code="INVALID_OTP",
                message="Invalid or expired verification OTP",
                status_code=400,
            )

        expires_at = record["expires_at"]
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)

        if expires_at < now:
            raise AppException(
                code="INVALID_OTP",
                message="Verification OTP has expired. Please request a new one.",
                status_code=400,
            )

        if record.get("attempts", 0) >= settings.OTP_MAX_ATTEMPTS:
            raise AppException(
                code="OTP_MAX_ATTEMPTS",
                message="Maximum OTP attempts exceeded. Please request a new OTP.",
                status_code=400,
            )

        if not verify_otp_hash(record["otp_hash"], otp.strip()):
            await self.otp_repo.increment_attempts(record["_id"])
            raise AppException(
                code="INVALID_OTP",
                message="Invalid verification OTP",
                status_code=400,
            )

        await self.otp_repo.mark_used(record["_id"])
        await self.citizen_repo.mark_email_verified(normalized_email)
        logger.info("Email verified via signup OTP for: %s", normalized_email)
        return {"message": "Email verified successfully"}

    async def resend_signup_otp(
        self, email: str, background_tasks: BackgroundTasks
    ) -> Dict[str, str]:
        normalized_email = email.strip().lower()
        generic_response = {"message": "Verification OTP sent"}

        citizen = await self.citizen_repo.get_by_email(normalized_email)
        if not citizen or citizen.get("email_verified"):
            return generic_response

        now = datetime.now(timezone.utc)
        cooldown_since = now - timedelta(seconds=settings.OTP_COOLDOWN_SECONDS)
        recent_in_cooldown = await self.otp_repo.get_recent_requests(
            normalized_email, since=cooldown_since
        )
        if recent_in_cooldown:
            raise RateLimitException(
                retry_after=settings.OTP_COOLDOWN_SECONDS,
                code="OTP_COOLDOWN",
                message=f"Please wait {settings.OTP_COOLDOWN_SECONDS} seconds before requesting another OTP.",
            )

        hour_since = now - timedelta(hours=1)
        recent_in_hour = await self.otp_repo.get_recent_requests(
            normalized_email, since=hour_since
        )
        if len(recent_in_hour) >= settings.OTP_MAX_PER_HOUR:
            raise RateLimitException(
                retry_after=3600,
                code="OTP_RATE_LIMIT",
                message="Maximum OTP requests per hour exceeded. Please try again later.",
            )

        raw_token = generate_random_token(32)
        token_hash = hash_token(raw_token)
        token_expires = now + timedelta(hours=settings.EMAIL_VERIFICATION_TTL_HOURS)
        await self.token_repo.create_email_verification(normalized_email, token_hash, token_expires)

        signup_otp = generate_otp_code()
        otp_hash = hash_otp(signup_otp)
        otp_expires = now + timedelta(minutes=settings.OTP_TTL_MINUTES)
        await self.otp_repo.create_otp(
            email=normalized_email,
            otp_hash=otp_hash,
            expires_at=otp_expires,
            purpose="email_verification",
        )

        background_tasks.add_task(
            self.email_service.send_verification_email,
            to_email=normalized_email,
            token=raw_token,
            language=citizen.get("language", "en"),
            otp=signup_otp,
        )
        return generic_response

    async def login(
        self, req: LoginRequest, response: Response, client_ip: str = "127.0.0.1"
    ) -> TokenResponse:
        email = req.email.strip().lower()

        # 0. Check rate-limit lockouts and CAPTCHA challenge
        await self.rate_limiter.check_login_allowed(client_ip, email, req.captcha_token)

        # Generic credential failure response to prevent account enumeration
        generic_cred_error = UnauthorizedException(
            code="INVALID_CREDENTIALS",
            message="Invalid email or password",
        )

        user_id: str
        role: str
        user_name: str
        dept: Optional[str] = None
        language: Optional[str] = "en"

        # 1. Resolve role from officers collection first (includes admins)
        officer = await self.officer_repo.get_by_email(email)
        if officer:
            if officer.get("status") != "active":
                await self.rate_limiter.record_login_failure(client_ip, email)
                raise generic_cred_error
            if not verify_password(officer["password_hash"], req.password):
                await self.rate_limiter.record_login_failure(client_ip, email)
                raise generic_cred_error
            user_id = str(officer["_id"])
            role = officer["role"]
            user_name = officer["name"]
            dept = officer.get("department_id")
        else:
            # 2. Check citizens collection
            citizen = await self.citizen_repo.get_by_email(email)
            if not citizen:
                await self.rate_limiter.record_login_failure(client_ip, email)
                raise generic_cred_error
            if citizen.get("status") != "active":
                await self.rate_limiter.record_login_failure(client_ip, email)
                raise generic_cred_error
            # An unverified account cannot log in (does not count as wrong password failure)
            if not citizen.get("email_verified"):
                raise ForbiddenException(
                    code="EMAIL_NOT_VERIFIED",
                    message="Please verify your email before logging in",
                )
            if not verify_password(citizen["password_hash"], req.password):
                await self.rate_limiter.record_login_failure(client_ip, email)
                raise generic_cred_error
            user_id = str(citizen["_id"])
            role = "citizen"
            user_name = citizen["full_name"]
            language = citizen.get("language", "en")

        # 3. Successful authentication: reset account failure counter
        await self.rate_limiter.record_login_success(client_ip, email)

        # 4. Create 15-minute access token
        access_token = create_access_token(subject=user_id, role=role, dept=dept)

        # 4. Create 7-day rotating refresh token with family_id
        raw_refresh = generate_random_token(32)
        family_id = str(uuid.uuid4())
        token_hash = hash_token(raw_refresh)
        expires_at = datetime.now(timezone.utc) + timedelta(days=settings.JWT_REFRESH_TTL_DAYS)
        await self.token_repo.create_refresh_token(
            user_id=user_id,
            role=role,
            token_hash=token_hash,
            family_id=family_id,
            expires_at=expires_at,
        )

        # 5. Set httpOnly cookie scoped to /api/v1/auth
        # Cross-site HTTPS deployments (Vercel <-> Render) require SameSite=None; Secure=True
        cookie_samesite = "lax" if settings.is_dev else "none"
        response.set_cookie(
            key="refresh_token",
            value=raw_refresh,
            max_age=settings.JWT_REFRESH_TTL_DAYS * 86400,
            httponly=True,
            secure=not settings.is_dev,
            samesite=cookie_samesite,
            path="/api/v1/auth",
        )

        user_payload: Dict[str, Any] = {
            "id": user_id,
            "name": user_name,
            "email": email,
            "language": language,
        }
        if dept:
            user_payload["department"] = dept

        return TokenResponse(
            access_token=access_token,
            role=role,
            user=user_payload,
        )

    async def refresh_token(
        self, refresh_token_cookie: Optional[str], response: Response
    ) -> TokenResponse:
        if not refresh_token_cookie:
            raise UnauthorizedException(code="UNAUTHORIZED", message="Refresh token missing")

        token_hash = hash_token(refresh_token_cookie.strip())
        record = await self.token_repo.get_refresh_token(token_hash)
        if not record:
            raise UnauthorizedException(code="INVALID_TOKEN", message="Invalid refresh token")

        # Reuse detection: if a revoked token is presented, revoke the entire family
        if record.get("revoked"):
            logger.warning(
                "Refresh token reuse detected for family %s. Revoking entire token family.",
                record.get("family_id"),
            )
            await self.token_repo.revoke_token_family(record["family_id"])
            response.delete_cookie(key="refresh_token", path="/api/v1/auth")
            raise UnauthorizedException(
                code="TOKEN_REUSED",
                message="Refresh token reuse detected. All sessions in this family have been invalidated.",
            )

        now = datetime.now(timezone.utc)
        expires_at = record["expires_at"]
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)

        if expires_at < now:
            raise UnauthorizedException(code="TOKEN_EXPIRED", message="Refresh token has expired")

        # Invalidate current token (rotation)
        await self.token_repo.revoke_refresh_token(token_hash)

        # Issue new refresh token in the same family
        new_raw_refresh = generate_random_token(32)
        new_token_hash = hash_token(new_raw_refresh)
        new_expires_at = now + timedelta(days=settings.JWT_REFRESH_TTL_DAYS)
        await self.token_repo.create_refresh_token(
            user_id=record["user_id"],
            role=record["role"],
            token_hash=new_token_hash,
            family_id=record["family_id"],
            expires_at=new_expires_at,
        )

        cookie_samesite = "lax" if settings.is_dev else "none"
        response.set_cookie(
            key="refresh_token",
            value=new_raw_refresh,
            max_age=settings.JWT_REFRESH_TTL_DAYS * 86400,
            httponly=True,
            secure=not settings.is_dev,
            samesite=cookie_samesite,
            path="/api/v1/auth",
        )

        # Load current user to issue access token
        user_id = record["user_id"]
        role = record["role"]
        dept: Optional[str] = None
        user_name: str
        email: str
        language: Optional[str] = "en"

        if role == "citizen":
            citizen = await self.citizen_repo.get_by_id(user_id)
            if not citizen or citizen.get("status") != "active":
                raise UnauthorizedException(code="USER_INACTIVE", message="Account is inactive")
            user_name = citizen["full_name"]
            email = citizen["email"]
            language = citizen.get("language", "en")
        else:
            officer = await self.officer_repo.get_by_id(user_id)
            if not officer or officer.get("status") != "active":
                raise UnauthorizedException(code="USER_INACTIVE", message="Account is inactive")
            user_name = officer["name"]
            email = officer["email"]
            dept = officer.get("department_id")

        new_access_token = create_access_token(subject=user_id, role=role, dept=dept)
        return TokenResponse(
            access_token=new_access_token,
            role=role,
            user={
                "id": user_id,
                "name": user_name,
                "email": email,
                "language": language,
            },
        )

    async def logout(
        self, refresh_token_cookie: Optional[str], response: Response
    ) -> Dict[str, str]:
        if refresh_token_cookie:
            token_hash = hash_token(refresh_token_cookie.strip())
            await self.token_repo.revoke_refresh_token(token_hash)
        response.delete_cookie(key="refresh_token", path="/api/v1/auth")
        return {"message": "Logged out successfully"}
