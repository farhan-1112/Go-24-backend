from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Cookie, Depends, Request, Response, status

from app.models.auth import (
    ForgotPasswordRequest,
    LoginRequest,
    RegisterCitizenRequest,
    ResendSignupOtpRequest,
    ResetPasswordRequest,
    TokenResponse,
    VerifyEmailRequest,
    VerifySignupOtpRequest,
)
from app.services.auth_service import AuthService
from app.services.otp_service import OtpService

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication"])


def get_auth_service() -> AuthService:
    return AuthService()


def get_otp_service() -> OtpService:
    return OtpService()


@router.post(
    "/register",
    status_code=status.HTTP_201_CREATED,
    summary="Register a new citizen account",
)
async def register_citizen(
    req: RegisterCitizenRequest,
    background_tasks: BackgroundTasks,
    auth_service: AuthService = Depends(get_auth_service),
) -> dict:
    """Registers a citizen in Mysuru and sends a verification email link."""
    return await auth_service.register_citizen(req, background_tasks)


@router.post(
    "/verify-email",
    status_code=status.HTTP_200_OK,
    summary="Verify citizen email address",
)
async def verify_email(
    req: VerifyEmailRequest,
    auth_service: AuthService = Depends(get_auth_service),
) -> dict:
    """Verifies a citizen's email address using the one-time token."""
    return await auth_service.verify_email(req.token)


@router.post(
    "/verify-signup-otp",
    status_code=status.HTTP_200_OK,
    summary="Verify citizen email address with 6-digit signup OTP",
)
async def verify_signup_otp(
    req: VerifySignupOtpRequest,
    auth_service: AuthService = Depends(get_auth_service),
) -> dict:
    """Verifies a citizen's email address using the 6-digit OTP sent on signup."""
    return await auth_service.verify_signup_otp(req.email, req.otp)


@router.post(
    "/resend-signup-otp",
    status_code=status.HTTP_200_OK,
    summary="Resend 6-digit signup verification OTP",
)
async def resend_signup_otp(
    req: ResendSignupOtpRequest,
    background_tasks: BackgroundTasks,
    auth_service: AuthService = Depends(get_auth_service),
) -> dict:
    """Resends the 6-digit signup verification OTP with rate limiting."""
    return await auth_service.resend_signup_otp(req.email, background_tasks)


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate citizen or officer",
)
async def login(
    req: LoginRequest,
    response: Response,
    request: Request,
    auth_service: AuthService = Depends(get_auth_service),
) -> TokenResponse:
    """Authenticates citizen or officer, returning JWT and setting refresh cookie."""
    client_ip = request.client.host if request.client else "127.0.0.1"
    return await auth_service.login(req, response, client_ip=client_ip)


@router.post(
    "/refresh",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Rotate refresh token and issue new access token",
)
async def refresh_tokens(
    response: Response,
    refresh_token: Optional[str] = Cookie(None),
    auth_service: AuthService = Depends(get_auth_service),
) -> TokenResponse:
    """Rotates refresh token and returns a fresh access token."""
    return await auth_service.refresh_token(refresh_token, response)


@router.post(
    "/logout",
    status_code=status.HTTP_200_OK,
    summary="Revoke refresh token and clear cookie",
)
async def logout(
    response: Response,
    refresh_token: Optional[str] = Cookie(None),
    auth_service: AuthService = Depends(get_auth_service),
) -> dict:
    """Revokes the active refresh token and clears the authentication cookie."""
    return await auth_service.logout(refresh_token, response)


@router.post(
    "/forgot-password",
    status_code=status.HTTP_200_OK,
    summary="Request a 6-digit password reset OTP",
)
async def forgot_password(
    req: ForgotPasswordRequest,
    background_tasks: BackgroundTasks,
    otp_service: OtpService = Depends(get_otp_service),
) -> dict:
    """Sends a 6-digit password reset OTP if the email exists."""
    return await otp_service.request_password_reset(req.email, background_tasks)


@router.post(
    "/reset-password",
    status_code=status.HTTP_200_OK,
    summary="Verify OTP and reset account password",
)
async def reset_password(
    req: ResetPasswordRequest,
    otp_service: OtpService = Depends(get_otp_service),
) -> dict:
    """Verifies OTP and resets account password, revoking all existing sessions."""
    return await otp_service.reset_password(req.email, req.otp, req.new_password)
