import re
from typing import Any, Dict, Literal, Optional

from pydantic import EmailStr, Field, field_validator

from app.models.common import BaseResponseModel, BaseStrictModel

# Password policy: >= 8 characters, at least 1 uppercase, 1 lowercase, 1 digit, 1 special char
PASSWORD_REGEX = re.compile(
    r"^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[!@#$%^&*(),.?\":{}|<>_+\-=\[\]\\/`~]).{8,}$"
)


def validate_password_complexity(v: str) -> str:
    if not PASSWORD_REGEX.match(v):
        raise ValueError(
            "Password must be at least 8 characters long and contain at least one uppercase letter, "
            "one lowercase letter, one digit, and one special character."
        )
    return v


class RegisterCitizenRequest(BaseStrictModel):
    full_name: str = Field(..., min_length=2, max_length=80, description="Full name of the citizen")
    email: EmailStr = Field(..., description="Unique email address")
    password: str = Field(..., min_length=8, description="Strong password")
    gender: Optional[str] = Field(default=None, description="Optional gender")
    address: str = Field(
        ..., min_length=2, max_length=250, description="Mysuru residential address"
    )
    pincode: str = Field(..., pattern=r"^\d{6}$", description="6-digit Indian Postal Code")
    language: Literal["en", "kn"] = Field(default="en", description="Preferred language: en or kn")
    consent: Literal[True] = Field(
        ..., description="Mandatory acceptance of terms and privacy policy"
    )

    @field_validator("password")
    @classmethod
    def check_password(cls, v: str) -> str:
        return validate_password_complexity(v)


class VerifyEmailRequest(BaseStrictModel):
    token: str = Field(..., min_length=16, description="Email verification token received in email")


class VerifySignupOtpRequest(BaseStrictModel):
    email: EmailStr = Field(..., description="Registered email address")
    otp: str = Field(..., pattern=r"^\d{6}$", description="6-digit signup verification OTP")


class ResendSignupOtpRequest(BaseStrictModel):
    email: EmailStr = Field(..., description="Registered email address")


class LoginRequest(BaseStrictModel):
    email: EmailStr = Field(..., description="Registered email address")
    password: str = Field(..., min_length=1, description="Account password")
    role: Optional[str] = Field(
        default=None, description="Optional role hint (ignored; role is resolved from database)"
    )
    captcha_token: Optional[str] = Field(
        default=None, description="CAPTCHA response token when challenged"
    )


class TokenResponse(BaseResponseModel):
    access_token: str
    role: str
    user: Dict[str, Any]


class ForgotPasswordRequest(BaseStrictModel):
    email: EmailStr = Field(..., description="Email address for password reset")


class ResetPasswordRequest(BaseStrictModel):
    email: EmailStr = Field(..., description="Email address being reset")
    otp: str = Field(..., pattern=r"^\d{6}$", description="6-digit OTP code")
    new_password: str = Field(..., min_length=8, description="New strong password")

    @field_validator("new_password")
    @classmethod
    def check_new_password(cls, v: str) -> str:
        return validate_password_complexity(v)


class CreateOfficerRequest(BaseStrictModel):
    name: str = Field(..., min_length=2, max_length=80, description="Officer's full name")
    email: EmailStr = Field(..., description="Official government email address")
    password: str = Field(..., min_length=8, description="Initial password")
    department_id: str = Field(..., description="Department code, e.g. ROADS or SANITATION")

    @field_validator("password")
    @classmethod
    def check_password(cls, v: str) -> str:
        return validate_password_complexity(v)


class OfficerResponse(BaseResponseModel):
    id: str
    name: str
    email: str
    department_id: str
    role: str
    status: str
