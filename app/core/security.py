import hashlib
import hmac
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError

from app.core.config import settings

_hasher = PasswordHasher()


def hash_password(password: str) -> str:
    """Hashes a plaintext password using Argon2id."""
    return _hasher.hash(password)


def verify_password(password_hash: str, candidate_password: str) -> bool:
    """Verifies a candidate password against an Argon2 hash.

    Returns False on mismatch rather than raising exceptions.
    """
    try:
        return _hasher.verify(password_hash, candidate_password)
    except (VerifyMismatchError, Exception):
        return False


def password_needs_rehash(password_hash: str) -> bool:
    """Checks whether the password hash was generated with older parameters."""
    return _hasher.check_needs_rehash(password_hash)


def create_access_token(
    subject: str,
    role: str,
    dept: Optional[str] = None,
    expires_delta: Optional[timedelta] = None,
) -> str:
    """Issues an RFC-compliant JWT access token with short TTL.

    Claims include sub, role, dept (if officer), iat, exp, and jti.
    """
    now = datetime.now(timezone.utc)
    expire = now + (expires_delta or timedelta(minutes=settings.JWT_ACCESS_TTL_MIN))
    payload: Dict[str, Any] = {
        "sub": subject,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
        "jti": str(uuid.uuid4()),
    }
    if dept is not None:
        payload["dept"] = dept

    return jwt.encode(payload, settings.JWT_SECRET, algorithm=settings.JWT_ALGORITHM)


def decode_access_token(token: str) -> Dict[str, Any]:
    """Decodes and cryptographically validates a JWT access token."""
    return jwt.decode(
        token,
        settings.JWT_SECRET,
        algorithms=[settings.JWT_ALGORITHM],
        options={"require": ["sub", "role", "exp", "iat", "jti"]},
    )


def generate_random_token(length_bytes: int = 32) -> str:
    """Generates a cryptographically strong, URL-safe random token."""
    return secrets.token_urlsafe(length_bytes)


def hash_token(token: str) -> str:
    """Computes a SHA-256 hex digest of a token string before database storage."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def generate_otp_code() -> str:
    """Generates an unguessable 6-digit OTP code using secrets."""
    return f"{secrets.randbelow(1_000_000):06d}"


def hash_otp(otp: str) -> str:
    """Generates an HMAC-SHA256 digest of an OTP using the server secret."""
    return hmac.new(
        settings.OTP_HMAC_SECRET.encode("utf-8"),
        otp.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def verify_otp_hash(stored_hash: str, candidate_otp: str) -> bool:
    """Constant-time HMAC comparison to prevent timing side-channel attacks."""
    candidate_hash = hash_otp(candidate_otp)
    return hmac.compare_digest(stored_hash, candidate_hash)
