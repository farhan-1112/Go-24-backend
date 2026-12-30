import logging
from typing import Optional

import httpx

from app.core.config import settings

logger = logging.getLogger("go24.captcha")


class CaptchaService:
    """Pluggable CAPTCHA verifier. Automatically bypassed in development."""

    def __init__(self, secret_key: Optional[str] = None):
        self.secret_key = secret_key if secret_key is not None else settings.CAPTCHA_SECRET

    async def verify(self, captcha_token: Optional[str]) -> bool:
        # Bypassed in development or when no secret is configured
        if settings.is_dev or not self.secret_key:
            logger.debug("CAPTCHA verification bypassed in dev/testing environment.")
            return bool(captcha_token) if not settings.is_dev else True

        if not captcha_token:
            return False

        # In production, verify with provider (e.g. Cloudflare Turnstile or Google reCAPTCHA)
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                res = await client.post(
                    "https://challenges.cloudflare.com/turnstile/v0/siteverify",
                    data={"secret": self.secret_key, "response": captcha_token},
                )
                data = res.json()
                return data.get("success", False)
        except Exception as exc:
            logger.error("CAPTCHA verification service error: %s", exc)
            return False
