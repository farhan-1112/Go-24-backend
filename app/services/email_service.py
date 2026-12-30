import asyncio
import logging
from typing import Any, Dict, Optional

import httpx

from app.core.config import settings

logger = logging.getLogger("go24.email")


class EmailService:
    """Wrapper around Brevo transactional SMTP API with retry logic and console fallback."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_url: Optional[str] = None,
        sender_name: Optional[str] = None,
        sender_address: Optional[str] = None,
    ):
        self.api_key = api_key if api_key is not None else settings.BREVO_API_KEY
        self.api_url = api_url if api_url is not None else settings.BREVO_API_URL
        self.sender_name = sender_name if sender_name is not None else settings.EMAIL_SENDER_NAME
        self.sender_address = (
            sender_address if sender_address is not None else settings.EMAIL_SENDER_ADDRESS
        )

    async def send_email(
        self,
        to_email: str,
        subject: str,
        html_content: str,
        max_retries: int = 3,
    ) -> bool:
        """Sends an email with up to max_retries attempts.

        If BREVO_API_KEY is not configured, logs content to console for local development.
        Never raises exceptions to callers; logs failures safely.
        """
        # Local development fallback when no Brevo API key is configured
        if not self.api_key:
            if not settings.is_dev:
                logger.error(
                    "BREVO_API_KEY is not configured in %s environment; email to %s was not sent.",
                    settings.APP_ENV,
                    to_email,
                )
                return False
            logger.info(
                "[LOCAL DEV EMAIL] To: %s | Subject: %s | Body length: %d chars (content suppressed to avoid logging tokens/OTPs)",
                to_email,
                subject,
                len(html_content or ""),
            )
            return True

        headers = {
            "api-key": self.api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        payload: Dict[str, Any] = {
            "sender": {"name": self.sender_name, "email": self.sender_address},
            "to": [{"email": to_email}],
            "subject": subject,
            "htmlContent": html_content,
        }

        async with httpx.AsyncClient(timeout=10.0) as client:
            for attempt in range(1, max_retries + 1):
                try:
                    response = await client.post(self.api_url, json=payload, headers=headers)
                    if response.status_code in {200, 201, 202}:
                        logger.info(
                            "Email sent successfully to %s on attempt %d", to_email, attempt
                        )
                        return True
                    logger.warning(
                        "Brevo API error on attempt %d: status %d body %s",
                        attempt,
                        response.status_code,
                        response.text,
                    )
                except Exception as exc:
                    logger.warning(
                        "Exception sending email to %s on attempt %d: %s", to_email, attempt, exc
                    )

                if attempt < max_retries:
                    # Exponential backoff: 0.5s, 1.0s, 2.0s
                    await asyncio.sleep(0.5 * (2 ** (attempt - 1)))

        logger.error("Failed to send email to %s after %d attempts.", to_email, max_retries)
        return False

    async def send_verification_email(
        self, to_email: str, token: str, language: str = "en", otp: Optional[str] = None
    ) -> bool:
        verification_link = f"{settings.FRONTEND_ORIGIN}/verify-email?token={token}"
        if settings.is_dev:
            logger.info("[DEV EMAIL] Verification email queued for %s (token/OTP redacted from logs)", to_email)

        otp_block_kn = (
            f"<p>ನಿಮ್ಮ ಸೈನ್-ಅಪ್ ಪರಿಶೀಲನಾ ಒಟಿಪಿ (10 ನಿಮಿಷಗಳ ಕಾಲ ಮಾನ್ಯ):</p><h2>{otp}</h2>"
            if otp
            else ""
        )
        otp_block_en = (
            f"<p>Your signup verification OTP (valid for 10 minutes):</p><h2>{otp}</h2>"
            if otp
            else ""
        )

        if language == "kn":
            subject = "Go-24: ನಿಮ್ಮ ಇಮೇಲ್ ವಿಳಾಸವನ್ನು ಪರಿಶೀಲಿಸಿ"
            body = (
                f"<p>Go-24 ಗೆ ಸುಸ್ವಾಗತ.</p>"
                f"{otp_block_kn}"
                f"<p>ಅಥವಾ ನಿಮ್ಮ ಖಾತೆಯನ್ನು ಸಕ್ರಿಯಗೊಳಿಸಲು ಈ ಲಿಂಕ್ ಕ್ಲಿಕ್ ಮಾಡಿ:</p>"
                f"<p><a href='{verification_link}'>{verification_link}</a></p>"
                f"<p>ಈ ಲಿಂಕ್ 24 ಗಂಟೆಗಳ ಕಾಲ ಮಾನ್ಯವಾಗಿರುತ್ತದೆ.</p>"
            )
        else:
            subject = "Go-24: Verify your email address"
            body = (
                f"<p>Welcome to Go-24 (Mysuru).</p>"
                f"{otp_block_en}"
                f"<p>Or click the link below to verify your email address:</p>"
                f"<p><a href='{verification_link}'>{verification_link}</a></p>"
                f"<p>This link is valid for 24 hours.</p>"
            )
        return await self.send_email(to_email=to_email, subject=subject, html_content=body)

    async def send_otp_email(self, to_email: str, otp: str, language: str = "en") -> bool:
        if settings.is_dev:
            logger.info("[DEV EMAIL] Password reset OTP email queued for %s (OTP redacted from logs)", to_email)

        if language == "kn":
            subject = "Go-24: ಪಾಸ್‌ವರ್ಡ್ ಮರುಹೊಂದಿಸುವ ಒಟಿಪಿ"
            body = (
                f"<p>ನಿಮ್ಮ ಪಾಸ್‌ವರ್ಡ್ ಮರುಹೊಂದಿಸಲು ಒಟಿಪಿ:</p>"
                f"<h2>{otp}</h2>"
                f"<p>ಈ ಕೋಡ್ 10 ನಿಮಿಷಗಳ ಕಾಲ ಮಾನ್ಯವಾಗಿರುತ್ತದೆ. ಯಾರಿಗೂ ಹಂಚಿಕೊಳ್ಳಬೇಡಿ.</p>"
            )
        else:
            subject = "Go-24: Password reset OTP"
            body = (
                f"<p>Your One-Time Password (OTP) for resetting your password is:</p>"
                f"<h2>{otp}</h2>"
                f"<p>This code is valid for 10 minutes. Do not share it with anyone.</p>"
            )
        return await self.send_email(to_email=to_email, subject=subject, html_content=body)

    async def send_complaint_filed_department_email(
        self,
        to_email: str,
        tracking_id: str,
        category: str,
        locality: str,
        lat: float,
        lng: float,
        photo_url: str,
        trust_band: str,
        flags: list,
    ) -> bool:
        """Sends new complaint dispatch notice to the assigned municipal department."""
        try:
            osm_link = f"https://www.openstreetmap.org/?mlat={lat}&mlon={lng}#map=17/{lat}/{lng}"
            flags_str = ", ".join(flags) if flags else "None"
            subject = f"[Go-24 Notice] New {category.capitalize()} Report: {tracking_id}"
            body = (
                f"<h2>New Civic Grievance Lodged</h2>"
                f"<p><strong>Tracking ID:</strong> {tracking_id}</p>"
                f"<p><strong>Category:</strong> {category}</p>"
                f"<p><strong>Locality:</strong> {locality or 'Mysuru'}</p>"
                f"<p><strong>Map Location:</strong> <a href='{osm_link}' target='_blank' rel='noopener noreferrer'>View on OpenStreetMap ({lat}, {lng})</a></p>"
                f"<p><strong>Photo Evidence:</strong> <a href='{photo_url}' target='_blank'>View Submitted Photo</a></p>"
                f"<p><strong>Evidence Trust Level:</strong> {trust_band.upper()} (Flags: {flags_str})</p>"
            )
            return await self.send_email(to_email=to_email, subject=subject, html_content=body)
        except Exception as exc:
            logger.error("Failed to send complaint filed department email: %s", exc)
            return False

    async def send_complaint_filed_citizen_email(
        self,
        to_email: str,
        tracking_id: str,
        language: str = "en",
    ) -> bool:
        """Sends complaint confirmation and tracking link to the citizen."""
        try:
            tracking_link = f"{settings.FRONTEND_ORIGIN}/citizen/complaints/{tracking_id}"
            if language == "kn":
                subject = f"Go-24: ನಿಮ್ಮ ದೂರು ಸ್ವೀಕರಿಸಲ್ಪಟ್ಟಿದೆ ({tracking_id})"
                body = (
                    f"<h2>ದೂರು ಯಶಸ್ವಿಯಾಗಿ ದಾಖಲಾಗಿದೆ</h2>"
                    f"<p>ನಿಮ್ಮ ದೂರನ್ನು ಮೈಸೂರು ನಗರ ಪಾಲಿಕೆಗೆ ಕಳುಹಿಸಲಾಗಿದೆ.</p>"
                    f"<p><strong>ಟ್ರ್ಯಾಕಿಂಗ್ ಐಡಿ:</strong> {tracking_id}</p>"
                    f"<p>ನಿಮ್ಮ ದೂರಿನ ಪ್ರಗತಿಯನ್ನು ವೀಕ್ಷಿಸಲು ಈ ಕೆಳಗಿನ ಲಿಂಕ್ ಬಳಸಿ:</p>"
                    f"<p><a href='{tracking_link}'>{tracking_link}</a></p>"
                )
            else:
                subject = f"Go-24: Complaint Lodged Successfully ({tracking_id})"
                body = (
                    f"<h2>Civic Grievance Lodged Successfully</h2>"
                    f"<p>Your report has been routed to the relevant Mysuru City Corporation division.</p>"
                    f"<p><strong>Tracking ID:</strong> {tracking_id}</p>"
                    f"<p>Track your complaint resolution status here:</p>"
                    f"<p><a href='{tracking_link}'>{tracking_link}</a></p>"
                )
            return await self.send_email(to_email=to_email, subject=subject, html_content=body)
        except Exception as exc:
            logger.error("Failed to send complaint filed citizen email: %s", exc)
            return False

    async def send_status_update_email(
        self,
        to_email: str,
        tracking_id: str,
        new_status: str,
        note: Optional[str] = "",
        language: str = "en",
    ) -> bool:
        """Sends complaint status update notification to the citizen (PRD 6.10)."""
        try:
            tracking_link = f"{settings.FRONTEND_ORIGIN}/citizen/complaints/{tracking_id}"
            formatted_status = new_status.replace("_", " ").title()
            note_line = f"<p><strong>Officer Note:</strong> {note}</p>" if note else ""

            if language == "kn":
                subject = f"Go-24: ದೂರು {tracking_id} ಸ್ಥಿತಿ ನವೀಕರಣ: {formatted_status}"
                body = (
                    f"<h2>ನಿಮ್ಮ ದೂರಿನ ಸ್ಥಿತಿ ನವೀಕರಿಸಲಾಗಿದೆ</h2>"
                    f"<p><strong>ಟ್ರ್ಯಾಕಿಂಗ್ ಐಡಿ:</strong> {tracking_id}</p>"
                    f"<p><strong>ಹೊಸ ಸ್ಥಿತಿ:</strong> {formatted_status}</p>"
                    f"{note_line}"
                    f"<p>ವಿವರಗಳನ್ನು ಪರಿಶೀಲಿಸಲು ಈ ಲಿಂಕ್ ಬಳಸಿ:</p>"
                    f"<p><a href='{tracking_link}'>{tracking_link}</a></p>"
                )
            else:
                subject = f"Go-24: Status Update for {tracking_id} - {formatted_status}"
                body = (
                    f"<h2>Your Complaint Status Has Been Updated</h2>"
                    f"<p><strong>Tracking ID:</strong> {tracking_id}</p>"
                    f"<p><strong>New Status:</strong> {formatted_status}</p>"
                    f"{note_line}"
                    f"<p>View full details on the Go-24 portal:</p>"
                    f"<p><a href='{tracking_link}'>{tracking_link}</a></p>"
                )
            return await self.send_email(to_email=to_email, subject=subject, html_content=body)
        except Exception as exc:
            logger.error("Failed to send status update email: %s", exc)
            return False

    async def send_officer_message_email(
        self,
        to_email: str,
        tracking_id: str,
        message_text: str,
        language: str = "en",
    ) -> bool:
        """Sends officer message notification to the citizen (PRD 6.10)."""
        try:
            tracking_link = f"{settings.FRONTEND_ORIGIN}/citizen/complaints/{tracking_id}"
            if language == "kn":
                subject = f"Go-24: ದೂರು {tracking_id} ಗೆ ಅಧಿಕಾರಿಯ ಸಂದೇಶ"
                body = (
                    f"<h2>ನಿಮ್ಮ ದೂರಿಗೆ ಹೊಸ ಸಂದೇಶ ಬಂದಿದೆ</h2>"
                    f"<p><strong>ಟ್ರ್ಯಾಕಿಂಗ್ ಐಡಿ:</strong> {tracking_id}</p>"
                    f"<blockquote style='border-left: 4px solid #2563eb; padding-left: 12px; margin: 16px 0; color: #374151;'>"
                    f"{message_text}"
                    f"</blockquote>"
                    f"<p>ಪ್ರತಿಕ್ರಿಯಿಸಲು ಅಥವಾ ವಿವರಗಳನ್ನು ನೋಡಲು ಭೇಟಿ ನೀಡಿ:</p>"
                    f"<p><a href='{tracking_link}'>{tracking_link}</a></p>"
                )
            else:
                subject = f"Go-24: New message regarding {tracking_id}"
                body = (
                    f"<h2>A Department Officer has sent a message regarding your report</h2>"
                    f"<p><strong>Tracking ID:</strong> {tracking_id}</p>"
                    f"<blockquote style='border-left: 4px solid #2563eb; padding-left: 12px; margin: 16px 0; color: #374151;'>"
                    f"{message_text}"
                    f"</blockquote>"
                    f"<p>View details or reply on the Go-24 portal:</p>"
                    f"<p><a href='{tracking_link}'>{tracking_link}</a></p>"
                )
            return await self.send_email(to_email=to_email, subject=subject, html_content=body)
        except Exception as exc:
            logger.error("Failed to send officer message email: %s", exc)
            return False

    async def send_complaint_reopened_email(
        self,
        to_email: str,
        tracking_id: str,
        category: str,
        reason: str,
    ) -> bool:
        """Sends reopened complaint dispatch notice to the department inbox (PRD 6.7, 6.10)."""
        try:
            subject = f"[Go-24 Notice] Complaint Reopened by Citizen: {tracking_id}"
            body = (
                f"<h2>Civic Grievance Reopened by Citizen</h2>"
                f"<p>The citizen has reported that grievance <strong>{tracking_id}</strong> is unresolved and reopened it.</p>"
                f"<p><strong>Category:</strong> {category}</p>"
                f"<p><strong>Citizen Reason:</strong></p>"
                f"<blockquote style='border-left: 4px solid #ef4444; padding-left: 12px; margin: 16px 0; color: #374151;'>"
                f"{reason}"
                f"</blockquote>"
                f"<p><a href='{settings.FRONTEND_ORIGIN}/officer/complaints/{tracking_id}'>Open in Officer Portal</a></p>"
            )
            return await self.send_email(to_email=to_email, subject=subject, html_content=body)
        except Exception as exc:
            logger.error("Failed to send complaint reopened email to department: %s", exc)
            return False
