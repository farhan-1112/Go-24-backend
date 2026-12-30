import pytest

from app.services.email_service import EmailService


@pytest.mark.asyncio
async def test_email_service_uses_brevo_api_for_auth_and_officer_actions(monkeypatch):
    posted = []

    class _FakeResponse:
        status_code = 201
        text = '{"messageId":"<test@brevo>"}'

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, json=None, headers=None):
            posted.append({"url": url, "json": json, "headers": headers})
            return _FakeResponse()

    monkeypatch.setattr("app.services.email_service.httpx.AsyncClient", _FakeAsyncClient)

    svc = EmailService(
        api_key="xkeysib-test-key",
        api_url="https://api.brevo.com/v3/smtp/email",
        sender_name="Go-24 Mysuru",
        sender_address="noreply@go24.in",
    )

    assert await svc.send_verification_email(
        to_email="citizen@example.com", token="tok_1234567890abcdef", otp="654321"
    )
    assert await svc.send_otp_email(to_email="citizen@example.com", otp="123456")
    assert await svc.send_status_update_email(
        to_email="citizen@example.com",
        tracking_id="GO24-MYS-001",
        new_status="in_progress",
        note="Crew dispatched",
    )
    assert await svc.send_officer_message_email(
        to_email="citizen@example.com",
        tracking_id="GO24-MYS-001",
        message_text="Inspection scheduled at 10 AM.",
    )

    assert len(posted) == 4
    for call in posted:
        assert call["url"] == "https://api.brevo.com/v3/smtp/email"
        assert call["headers"]["api-key"] == "xkeysib-test-key"
        assert call["json"]["sender"]["email"] == "noreply@go24.in"
        assert call["json"]["to"] == [{"email": "citizen@example.com"}]

    assert "654321" in posted[0]["json"]["htmlContent"]
    assert "123456" in posted[1]["json"]["htmlContent"]
    assert "In Progress" in posted[2]["json"]["subject"]
    assert "Inspection scheduled at 10 AM." in posted[3]["json"]["htmlContent"]
