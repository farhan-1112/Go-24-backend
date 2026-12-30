from unittest.mock import AsyncMock

import pytest

from app.db.seed import seed_database


@pytest.mark.asyncio
async def test_register_and_verify_signup_otp_flow(
    client, auth_database, complaints_database, monkeypatch
):
    await seed_database(auth_database, complaints_database)

    captured = {}

    async def fake_send_verification_email(self, to_email, token, language="en", otp=None):
        captured["email"] = to_email
        captured["token"] = token
        captured["otp"] = otp
        return True

    monkeypatch.setattr(
        "app.services.email_service.EmailService.send_verification_email",
        fake_send_verification_email,
    )

    reg_resp = await client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Signup OTP Citizen",
            "email": "signupotp@example.com",
            "password": "StrongPassword@123",
            "address": "Kuvempunagar, Mysuru",
            "pincode": "570023",
            "language": "en",
            "consent": True,
        },
    )
    assert reg_resp.status_code == 201
    assert captured.get("otp") is not None
    assert len(captured["otp"]) == 6

    # Wrong OTP fails
    bad_resp = await client.post(
        "/api/v1/auth/verify-signup-otp",
        json={"email": "signupotp@example.com", "otp": "000000" if captured["otp"] != "000000" else "111111"},
    )
    assert bad_resp.status_code == 400
    assert bad_resp.json()["error"]["code"] == "INVALID_OTP"

    # Correct OTP succeeds and marks citizen email_verified
    ok_resp = await client.post(
        "/api/v1/auth/verify-signup-otp",
        json={"email": "signupotp@example.com", "otp": captured["otp"]},
    )
    assert ok_resp.status_code == 200
    cit = await auth_database.citizens.find_one({"email": "signupotp@example.com"})
    assert cit is not None
    assert cit["email_verified"] is True

    # Reusing the same OTP fails
    reuse_resp = await client.post(
        "/api/v1/auth/verify-signup-otp",
        json={"email": "signupotp@example.com", "otp": captured["otp"]},
    )
    assert reuse_resp.status_code == 400


@pytest.mark.asyncio
async def test_resend_signup_otp_enforces_cooldown(
    client, auth_database, complaints_database, monkeypatch
):
    await seed_database(auth_database, complaints_database)
    monkeypatch.setattr(
        "app.services.email_service.EmailService.send_verification_email",
        AsyncMock(return_value=True),
    )

    await client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Cooldown Citizen",
            "email": "cooldown@example.com",
            "password": "StrongPassword@123",
            "address": "Kuvempunagar, Mysuru",
            "pincode": "570023",
            "language": "en",
            "consent": True,
        },
    )

    resend_resp = await client.post(
        "/api/v1/auth/resend-signup-otp",
        json={"email": "cooldown@example.com"},
    )
    assert resend_resp.status_code == 429
    assert resend_resp.json()["error"]["code"] == "OTP_COOLDOWN"


@pytest.mark.asyncio
async def test_reregister_unverified_citizen_sends_fresh_otp(
    client, auth_database, complaints_database, monkeypatch
):
    await seed_database(auth_database, complaints_database)
    sent = []

    async def fake_send(self, to_email, token, language="en", otp=None):
        sent.append(otp)
        return True

    monkeypatch.setattr(
        "app.services.email_service.EmailService.send_verification_email",
        fake_send,
    )

    # Seed an unverified citizen with no recent OTP requests
    await auth_database.citizens.insert_one(
        {
            "full_name": "Old Unverified",
            "email": "unverified.retry@example.com",
            "password_hash": "hash",
            "address": "Mysuru",
            "pincode": "570023",
            "language": "en",
            "email_verified": False,
        }
    )

    resp = await client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Old Unverified",
            "email": "unverified.retry@example.com",
            "password": "StrongPassword@123",
            "address": "Kuvempunagar, Mysuru",
            "pincode": "570023",
            "language": "en",
            "consent": True,
        },
    )
    assert resp.status_code == 201
    assert len(sent) == 1
    assert sent[0] is not None and len(sent[0]) == 6
