import pytest

from app.core.config import settings
from app.services.ai.base import PROMPT_VERSION, VisionResult
from app.services.ai.factory import get_ai_provider
from app.services.ai.fake_provider import FakeAIProvider


@pytest.mark.asyncio
async def test_fake_ai_provider_deterministic():
    provider = FakeAIProvider(model_version="test-model")
    res_pothole = await provider.analyse(b"fake_jpeg_bytes", "pothole")
    assert res_pothole.category == "pothole"
    assert res_pothole.category_confidence >= 0.8
    assert res_pothole.severity in {"low", "medium", "high"}
    assert res_pothole.model_version == "test-model"
    assert res_pothole.prompt_version == PROMPT_VERSION
    assert res_pothole.likely_ai_generated is False

    res_garbage = await provider.analyse(b"fake_jpeg_bytes", "garbage")
    assert res_garbage.category == "garbage"
    assert res_garbage.severity == "high"


@pytest.mark.asyncio
async def test_fake_ai_provider_hooks():
    provider = FakeAIProvider()

    # Test custom result hook
    custom = VisionResult(
        category="other",
        category_confidence=0.99,
        severity="low",
        likely_ai_generated=True,
        ai_generated_confidence=0.95,
        scene_description="AI generated cat image",
        model_version="custom-v1",
        prompt_version=PROMPT_VERSION,
    )
    provider.set_next_result(custom)
    res = await provider.analyse(b"...", "pothole")
    assert res.category == "other"
    assert res.likely_ai_generated is True
    assert res.ai_generated_confidence == 0.95

    # Test failure hook
    provider.set_should_fail(True)
    with pytest.raises(RuntimeError):
        await provider.analyse(b"...", "pothole")

    # Reset
    provider.reset()
    res2 = await provider.analyse(b"...", "pothole")
    assert res2.category == "pothole"


def test_ai_factory_selection(monkeypatch):
    # 1. Kill switch
    monkeypatch.setattr(settings, "AI_ENABLED", False)
    assert get_ai_provider() is None

    # 2. AI_PROVIDER = off
    monkeypatch.setattr(settings, "AI_ENABLED", True)
    monkeypatch.setattr(settings, "AI_PROVIDER", "off")
    assert get_ai_provider() is None

    # 3. AI_PROVIDER = fake (allowed in dev/test, refused outside dev/test)
    monkeypatch.setattr(settings, "APP_ENV", "test")
    monkeypatch.setattr(settings, "AI_PROVIDER", "fake")
    provider = get_ai_provider()
    assert isinstance(provider, FakeAIProvider)

    monkeypatch.setattr(settings, "APP_ENV", "prod")
    assert get_ai_provider() is None

    monkeypatch.setattr(settings, "APP_ENV", "dev")
    # 4. AI_PROVIDER = gemini with missing key -> returns None gracefully
    monkeypatch.setattr(settings, "AI_PROVIDER", "gemini")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    assert get_ai_provider() is None
