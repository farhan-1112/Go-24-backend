import logging
from typing import Any, Dict, Optional, Tuple

from app.core.config import settings
from app.services.ai.base import AIProvider
from app.services.ai.civic_ensemble_provider import CivicEnsembleProvider
from app.services.ai.fake_provider import FakeAIProvider
from app.services.ai.gemini_provider import GeminiAIProvider
from app.services.ai.go24_v05_provider import Go24V05MultiLabelProvider
from app.services.ai.go24_v06_provider import Go24V06Provider
from app.services.ai.local_provider import LocalVisionProvider

logger = logging.getLogger("go24.ai.factory")

_fake_singleton: Optional[FakeAIProvider] = None
_local_cache: Dict[Tuple[str, int, int, int], LocalVisionProvider] = {}
_ensemble_cache: Dict[Tuple[str, float, int, int, int], CivicEnsembleProvider] = {}
_v05_singleton: Optional[Go24V05MultiLabelProvider] = None
_v06_singleton: Optional[Go24V06Provider] = None


def get_fake_ai_provider() -> FakeAIProvider:
    """Returns singleton fake provider instance for tests."""
    global _fake_singleton
    if _fake_singleton is None:
        _fake_singleton = FakeAIProvider()
    return _fake_singleton


def get_local_ai_provider() -> LocalVisionProvider:
    """Returns cached LocalVisionProvider instance keyed by configuration settings."""
    key = (
        settings.AI_MODEL_DIR,
        int(settings.AI_LOCAL_MAX_CONCURRENCY),
        int(settings.AI_LOCAL_MAX_QUEUE),
        int(settings.AI_LOCAL_TIMEOUT_SECONDS),
    )
    provider = _local_cache.get(key)
    if provider is None:
        provider = LocalVisionProvider(
            model_dir=settings.AI_MODEL_DIR,
            max_concurrency=settings.AI_LOCAL_MAX_CONCURRENCY,
            max_queue=settings.AI_LOCAL_MAX_QUEUE,
            timeout_seconds=settings.AI_LOCAL_TIMEOUT_SECONDS,
        )
        _local_cache[key] = provider
    return provider


def clear_local_provider_cache() -> None:
    """Clears cached LocalVisionProvider instances (used in unit tests)."""
    _local_cache.clear()


def get_ensemble_ai_provider() -> CivicEnsembleProvider:
    """Returns cached CivicEnsembleProvider instance keyed by configuration settings."""
    key = (
        settings.AI_ENSEMBLE_MODEL_PATH,
        float(settings.AI_RELEVANCE_THRESHOLD),
        int(settings.AI_LOCAL_MAX_CONCURRENCY),
        int(settings.AI_LOCAL_MAX_QUEUE),
        int(settings.AI_LOCAL_TIMEOUT_SECONDS),
    )
    provider = _ensemble_cache.get(key)
    if provider is None:
        provider = CivicEnsembleProvider(
            model_path=settings.AI_ENSEMBLE_MODEL_PATH,
            relevance_threshold=settings.AI_RELEVANCE_THRESHOLD,
            max_concurrency=settings.AI_LOCAL_MAX_CONCURRENCY,
            max_queue=settings.AI_LOCAL_MAX_QUEUE,
            timeout_seconds=max(15, int(settings.AI_LOCAL_TIMEOUT_SECONDS)),
        )
        _ensemble_cache[key] = provider
    return provider


def clear_ensemble_provider_cache() -> None:
    """Clears cached CivicEnsembleProvider instances (used in unit tests)."""
    _ensemble_cache.clear()


def get_v05_ai_provider() -> Go24V05MultiLabelProvider:
    """Returns cached Go24V05MultiLabelProvider instance (shared MobileNetV2-12 multi-label ONNX)."""
    global _v05_singleton
    if _v05_singleton is None:
        _v05_singleton = Go24V05MultiLabelProvider(
            max_concurrency=settings.AI_LOCAL_MAX_CONCURRENCY,
            max_queue=settings.AI_LOCAL_MAX_QUEUE,
            timeout_seconds=max(10, int(settings.AI_LOCAL_TIMEOUT_SECONDS)),
        )
    return _v05_singleton


def get_v06_ai_provider() -> Go24V06Provider:
    """Returns cached Go24V06Provider instance (calibrated 6-class road-defect ONNX + relative severity)."""
    global _v06_singleton
    if _v06_singleton is None:
        _v06_singleton = Go24V06Provider(
            max_concurrency=settings.AI_LOCAL_MAX_CONCURRENCY,
            max_queue=settings.AI_LOCAL_MAX_QUEUE,
            timeout_seconds=max(12, int(settings.AI_LOCAL_TIMEOUT_SECONDS)),
        )
    return _v06_singleton


def get_ai_provider() -> Optional[AIProvider]:
    """Resolves and returns the configured AI provider.

    Returns None if AI is disabled or provider is 'off', signaling
    that AI analysis should be marked 'skipped'.
    """
    if not settings.AI_ENABLED:
        logger.debug("AI analysis is disabled by AI_ENABLED kill-switch.")
        return None

    provider_name = (settings.AI_PROVIDER or "off").strip().lower()

    if provider_name == "off":
        return None

    if provider_name == "fake":
        if (settings.APP_ENV or "dev").strip().lower() not in {"dev", "test"}:
            logger.error(
                "Refusing AI_PROVIDER='fake' in APP_ENV='%s'; fake AI is restricted to dev/test.",
                settings.APP_ENV,
            )
            return None
        return get_fake_ai_provider()

    if provider_name == "local":
        return get_local_ai_provider()

    if provider_name in ("ensemble", "local_ensemble"):
        return get_ensemble_ai_provider()

    if provider_name in ("v05", "v05_multilabel"):
        return get_v05_ai_provider()

    if provider_name in ("v06", "v06_road_defect"):
        return get_v06_ai_provider()

    if provider_name == "gemini":
        if not settings.GEMINI_API_KEY:
            logger.warning(
                "AI_PROVIDER is set to 'gemini' but GEMINI_API_KEY is empty. AI analysis will be disabled."
            )
            return None
        return GeminiAIProvider(
            api_key=settings.GEMINI_API_KEY,
            model=settings.AI_MODEL,
            timeout_seconds=settings.AI_TIMEOUT_SECONDS,
        )

    logger.warning("Unrecognized AI_PROVIDER '%s'. Falling back to disabled.", provider_name)
    return None


def get_ai_readiness_info() -> Dict[str, Any]:
    """Returns AI model readiness status for /readyz without exposing filesystem paths."""
    if not settings.AI_ENABLED or (settings.AI_PROVIDER or "off").strip().lower() == "off":
        return {"provider": "off", "model_loaded": False, "model_version": None, "is_pilot": False}

    provider_name = settings.AI_PROVIDER.strip().lower()
    if provider_name == "local":
        local_p = get_local_ai_provider()
        return {
            "provider": "local",
            "model_loaded": local_p.is_loaded,
            "model_version": local_p.model_version if local_p.is_loaded else None,
            "is_pilot": bool(
                settings.AI_PILOT_ADVISORY
                or (local_p._manifest.get("is_pilot") if local_p.is_loaded else False)
            ),
        }
    if provider_name in ("ensemble", "local_ensemble"):
        ens_p = get_ensemble_ai_provider()
        return {
            "provider": "ensemble",
            "model_loaded": ens_p.is_loaded,
            "model_version": ens_p.model_version if ens_p.is_loaded else None,
            "is_pilot": bool(settings.AI_PILOT_ADVISORY),
        }
    if provider_name in ("v05", "v05_multilabel"):
        v05_p = get_v05_ai_provider()
        return {
            "provider": "v05",
            "model_loaded": v05_p.is_loaded,
            "model_version": v05_p.model_version if v05_p.is_loaded else None,
            "is_pilot": bool(settings.AI_PILOT_ADVISORY),
        }
    if provider_name in ("v06", "v06_road_defect"):
        v06_p = get_v06_ai_provider()
        return {
            "provider": "v06",
            "model_loaded": v06_p.is_loaded,
            "model_version": v06_p.model_version if v06_p.is_loaded else None,
            "is_pilot": bool(settings.AI_PILOT_ADVISORY),
        }
    if provider_name == "fake":
        if (settings.APP_ENV or "dev").strip().lower() not in {"dev", "test"}:
            return {"provider": "off", "model_loaded": False, "model_version": None, "is_pilot": False}
        return {
            "provider": "fake",
            "model_loaded": True,
            "model_version": "fake-vision-v1",
            "is_simulated": True,
            "is_pilot": False,
        }
    if provider_name == "gemini":
        configured = bool(settings.GEMINI_API_KEY)
        return {
            "provider": "gemini",
            "model_loaded": configured,
            "model_version": settings.AI_MODEL if configured else None,
            "is_pilot": bool(settings.AI_PILOT_ADVISORY),
        }
    return {"provider": provider_name, "model_loaded": False, "model_version": None, "is_pilot": False}
