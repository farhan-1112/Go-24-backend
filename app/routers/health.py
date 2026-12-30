from fastapi import APIRouter

from app.core.config import settings
from app.services.ai.factory import get_ai_readiness_info

router = APIRouter(tags=["Health"])


@router.get("/healthz", summary="Health check endpoint")
async def health_check() -> dict:
    """Returns application status for Docker and orchestrator probes."""
    return {
        "status": "ok",
        "app": "go24-backend",
        "environment": settings.APP_ENV,
    }


@router.get("/readyz", summary="Readiness probe including AI vision model status")
@router.get("/api/v1/readyz", include_in_schema=False)
async def readiness_check() -> dict:
    """Reports application readiness and whether an AI vision model is loaded without exposing paths."""
    ai_info = get_ai_readiness_info()
    return {
        "status": "ok",
        "app": "go24-backend",
        "environment": settings.APP_ENV,
        "ai": ai_info,
    }
