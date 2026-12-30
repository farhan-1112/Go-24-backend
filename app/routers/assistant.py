"""FastAPI router for the bilingual Go-24 AI Civic Assistant (`POST /api/v1/assistant/chat`)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field, field_validator

from app.core.config import settings
from app.core.errors import RateLimitException
from app.dependencies import get_optional_current_user
from app.services.assistant_service import AssistantService, check_rate_limit

router = APIRouter(prefix="/api/v1/assistant", tags=["AI Civic Assistant"])


def get_assistant_service() -> AssistantService:
    return AssistantService()


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=1000)


class AssistantChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    language: Literal["en", "kn"] = "en"
    history: Optional[List[HistoryTurn]] = Field(default=None, max_length=12)

    @field_validator("message")
    @classmethod
    def validate_message(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty.")
        if len(cleaned) > settings.ASSISTANT_MAX_MESSAGE_CHARS:
            raise ValueError(
                f"Message exceeds maximum length of {settings.ASSISTANT_MAX_MESSAGE_CHARS} characters."
            )
        return cleaned


@router.get("/status", summary="Check whether the AI Civic Assistant is enabled and configured")
async def get_assistant_status() -> Dict[str, Any]:
    key_set = bool(settings.GEMINI_API_KEY and settings.GEMINI_API_KEY.strip())
    return {
        "enabled": bool(settings.ASSISTANT_ENABLED),
        "configured": key_set,
        "model": settings.AI_MODEL,
        "languages": ["en", "kn"],
    }


@router.post("/chat", summary="Ask the bilingual Go-24 AI Civic Assistant (public or authenticated citizen)")
async def assistant_chat(
    body: AssistantChatRequest,
    request: Request,
    user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
    svc: AssistantService = Depends(get_assistant_service),
) -> Dict[str, Any]:
    if user and user.get("id"):
        rate_key = f"user:{user['id']}"
    else:
        client_host = request.client.host if request.client else "unknown"
        rate_key = f"ip:{client_host}"

    allowed, retry_after = check_rate_limit(rate_key)
    if not allowed:
        raise RateLimitException(
            retry_after=retry_after,
            code="ASSISTANT_RATE_LIMIT",
            message="You have reached the hourly Civic Assistant limit. Please try again later.",
        )

    history_dicts = [h.model_dump() for h in body.history] if body.history else None
    return await svc.chat(
        message=body.message,
        language=body.language,
        history=history_dicts,
        user=user,
    )
