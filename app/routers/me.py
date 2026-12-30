from typing import Any, Dict

from fastapi import APIRouter, Depends

from app.dependencies import get_current_user
from app.models.user import UserProfileResponse

router = APIRouter(prefix="/api/v1", tags=["Users"])


@router.get(
    "/me",
    response_model=UserProfileResponse,
    summary="Get current authenticated user profile",
)
async def get_my_profile(
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> UserProfileResponse:
    """Returns the authenticated citizen, officer, or admin profile."""
    return UserProfileResponse(
        id=current_user["id"],
        name=current_user["name"],
        email=current_user["email"],
        role=current_user["role"],
        department_id=current_user.get("department_id"),
        language=current_user.get("language"),
        status=current_user["status"],
    )
