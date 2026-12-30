from typing import Any, Callable, Dict, Optional

import jwt
from fastapi import Depends, Header

from app.core.errors import ForbiddenException, UnauthorizedException
from app.core.security import decode_access_token
from app.repositories.citizen_repository import CitizenRepository
from app.repositories.officer_repository import OfficerRepository


def get_citizen_repo() -> CitizenRepository:
    return CitizenRepository()


def get_officer_repo() -> OfficerRepository:
    return OfficerRepository()


async def get_current_user(
    authorization: Optional[str] = Header(None, alias="Authorization"),
    citizen_repo: CitizenRepository = Depends(get_citizen_repo),
    officer_repo: OfficerRepository = Depends(get_officer_repo),
) -> Dict[str, Any]:
    """Validates the Authorization Bearer JWT and loads the active user from MongoDB."""
    if not authorization or not authorization.startswith("Bearer "):
        raise UnauthorizedException(
            code="UNAUTHORIZED",
            message="Authentication credentials were not provided or invalid",
        )

    token = authorization.split(" ", 1)[1].strip()
    try:
        payload = decode_access_token(token)
    except jwt.ExpiredSignatureError:
        raise UnauthorizedException(code="TOKEN_EXPIRED", message="Access token has expired")
    except jwt.PyJWTError:
        raise UnauthorizedException(code="INVALID_TOKEN", message="Invalid access token")

    sub = payload.get("sub")
    role = payload.get("role")
    dept = payload.get("dept")

    if not sub or not role:
        raise UnauthorizedException(code="INVALID_TOKEN", message="Malformed token claims")

    if role == "citizen":
        user = await citizen_repo.get_by_id(sub)
        if not user or user.get("status") != "active":
            raise UnauthorizedException(
                code="USER_INACTIVE", message="Citizen account is inactive or not found"
            )
        return {
            "id": str(user["_id"]),
            "name": user["full_name"],
            "email": user["email"],
            "role": "citizen",
            "language": user.get("language", "en"),
            "status": user["status"],
            "department_id": None,
        }
    elif role in {"officer", "admin"}:
        officer = await officer_repo.get_by_id(sub)
        if not officer or officer.get("status") != "active":
            raise UnauthorizedException(
                code="USER_INACTIVE", message="Officer account is inactive or not found"
            )
        return {
            "id": str(officer["_id"]),
            "name": officer["name"],
            "email": officer["email"],
            "role": officer["role"],
            "status": officer["status"],
            "department_id": officer.get("department_id", dept),
            "language": "en",
        }

    raise UnauthorizedException(code="INVALID_ROLE", message="Unrecognised account role")


async def get_optional_current_user(
    authorization: Optional[str] = Header(None, alias="Authorization"),
    citizen_repo: CitizenRepository = Depends(get_citizen_repo),
    officer_repo: OfficerRepository = Depends(get_officer_repo),
) -> Optional[Dict[str, Any]]:
    """Returns the authenticated user when an Authorization header is present, else None."""
    if not authorization:
        return None
    return await get_current_user(
        authorization=authorization,
        citizen_repo=citizen_repo,
        officer_repo=officer_repo,
    )


def require_role(*allowed_roles: str) -> Callable:
    """Dependency factory enforcing backend Role-Based Access Control (RBAC)."""

    async def role_checker(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        if user["role"] not in allowed_roles:
            raise ForbiddenException(
                code="FORBIDDEN",
                message=f"Access denied. Requires one of roles: {', '.join(allowed_roles)}",
            )
        return user

    return role_checker


async def officer_scope(
    officer: Dict[str, Any] = Depends(require_role("officer", "admin")),
) -> Dict[str, Optional[str]]:
    """Injects the officer's department scope for query segregation."""
    return {"department_code": officer.get("department_id")}
