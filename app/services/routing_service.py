import logging
from typing import Any, Dict, Optional

from app.core.config import settings
from app.repositories.department_repository import DepartmentRepository

logger = logging.getLogger("go24.routing")


class RoutingService:
    """Routes complaints to municipal departments based on problem category."""

    def __init__(self, dept_repo: Optional[DepartmentRepository] = None):
        self._dept_repo = dept_repo if dept_repo is not None else DepartmentRepository()

    async def route_complaint(self, category: str) -> Dict[str, Any]:
        """Maps category to an active department, falling back to ADMIN_UNASSIGNED."""
        clean_cat = category.strip().lower()
        dept = await self._dept_repo.get_by_category(clean_cat)
        if dept:
            return dept

        logger.warning(
            "No active department found for category '%s'; falling back to ADMIN_UNASSIGNED",
            clean_cat,
        )
        fallback = await self._dept_repo.get_by_code("ADMIN_UNASSIGNED")
        if fallback:
            return fallback

        # Hard fallback dictionary if DB seed is missing
        return {
            "code": "ADMIN_UNASSIGNED",
            "name": "Unassigned Civic Inquiries",
            "email": settings.ADMIN_FALLBACK_EMAIL,
            "categories": ["any"],
            "active": True,
        }

    async def get_department_by_code(self, code: str) -> Optional[Dict[str, Any]]:
        """Retrieves department details by unique code."""
        return await self._dept_repo.get_by_code(code.strip().upper())
