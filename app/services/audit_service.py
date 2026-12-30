import logging
from typing import Any, Dict, Optional

from app.repositories.audit_repository import AuditRepository

logger = logging.getLogger("go24.audit")


class AuditService:
    def __init__(self, repo: Optional[AuditRepository] = None):
        self.repo = repo or AuditRepository()

    async def record(
        self,
        actor_id: str,
        actor_role: str,
        action: str,
        target_type: str,
        actor_email: Optional[str] = None,
        target_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        ip_address: Optional[str] = None,
    ) -> None:
        """Safely records an audit entry without disrupting the primary request flow on failure."""
        try:
            await self.repo.log_event(
                actor_id=actor_id,
                actor_role=actor_role,
                action=action,
                target_type=target_type,
                actor_email=actor_email,
                target_id=target_id,
                details=details,
                ip_address=ip_address,
            )
            logger.info("AUDIT: [%s] by %s (%s) on %s:%s", action, actor_role, actor_id, target_type, target_id)
        except Exception as exc:
            logger.error("Failed to write audit entry for %s: %s", action, exc)
