"""Admin Self-Learning AI Monitoring, Feedback Approval, Retraining & Model Registry Router."""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Query, status
from pydantic import BaseModel, Field

from app.dependencies import require_role
from app.services.ai.self_learning_service import SelfLearningService
from app.services.audit_service import AuditService

router = APIRouter(prefix="/api/v1/admin/ai", tags=["admin-ai"])


def get_self_learning_service() -> SelfLearningService:
    return SelfLearningService()


def get_audit_service() -> AuditService:
    return AuditService()


class VerifyFeedbackBody(BaseModel):
    decision: Literal["approved", "rejected"]
    notes: Optional[str] = Field(default=None, max_length=300)


class RetrainTriggerBody(BaseModel):
    force: bool = False


class PromoteModelBody(BaseModel):
    reason: Optional[str] = Field(default=None, max_length=300)


class RollbackModelBody(BaseModel):
    reason: Optional[str] = Field(default=None, max_length=300)


@router.get("/dashboard", summary="Self-learning AI monitoring metrics (Admin only)")
async def get_ai_learning_dashboard(
    current_admin: Dict[str, Any] = Depends(require_role("admin")),
    svc: SelfLearningService = Depends(get_self_learning_service),
) -> Dict[str, Any]:
    return await svc.get_dashboard_metrics()


@router.get("/feedback", summary="List structured officer AI feedback queue (Admin only)")
async def list_officer_ai_feedback(
    verification_status: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=100),
    current_admin: Dict[str, Any] = Depends(require_role("admin")),
    svc: SelfLearningService = Depends(get_self_learning_service),
) -> Dict[str, Any]:
    col = svc.db["officer_ai_feedback"]
    query: Dict[str, Any] = {}
    if verification_status:
        query["verification_status"] = verification_status
    total = await col.count_documents(query)
    items = (
        await col.find(query)
        .sort("timestamp", -1)
        .skip((page - 1) * page_size)
        .limit(page_size)
        .to_list(length=page_size)
    )
    for it in items:
        it.pop("_id", None)
    return {"items": items, "total": total, "page": page, "page_size": page_size}


@router.patch("/feedback/{feedback_id}/verify", summary="Approve or reject officer feedback for training")
async def verify_officer_feedback(
    feedback_id: str,
    body: VerifyFeedbackBody,
    current_admin: Dict[str, Any] = Depends(require_role("admin")),
    svc: SelfLearningService = Depends(get_self_learning_service),
    audit: AuditService = Depends(get_audit_service),
) -> Dict[str, Any]:
    updated = await svc.verify_feedback(
        feedback_id=feedback_id,
        decision=body.decision,
        reviewer_id=str(current_admin.get("id") or current_admin.get("email") or "admin"),
        reviewer_notes=body.notes,
    )
    await audit.record(
        actor_id=str(current_admin.get("id") or "admin"),
        actor_role="admin",
        actor_email=current_admin.get("email"),
        action="AI_FEEDBACK_VERIFIED",
        target_type="officer_ai_feedback",
        target_id=feedback_id,
        details={"decision": body.decision},
    )
    return updated


@router.get("/active-learning", summary="Get prioritized active-learning review queue (Admin/Officer)")
async def get_active_learning_queue(
    limit: int = Query(25, ge=1, le=100),
    current_user: Dict[str, Any] = Depends(require_role("admin", "officer")),
    svc: SelfLearningService = Depends(get_self_learning_service),
) -> Dict[str, Any]:
    items = await svc.get_active_learning_queue(limit=limit)
    return {"items": items, "total": len(items)}


@router.get("/models", summary="List AI model registry entries & deployment status (Admin only)")
async def list_model_registry(
    current_admin: Dict[str, Any] = Depends(require_role("admin")),
    svc: SelfLearningService = Depends(get_self_learning_service),
) -> Dict[str, Any]:
    await svc.ensure_registry_seeded()
    items = (
        await svc.db["ai_model_registry"]
        .find({})
        .sort("created_at", -1)
        .to_list(length=100)
    )
    for it in items:
        it.pop("_id", None)
    return {"items": items, "total": len(items)}


@router.get("/jobs", summary="List controlled retraining jobs (Admin only)")
async def list_training_jobs(
    current_admin: Dict[str, Any] = Depends(require_role("admin")),
    svc: SelfLearningService = Depends(get_self_learning_service),
) -> Dict[str, Any]:
    items = (
        await svc.db["ai_training_jobs"]
        .find({})
        .sort("created_at", -1)
        .to_list(length=50)
    )
    for it in items:
        it.pop("_id", None)
    return {"items": items, "total": len(items)}


@router.post("/retrain", status_code=status.HTTP_202_ACCEPTED, summary="Trigger controlled background retraining job")
async def trigger_retraining(
    body: RetrainTriggerBody,
    background_tasks: BackgroundTasks,
    current_admin: Dict[str, Any] = Depends(require_role("admin")),
    svc: SelfLearningService = Depends(get_self_learning_service),
    audit: AuditService = Depends(get_audit_service),
) -> Dict[str, Any]:
    actor_id = str(current_admin.get("id") or current_admin.get("email") or "admin")
    result = await svc.run_controlled_retrain_job(triggered_by=actor_id, force=body.force)
    await audit.record(
        actor_id=actor_id,
        actor_role="admin",
        actor_email=current_admin.get("email"),
        action="AI_RETRAIN_TRIGGERED",
        target_type="ai_training_job",
        target_id=result["job_id"],
        details={"status": result["status"], "force": body.force},
    )
    return result


@router.post("/models/{model_version}/promote", summary="Promote candidate model after passing gates")
async def promote_candidate_model(
    model_version: str,
    body: PromoteModelBody,
    current_admin: Dict[str, Any] = Depends(require_role("admin")),
    svc: SelfLearningService = Depends(get_self_learning_service),
    audit: AuditService = Depends(get_audit_service),
) -> Dict[str, Any]:
    actor_id = str(current_admin.get("id") or current_admin.get("email") or "admin")
    res = await svc.promote_model(model_version=model_version, actor_id=actor_id, reason=body.reason)
    await audit.record(
        actor_id=actor_id,
        actor_role="admin",
        actor_email=current_admin.get("email"),
        action="AI_MODEL_PROMOTED",
        target_type="ai_model",
        target_id=model_version,
        details={"reason": body.reason},
    )
    return res


@router.post("/models/rollback", summary="One-step rollback to previous production model")
async def rollback_production_model(
    body: RollbackModelBody,
    current_admin: Dict[str, Any] = Depends(require_role("admin")),
    svc: SelfLearningService = Depends(get_self_learning_service),
    audit: AuditService = Depends(get_audit_service),
) -> Dict[str, Any]:
    actor_id = str(current_admin.get("id") or current_admin.get("email") or "admin")
    res = await svc.rollback_model(actor_id=actor_id, reason=body.reason)
    await audit.record(
        actor_id=actor_id,
        actor_role="admin",
        actor_email=current_admin.get("email"),
        action="AI_MODEL_ROLLBACK",
        target_type="ai_model",
        target_id=res["restored"]["model_version"],
        details={"rolled_back_from": res["rolled_back_from"], "reason": body.reason},
    )
    return res
