import logging
from typing import Any, Optional

import pymongo
from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo.errors import OperationFailure

logger = logging.getLogger("go24.indexes")


async def _create_index_safe(collection: Any, keys: Any, **kwargs: Any) -> None:
    """Creates an index, logging and continuing if an incompatible legacy index exists."""
    try:
        await collection.create_index(keys, **kwargs)
    except OperationFailure as exc:
        if getattr(exc, "code", None) in (85, 86):
            logger.warning(
                "Skipping incompatible existing index on %s for %s: %s",
                getattr(collection, "name", "collection"),
                keys,
                exc,
            )
            return
        raise


async def create_auth_indexes(auth_db: AsyncIOMotorDatabase) -> None:
    """Creates required indexes for the go24_auth database idempotently."""
    logger.info("Initializing indexes for auth database...")

    # citizens: unique email
    await auth_db.citizens.create_index("email", unique=True)

    # officers: unique email, department index
    await auth_db.officers.create_index("email", unique=True)
    await auth_db.officers.create_index("department_id")

    # otp_requests: compound (email, purpose), TTL on expires_at
    await auth_db.otp_requests.create_index(
        [("email", pymongo.ASCENDING), ("purpose", pymongo.ASCENDING)]
    )
    await auth_db.otp_requests.create_index("expires_at", expireAfterSeconds=0)

    # login_attempts: unique key, TTL on updated_at (24h = 86400s)
    await auth_db.login_attempts.create_index("key", unique=True)
    await auth_db.login_attempts.create_index("updated_at", expireAfterSeconds=86400)

    # refresh_tokens: token_hash, user_id, family_id, TTL on expires_at
    await auth_db.refresh_tokens.create_index("token_hash", unique=True)
    await auth_db.refresh_tokens.create_index("user_id")
    await auth_db.refresh_tokens.create_index("family_id")
    await auth_db.refresh_tokens.create_index("expires_at", expireAfterSeconds=0)

    # email_verifications: token_hash, TTL on expires_at
    await auth_db.email_verifications.create_index("token_hash", unique=True)
    await auth_db.email_verifications.create_index("expires_at", expireAfterSeconds=0)

    # audit_logs: created_at, actor_id, action, target_id
    await auth_db.audit_logs.create_index([("created_at", pymongo.DESCENDING)])
    await auth_db.audit_logs.create_index(
        [("actor_id", pymongo.ASCENDING), ("created_at", pymongo.DESCENDING)]
    )
    await auth_db.audit_logs.create_index(
        [("action", pymongo.ASCENDING), ("created_at", pymongo.DESCENDING)]
    )
    await auth_db.audit_logs.create_index(
        [("target_id", pymongo.ASCENDING), ("created_at", pymongo.DESCENDING)]
    )

    logger.info("Auth database indexes initialized successfully.")


async def create_complaints_indexes(complaints_db: Optional[AsyncIOMotorDatabase]) -> None:
    """Creates indexes for collections in go24_complaints idempotently."""
    if complaints_db is None:
        return
    logger.info("Initializing indexes for complaints database...")

    # Metadata collections
    await complaints_db.departments.create_index("code", unique=True)
    await complaints_db.service_areas.create_index("code", unique=True)

    # Complaints collection indexes per PRD section 11.9
    await complaints_db.complaints.create_index("tracking_id", unique=True)
    await complaints_db.complaints.create_index(
        [("citizen_id", pymongo.ASCENDING), ("created_at", pymongo.DESCENDING)]
    )
    await complaints_db.complaints.create_index(
        [
            ("department_code", pymongo.ASCENDING),
            ("status", pymongo.ASCENDING),
            ("created_at", pymongo.DESCENDING),
        ]
    )
    await complaints_db.complaints.create_index(
        [
            ("department_code", pymongo.ASCENDING),
            ("severity", pymongo.ASCENDING),
            ("created_at", pymongo.DESCENDING),
        ]
    )
    await complaints_db.complaints.create_index(
        [
            ("department_code", pymongo.ASCENDING),
            ("severity_rank", pymongo.DESCENDING),
            ("created_at", pymongo.DESCENDING),
        ]
    )
    await complaints_db.complaints.create_index(
        [
            ("department_code", pymongo.ASCENDING),
            ("upvotes", pymongo.DESCENDING),
            ("created_at", pymongo.DESCENDING),
        ]
    )
    await complaints_db.complaints.create_index(
        [
            ("department_code", pymongo.ASCENDING),
            ("created_at", pymongo.DESCENDING),
        ]
    )
    await complaints_db.complaints.create_index(
        [
            ("department_code", pymongo.ASCENDING),
            ("evidence.trust_band", pymongo.ASCENDING),
            ("created_at", pymongo.DESCENDING),
        ]
    )
    await complaints_db.complaints.create_index(
        [
            ("department_code", pymongo.ASCENDING),
            ("evidence.trust.band", pymongo.ASCENDING),
            ("created_at", pymongo.DESCENDING),
        ]
    )
    await complaints_db.complaints.create_index(
        [
            ("department_code", pymongo.ASCENDING),
            ("evidence.0.trust.score", pymongo.DESCENDING),
            ("created_at", pymongo.DESCENDING),
        ]
    )
    await complaints_db.complaints.create_index(
        [
            ("department_code", pymongo.ASCENDING),
            ("tracking_id", pymongo.ASCENDING),
        ]
    )
    await complaints_db.complaints.create_index(
        [("pincode", pymongo.ASCENDING), ("created_at", pymongo.DESCENDING)]
    )
    await complaints_db.complaints.create_index([("location", "2dsphere")])
    await complaints_db.complaints.create_index("evidence.phash")
    await complaints_db.complaints.create_index("evidence.sha256")
    # AI feedback collection: one latest feedback record per officer per complaint, no citizen PII.
    await complaints_db.ai_feedback.create_index(
        [("tracking_id", pymongo.ASCENDING), ("officer_id", pymongo.ASCENDING)],
        unique=True,
    )
    await complaints_db.ai_feedback.create_index(
        [("privacy_policy_version", pymongo.ASCENDING), ("updated_at", pymongo.DESCENDING)]
    )

    # Self-learning officer_ai_feedback collection (append-only audit history & trust lifecycle)
    await _create_index_safe(complaints_db.officer_ai_feedback, "feedback_id", unique=True)
    await _create_index_safe(
        complaints_db.officer_ai_feedback,
        [("tracking_id", pymongo.ASCENDING), ("timestamp", pymongo.DESCENDING)],
    )
    await _create_index_safe(
        complaints_db.officer_ai_feedback,
        [("verification_status", pymongo.ASCENDING), ("training_status", pymongo.ASCENDING)],
    )
    await _create_index_safe(
        complaints_db.officer_ai_feedback,
        [("officer_id", pymongo.ASCENDING), ("timestamp", pymongo.DESCENDING)],
    )

    # AI Model Registry & controlled retraining job history
    await _create_index_safe(complaints_db.ai_model_registry, "model_version", unique=True)
    await _create_index_safe(complaints_db.ai_model_registry, "status")
    await _create_index_safe(complaints_db.ai_training_jobs, "job_id", unique=True)
    await _create_index_safe(
        complaints_db.ai_training_jobs,
        [("created_at", pymongo.DESCENDING)],
    )

    # Intelligent Duplicate Detection & Civic Issue Clustering collections
    await _create_index_safe(complaints_db.master_complaints, "master_complaint_id", unique=True)
    await _create_index_safe(complaints_db.master_complaints, [("representative_location", "2dsphere")])
    await _create_index_safe(
        complaints_db.master_complaints,
        [("primary_category", pymongo.ASCENDING), ("current_status", pymongo.ASCENDING)],
    )
    await _create_index_safe(complaints_db.duplicate_detection_results, "tracking_id", unique=True)
    await _create_index_safe(complaints_db.duplicate_detection_results, "review_status")
    await _create_index_safe(complaints_db.complaint_embeddings, "tracking_id", unique=True)
    await _create_index_safe(
        complaints_db.duplicate_review_history,
        [("created_at", pymongo.DESCENDING)],
    )

    # AI-Based Complaint Priority Scorer indexes (stored under priority_assessment to avoid colliding with legacy string `priority`)
    await _create_index_safe(complaints_db.complaints, [("priority_assessment.score", pymongo.DESCENDING)])
    await _create_index_safe(
        complaints_db.complaints,
        [("priority_assessment.level", pymongo.ASCENDING), ("priority_assessment.score", pymongo.DESCENDING)],
    )
    await _create_index_safe(complaints_db.priority_history, "history_id", unique=True)
    await _create_index_safe(
        complaints_db.priority_history,
        [("tracking_id", pymongo.ASCENDING), ("created_at", pymongo.DESCENDING)],
    )

    await _create_index_safe(
        complaints_db.complaints,
        [("citizen_id", pymongo.ASCENDING), ("idempotency_key", pymongo.ASCENDING)],
        unique=True,
        partialFilterExpression={"idempotency_key": {"$type": "string"}},
    )

    # Complaint upvotes collection indexes
    await complaints_db.complaint_upvotes.create_index(
        [("complaint_id", pymongo.ASCENDING), ("citizen_id", pymongo.ASCENDING)],
        unique=True,
    )
    await complaints_db.complaint_upvotes.create_index(
        [("citizen_id", pymongo.ASCENDING), ("created_at", pymongo.DESCENDING)]
    )

    # Places gazetteer collection indexes (OSM-derived Mysuru places & roads)
    await complaints_db.places.create_index("osm_key", unique=True)
    await complaints_db.places.create_index([("location", "2dsphere")])
    await complaints_db.places.create_index(
        [("tokens", pymongo.ASCENDING), ("priority_weight", pymongo.DESCENDING)]
    )
    await complaints_db.places.create_index(
        [("normalized_name", pymongo.ASCENDING), ("priority_weight", pymongo.DESCENDING)]
    )
    await complaints_db.places.create_index(
        [("type", pymongo.ASCENDING), ("priority_weight", pymongo.DESCENDING)]
    )
    await complaints_db.dataset_metadata.create_index("code", unique=True)

    # Media files collection indexes (MongoDB binary evidence storage)
    await complaints_db.media_files.create_index("key", unique=True)
    await complaints_db.media_files.create_index(
        [("area", pymongo.ASCENDING), ("created_at", pymongo.DESCENDING)]
    )

    # Evidence capture sessions (short-lived, single-use camera proof)
    await _create_index_safe(complaints_db.capture_sessions, "session_id", unique=True)
    await _create_index_safe(
        complaints_db.capture_sessions, "expires_at", expireAfterSeconds=0
    )
    await _create_index_safe(
        complaints_db.capture_sessions,
        [("citizen_id", pymongo.ASCENDING), ("created_at", pymongo.DESCENDING)],
    )

    # Zero-byte evidence rejection records (retention & abuse tracking)
    await _create_index_safe(
        complaints_db.evidence_rejections, "expires_at", expireAfterSeconds=0
    )
    await _create_index_safe(
        complaints_db.evidence_rejections,
        [("citizen_id", pymongo.ASCENDING), ("created_at", pymongo.DESCENDING)],
    )
    await _create_index_safe(
        complaints_db.evidence_rejections,
        [("citizen_id", pymongo.ASCENDING), ("sha256", pymongo.ASCENDING)],
    )

    logger.info("Complaints database indexes initialized successfully.")


async def init_indexes(
    auth_db: AsyncIOMotorDatabase, complaints_db: Optional[AsyncIOMotorDatabase] = None
) -> None:
    """Entrypoint called on application startup."""
    await create_auth_indexes(auth_db)
    if complaints_db is not None:
        await create_complaints_indexes(complaints_db)
