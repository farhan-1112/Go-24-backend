"""Go-24 Modular Evidence Integrity Verification System (v2.0.0)."""

from app.services.evidence_integrity.config import (
    INTEGRITY_ENGINE_VERSION,
    INTEGRITY_THRESHOLDS,
    INTEGRITY_WEIGHTS,
    IntegrityConfig,
)
from app.services.evidence_integrity.crypto_integrity import (
    build_initial_crypto_status,
    compute_sha256,
    verify_stored_bytes_sha256,
)
from app.services.evidence_integrity.duplicate_verifier import verify_duplicate_evidence
from app.services.evidence_integrity.gps_verifier import verify_gps_location
from app.services.evidence_integrity.manipulation_screener import screen_manipulation
from app.services.evidence_integrity.metadata_verifier import verify_metadata_originality
from app.services.evidence_integrity.quality_assessor import assess_image_quality
from app.services.evidence_integrity.scoring_engine import (
    calculate_evidence_integrity_score,
    classify_integrity_score,
)

__all__ = [
    "INTEGRITY_ENGINE_VERSION",
    "INTEGRITY_THRESHOLDS",
    "INTEGRITY_WEIGHTS",
    "IntegrityConfig",
    "assess_image_quality",
    "build_initial_crypto_status",
    "calculate_evidence_integrity_score",
    "classify_integrity_score",
    "compute_sha256",
    "screen_manipulation",
    "verify_duplicate_evidence",
    "verify_gps_location",
    "verify_metadata_originality",
    "verify_stored_bytes_sha256",
]
