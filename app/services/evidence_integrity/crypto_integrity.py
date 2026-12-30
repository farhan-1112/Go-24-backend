"""Component 6: Cryptographic SHA-256 File Integrity Verification (weight 15%).

Hashes raw uploaded bytes BEFORE any compression/resizing, and verifies stored private
original files on retrieval to detect tampering or corruption.
"""

from __future__ import annotations

import hashlib
import hmac
from datetime import datetime, timezone
from typing import Any, Dict, Optional


def compute_sha256(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()


def build_initial_crypto_status(original_sha256: str) -> Dict[str, Any]:
    return {
        "status": "VERIFIED",
        "score": 100.0,
        "hash_algorithm": "SHA-256",
        "sha256_hash": original_sha256,
        "original_hash": original_sha256,
        "calculated_hash": original_sha256,
        "integrity_verified": True,
        "integrity_status": "recorded_at_upload",
        "verification_timestamp": datetime.now(timezone.utc).isoformat(),
        "explanation": (
            "Original file SHA-256 hash recorded before any image transformation. "
            "Note: an editable DB hash alone cannot defeat an attacker who controls both DB and storage; "
            "use immutable storage and audit logs in production."
        ),
    }


def verify_stored_bytes_sha256(
    *,
    original_hash: Optional[str],
    retrieved_bytes: Optional[bytes],
    error: Optional[str] = None,
) -> Dict[str, Any]:
    """Recomputes SHA-256 on retrieved original bytes and compares in constant time."""
    now_iso = datetime.now(timezone.utc).isoformat()
    if not original_hash:
        return {
            "status": "NOT AVAILABLE",
            "score": None,
            "hash_algorithm": "SHA-256",
            "sha256_hash": None,
            "original_hash": None,
            "calculated_hash": None,
            "integrity_verified": None,
            "integrity_status": "missing_original_hash",
            "verification_timestamp": now_iso,
            "explanation": "No original SHA-256 hash was stored for this legacy evidence record.",
        }

    if error or retrieved_bytes is None:
        return {
            "status": "FAILED",
            "score": 0.0,
            "hash_algorithm": "SHA-256",
            "sha256_hash": original_hash,
            "original_hash": original_hash,
            "calculated_hash": None,
            "integrity_verified": False,
            "integrity_status": "original_file_unavailable",
            "verification_timestamp": now_iso,
            "explanation": f"Original stored file could not be retrieved for hash verification ({error or 'missing'}).",
        }

    calculated = compute_sha256(retrieved_bytes)
    matched = hmac.compare_digest(original_hash.lower(), calculated.lower())
    if matched:
        return {
            "status": "VERIFIED",
            "score": 100.0,
            "hash_algorithm": "SHA-256",
            "sha256_hash": original_hash,
            "original_hash": original_hash,
            "calculated_hash": calculated,
            "integrity_verified": True,
            "integrity_status": "verified_unchanged",
            "verification_timestamp": now_iso,
            "explanation": "Retrieved original bytes match the SHA-256 hash recorded at upload (unchanged).",
        }

    return {
        "status": "FAILED",
        "score": 0.0,
        "hash_algorithm": "SHA-256",
        "sha256_hash": original_hash,
        "original_hash": original_hash,
        "calculated_hash": calculated,
        "integrity_verified": False,
        "integrity_status": "hash_mismatch_critical",
        "verification_timestamp": now_iso,
        "explanation": (
            "CRITICAL INTEGRITY WARNING: Stored original bytes do NOT match the upload SHA-256 hash! "
            "Do not rely on this evidence until investigated."
        ),
    }
