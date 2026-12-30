"""Component 3: Duplicate Evidence Detection (SHA-256 Exact + pHash Perceptual, weight 20%).

Never exposes another citizen's personal information — only a non-PII tracking/evidence reference.
A perceptual match flags potentially reused evidence for review; it does NOT automatically
prove two complaints refer to the exact same physical incident.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import imagehash

from app.services.evidence_integrity.config import IntegrityConfig


def verify_duplicate_evidence(
    *,
    sha256: str,
    phash_hex: Optional[str],
    exact_match_ref: Optional[str] = None,
    candidate_phashes: Optional[Iterable[Dict[str, Any]]] = None,
    config: Optional[IntegrityConfig] = None,
) -> Dict[str, Any]:
    """Evaluates exact SHA-256 and perceptual pHash reuse against indexed evidence records."""
    cfg = config or IntegrityConfig()

    if exact_match_ref:
        return {
            "status": "SUSPICIOUS",
            "score": 10.0,
            "exact_duplicate": True,
            "perceptual_duplicate": True,
            "matched_evidence_id": exact_match_ref,
            "similarity_score": 1.0,
            "hash_distance": 0,
            "duplicate_risk_level": "high",
            "explanation": (
                f"Byte-identical file (SHA-256 match) already exists under reference {exact_match_ref}. "
                "Officer review recommended."
            ),
        }

    if not phash_hex:
        return {
            "status": "NOT AVAILABLE",
            "score": None,
            "exact_duplicate": False,
            "perceptual_duplicate": False,
            "matched_evidence_id": None,
            "similarity_score": None,
            "hash_distance": None,
            "duplicate_risk_level": "unknown",
            "explanation": "Perceptual hash unavailable for this evidence.",
        }

    best_dist: Optional[int] = None
    best_ref: Optional[str] = None
    try:
        cur_hash = imagehash.hex_to_hash(phash_hex)
    except Exception:
        return {
            "status": "NOT AVAILABLE",
            "score": None,
            "exact_duplicate": False,
            "perceptual_duplicate": False,
            "matched_evidence_id": None,
            "similarity_score": None,
            "hash_distance": None,
            "duplicate_risk_level": "unknown",
            "explanation": "Could not decode perceptual hash for comparison.",
        }

    for cand in candidate_phashes or []:
        c_hex = cand.get("phash")
        if not c_hex:
            continue
        try:
            dist = int(cur_hash - imagehash.hex_to_hash(c_hex))
        except Exception:
            continue
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_ref = cand.get("tracking_id") or cand.get("evidence_id")

    if best_dist is None:
        return {
            "status": "PASS",
            "score": 100.0,
            "exact_duplicate": False,
            "perceptual_duplicate": False,
            "matched_evidence_id": None,
            "similarity_score": 0.0,
            "hash_distance": None,
            "duplicate_risk_level": "none",
            "explanation": "No exact or perceptual duplicate found in indexed evidence records.",
        }

    similarity = round(max(0.0, min(1.0, 1.0 - (best_dist / 64.0))), 4)

    if best_dist <= cfg.phash_exact_max_dist:
        return {
            "status": "SUSPICIOUS",
            "score": 20.0,
            "exact_duplicate": False,
            "perceptual_duplicate": True,
            "matched_evidence_id": best_ref,
            "similarity_score": similarity,
            "hash_distance": best_dist,
            "duplicate_risk_level": "high",
            "explanation": (
                f"Very close perceptual match (Hamming distance {best_dist}) to {best_ref or 'prior evidence'} "
                "(likely resized/recompressed copy). Does not prove same physical incident; review advised."
            ),
        }
    if best_dist <= cfg.phash_near_dup_max_dist:
        return {
            "status": "WARNING",
            "score": 45.0,
            "exact_duplicate": False,
            "perceptual_duplicate": True,
            "matched_evidence_id": best_ref,
            "similarity_score": similarity,
            "hash_distance": best_dist,
            "duplicate_risk_level": "medium",
            "explanation": (
                f"Near-duplicate perceptual match (Hamming distance {best_dist}) with {best_ref or 'prior evidence'}. "
                "May be a re-encoded photo or similar angle; officer verification recommended."
            ),
        }
    if best_dist <= cfg.phash_similar_max_dist:
        return {
            "status": "PASS",
            "score": 80.0,
            "exact_duplicate": False,
            "perceptual_duplicate": False,
            "matched_evidence_id": best_ref,
            "similarity_score": similarity,
            "hash_distance": best_dist,
            "duplicate_risk_level": "low",
            "explanation": (
                f"Mild visual similarity (Hamming distance {best_dist}) to {best_ref or 'prior evidence'}; "
                "below duplicate threshold."
            ),
        }

    return {
        "status": "PASS",
        "score": 100.0,
        "exact_duplicate": False,
        "perceptual_duplicate": False,
        "matched_evidence_id": None,
        "similarity_score": similarity,
        "hash_distance": best_dist,
        "duplicate_risk_level": "none",
        "explanation": f"No duplicate detected (nearest Hamming distance: {best_dist}).",
    }
