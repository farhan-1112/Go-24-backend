"""Configurable weights and thresholds for Go-24 Evidence Integrity System v2.0.0."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

INTEGRITY_ENGINE_VERSION = "2.0.0"

# Component weights MUST sum to 100.
INTEGRITY_WEIGHTS: Dict[str, int] = {
    "metadata_originality": 15,
    "gps_verification": 20,
    "duplicate_detection": 20,
    "manipulation_screening": 20,
    "quality_assessment": 10,
    "cryptographic_integrity": 15,
}

# Operational classifications (NOT a probability of authenticity!)
INTEGRITY_THRESHOLDS: List[Tuple[float, float, str]] = [
    (85.0, 100.0, "Strong evidence"),
    (65.0, 84.9999, "Acceptable evidence"),
    (40.0, 64.9999, "Needs manual verification"),
    (0.0, 39.9999, "High evidence risk"),
]


@dataclass
class IntegrityConfig:
    weights: Dict[str, int] = field(default_factory=lambda: dict(INTEGRITY_WEIGHTS))
    # GPS distance thresholds (metres)
    gps_strong_match_m: float = 50.0
    gps_moderate_diff_m: float = 200.0
    # Perceptual hash Hamming distance thresholds (64-bit pHash)
    phash_exact_max_dist: int = 2
    phash_near_dup_max_dist: int = 8
    phash_similar_max_dist: int = 12
    # Quality assessment thresholds
    min_short_edge_px: int = 400
    blur_severe_laplacian: float = 35.0
    blur_warn_laplacian: float = 85.0
    dark_brightness_mean: float = 42.0
    overexposed_brightness_mean: float = 220.0
    low_contrast_std: float = 22.0
    # Manipulation screening heuristic thresholds (never auto-reject alone!)
    ela_block_ratio_warn: float = 3.6
    ela_mean_high: float = 14.0
    noise_ratio_warn: float = 3.8
    copy_move_min_matches: int = 14
    # Editing software indicators
    editing_software_keywords: Tuple[str, ...] = (
        "photoshop",
        "gimp",
        "canva",
        "snapseed",
        "lightroom",
        "vsco",
        "pixlr",
        "facetune",
        "picsart",
        "meitu",
        "paint",
        "remini",
    )


assert sum(INTEGRITY_WEIGHTS.values()) == 100, "INTEGRITY_WEIGHTS must sum to 100"
