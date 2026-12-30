"""AI-Based Complaint Priority Scorer package for Go-24 (Mysuru MCC)."""

from app.services.priority.config import (
    ALGORITHM_VERSION,
    PRIORITY_THRESHOLDS,
    PRIORITY_WEIGHTS,
    PROXIMITY_BANDS_METERS,
)
from app.services.priority.scoring_engine import calculate_priority_score

__all__ = [
    "ALGORITHM_VERSION",
    "PRIORITY_THRESHOLDS",
    "PRIORITY_WEIGHTS",
    "PROXIMITY_BANDS_METERS",
    "calculate_priority_score",
]
