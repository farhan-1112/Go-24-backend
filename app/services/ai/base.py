from abc import ABC, abstractmethod
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

PROMPT_VERSION = "2026-11-18.v1"


class AISkippedError(RuntimeError):
    """Raised when AI inference should gracefully degrade to status='skipped' rather than failing."""

    def __init__(self, reason: str, model_version: str = "unavailable"):
        super().__init__(reason)
        self.reason = reason
        self.model_version = model_version


class VisionResult(BaseModel):
    category: Literal["pothole", "garbage", "other"]
    category_confidence: float = Field(..., ge=0.0, le=1.0)
    top_predictions: List[Dict[str, Any]] = Field(default_factory=list)
    severity: Literal["low", "medium", "high", "pending"] = "pending"
    likely_ai_generated: Optional[bool] = None
    ai_generated_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    scene_description: Optional[str] = None
    model_version: str
    prompt_version: str = PROMPT_VERSION
    dataset_hash: Optional[str] = None
    mismatch_threshold: Optional[float] = None
    is_simulated: bool = False
    is_pilot: bool = False
    fine_category: Optional[str] = None
    is_civic_issue: Optional[bool] = None
    relevance_reason: Optional[str] = None
    recommended_department: Optional[str] = None
    visual_quality: Optional[Dict[str, Any]] = None
    defect_presence_status: Optional[str] = None
    defect_presence_confidence: Optional[float] = None
    severity_confidence: Optional[float] = None
    severity_source: Optional[str] = None
    severity_evidence: Optional[Dict[str, Any]] = None
    uncertainty_status: Optional[str] = None


class AIProvider(ABC):
    """Abstract base class for civic photo vision analysis."""

    is_external: bool = False

    @abstractmethod
    async def analyse(self, image_bytes: bytes, claimed_category: str) -> VisionResult:
        """Analyzes resized photo bytes and returns validated VisionResult."""
        pass


class AIGeneratedDetector(ABC):
    """Abstract extension hook for future self-hosted synthetic-media classification."""

    @abstractmethod
    async def detect(self, image_bytes: bytes) -> Optional[Tuple[bool, float, str]]:
        """Returns (likely_ai_generated, confidence, detector_version) or None if unconfigured."""
        pass


class NoOpAIGeneratedDetector(AIGeneratedDetector):
    """Default local detector when no standalone synthetic-image ONNX classifier is active."""

    async def detect(self, image_bytes: bytes) -> Optional[Tuple[bool, float, str]]:
        return None
