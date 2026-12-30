from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ExifMetadata(BaseModel):
    captured_at: Optional[datetime] = None
    gps: Optional[List[float]] = None  # [lat, lng]
    make: Optional[str] = None
    model: Optional[str] = None
    software: Optional[str] = None
    offset_source: Optional[str] = None  # "offset_tag" | "ist_default" | "none"


class EvidencePolicyMeta(BaseModel):
    accepted: bool = True
    capture_path: str = "camera_original"
    rules_version: str = "1.0.0"
    checks: Dict[str, str] = Field(default_factory=dict)
    signals: List[str] = Field(default_factory=list)
    gps_distance_m: Optional[float] = None
    browser_distance_m: Optional[float] = None
    capture_session_id: Optional[str] = None


class BrowserLocation(BaseModel):
    lat: Optional[float] = None
    lng: Optional[float] = None
    accuracy_m: Optional[float] = None


class TrustScoreResult(BaseModel):
    score: int = Field(ge=0, le=100)
    band: Literal["high", "medium", "low"]
    flags: List[str] = Field(default_factory=list)
    breakdown: Dict[str, int] = Field(default_factory=dict)


class AIEvidenceBlock(BaseModel):
    status: Literal["completed", "failed", "skipped", "pending"]
    model_version: str
    prompt_version: str
    checked_at: datetime
    category: Optional[str] = None
    category_confidence: Optional[float] = None
    top_predictions: List[Dict[str, float | str]] = Field(default_factory=list)
    severity: Optional[Literal["low", "medium", "high", "pending"]] = None
    likely_ai_generated: Optional[bool] = None
    ai_generated_confidence: Optional[float] = None
    scene_description: Optional[str] = None
    dataset_hash: Optional[str] = None
    is_simulated: bool = False
    is_pilot: bool = False
    error: Optional[str] = None


class EvidenceItem(BaseModel):
    key_original: str
    key_public: str
    sha256: str
    phash: str
    mime: str
    size_bytes: int
    capture_method: Literal["native_camera", "gallery_or_unknown", "web_camera"] = "native_camera"
    exif: ExifMetadata = Field(default_factory=ExifMetadata)
    browser_location: Optional[BrowserLocation] = None
    trust: TrustScoreResult
    policy: Optional[EvidencePolicyMeta] = None
    integrity_report: Optional[Dict[str, Any]] = None
    manual_review: Optional[Dict[str, Any]] = None
    received_at: Optional[datetime] = None
    ai: Optional[AIEvidenceBlock] = None
