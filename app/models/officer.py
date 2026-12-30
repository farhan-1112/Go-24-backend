from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from app.models.common import BaseResponseModel, BaseStrictModel
from app.models.complaint import MessageEntry, StatusHistoryEntry


class OfficerComplaintSummaryItem(BaseModel):
    tracking_id: str
    category: str
    department_code: str
    locality: Optional[str] = None
    pincode: Optional[str] = None
    status: str
    severity: str = "pending"
    severity_rank: int = 0
    category_mismatch: bool = False
    upvotes: int = 0
    ai_status: Optional[str] = None
    trust_score: Optional[int] = None
    trust_band: Optional[str] = None
    flags: List[str] = Field(default_factory=list)
    public_photo_url: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class OfficerComplaintListResponse(BaseResponseModel):
    items: List[OfficerComplaintSummaryItem]
    page: int
    page_size: int
    total: int


class OfficerCitizenInfo(BaseModel):
    name: str
    language: str = "en"


class OfficerEvidenceDetail(BaseModel):
    public_url: Optional[str] = None
    trust_score: Optional[int] = None
    trust_band: Optional[str] = None
    flags: List[str] = Field(default_factory=list)
    breakdown: Dict[str, int] = Field(default_factory=dict)
    checks: Dict[str, Any] = Field(default_factory=dict)
    policy: Optional[Dict[str, Any]] = None
    capture_method: Optional[str] = None
    received_at: Optional[datetime] = None
    exif: Optional[Dict[str, Any]] = None
    gps_distance_m: Optional[float] = None
    browser_distance_m: Optional[float] = None
    sha256: Optional[str] = None
    integrity_report: Optional[Dict[str, Any]] = None
    manual_review: Optional[Dict[str, Any]] = None


class OfficerComplaintDetailResponse(BaseResponseModel):
    tracking_id: str
    category: str
    department_code: str
    description: str
    location: Dict[str, Any]
    locality: Optional[str] = None
    pincode: Optional[str] = None
    status: str
    severity: str = "pending"
    severity_rank: int = 0
    category_mismatch: bool = False
    upvotes: int = 0
    possible_duplicate_of: Optional[str] = None
    master_complaint_id: Optional[str] = None
    ai: Optional[Dict[str, Any]] = None
    ai_feedback: Optional[Dict[str, Any]] = None
    citizen: OfficerCitizenInfo
    evidence: Optional[OfficerEvidenceDetail] = None
    after_photo_url: Optional[str] = None
    status_history: List[StatusHistoryEntry] = Field(default_factory=list)
    messages: List[MessageEntry] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class OfficerStatusUpdateRequest(BaseStrictModel):
    from_status: Optional[str] = Field(
        default=None,
        description="Current status expected by the officer for optimistic concurrency control",
    )
    to_status: Literal[
        "under_review",
        "in_progress",
        "resolved",
        "reopened",
        "closed",
        "rejected",
        "forwarded",
    ] = Field(
        ...,
        description="Target status",
    )
    note: Optional[str] = Field(
        default="",
        max_length=500,
        description="Officer explanation (mandatory when rejecting a complaint)",
    )
    agency_name: Optional[str] = Field(
        default=None,
        max_length=100,
        description="Target external agency name (mandatory when forwarding a complaint)",
    )


class OfficerMessageCreateRequest(BaseStrictModel):
    text: str = Field(..., min_length=1, max_length=1000, description="Message text sent to citizen")


class OfficerAfterPhotoResponse(BaseResponseModel):
    after_photo_url: str
    tracking_id: str


class OfficerAIFeedbackRequest(BaseStrictModel):
    """Officer verification payload for AI triage predictions (backward-compatible)."""

    is_correct: bool
    feedback_type: Optional[Literal["correct", "partially_correct", "incorrect"]] = None
    corrected_category: Optional[
        Literal[
            "pothole",
            "road_crack",
            "broken_road",
            "garbage",
            "water_leakage",
            "other_civic",
            "not_valid_civic",
            "other",
        ]
    ] = None
    corrected_severity: Optional[
        Literal["low", "medium", "high", "small", "large", "severe", "cannot_determine"]
    ] = None
    officer_notes: Optional[str] = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def require_corrected_category_when_incorrect(self) -> "OfficerAIFeedbackRequest":
        if self.feedback_type is None:
            self.feedback_type = "correct" if self.is_correct else "incorrect"
        if not self.is_correct and self.corrected_category is None:
            raise ValueError("corrected_category is required when is_correct is false")
        return self


class OfficerEvidenceReviewRequest(BaseStrictModel):
    decision: Literal["verified_acceptable", "needs_additional_evidence", "flagged_suspicious"]
    note: str = Field(..., min_length=3, max_length=500)


class OfficerAIFeedbackResponse(BaseResponseModel):
    tracking_id: str
    feedback_id: Optional[str] = None
    is_correct: bool
    feedback_type: Optional[str] = None
    corrected_category: str
    corrected_severity: Optional[str] = None
    officer_notes: Optional[str] = None
    verification_status: Optional[str] = None
    training_status: Optional[str] = None
    predicted_category: Optional[str] = None
    predicted_confidence: Optional[float] = None
    model_version: Optional[str] = None
    dataset_hash: Optional[str] = None
    evidence_public_key: Optional[str] = None
    updated_at: datetime
