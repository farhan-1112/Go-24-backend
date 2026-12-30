from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ComplaintCreateForm(BaseModel):
    category: Literal["pothole", "garbage"]
    description: Optional[str] = Field(default="", max_length=500)
    lat: float
    lng: float
    locality: Optional[str] = Field(default=None, max_length=150)
    pincode: Optional[str] = Field(default=None, pattern=r"^\d{6}$")
    browser_lat: Optional[float] = None
    browser_lng: Optional[float] = None
    browser_accuracy: Optional[float] = None
    capture_method: Literal["native_camera", "gallery_or_unknown", "web_camera"] = "native_camera"
    capture_session_id: Optional[str] = Field(default=None, max_length=128)
    possible_duplicate_of: Optional[str] = None

    @field_validator("lat")
    @classmethod
    def validate_lat(cls, v: float) -> float:
        if not (-90.0 <= v <= 90.0):
            raise ValueError("Latitude must be between -90 and 90")
        return v

    @field_validator("lng")
    @classmethod
    def validate_lng(cls, v: float) -> float:
        if not (-180.0 <= v <= 180.0):
            raise ValueError("Longitude must be between -180 and 180")
        return v


class CaptureSessionCreateRequest(BaseModel):
    pin_lat: float = Field(..., ge=-90.0, le=90.0)
    pin_lng: float = Field(..., ge=-180.0, le=180.0)


class CaptureSessionResponse(BaseModel):
    session_id: str
    expires_at: datetime
    max_age_seconds: int


class ComplaintCreateResponse(BaseModel):
    tracking_id: str
    status: str = "submitted"
    department: str
    trust_band: str
    created_at: datetime


class ComplaintListItem(BaseModel):
    tracking_id: str
    category: str
    department_code: str
    locality: Optional[str] = None
    pincode: Optional[str] = None
    status: str
    has_unread_update: bool = False
    created_at: datetime
    updated_at: Optional[datetime] = None


class ComplaintListResponse(BaseModel):
    items: List[ComplaintListItem]
    page: int
    page_size: int
    total: int


class StatusHistoryEntry(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    from_status: Optional[str] = Field(default=None, alias="from")
    to_status: str = Field(alias="to")
    by: str
    role: str
    note: Optional[str] = ""
    at: datetime


class MessageEntry(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    from_role: str
    from_user: str = Field(alias="from")
    text: str
    at: datetime


class FeedbackCreateRequest(BaseModel):
    rating: int = Field(..., ge=1, le=5)
    comment: Optional[str] = Field(default="", max_length=500)


class FeedbackResponse(BaseModel):
    tracking_id: str
    status: str = "closed"
    feedback: Dict[str, Any]


class ReopenCreateRequest(BaseModel):
    reason: str = Field(..., min_length=10, max_length=500)


class ReopenResponse(BaseModel):
    tracking_id: str
    status: str = "reopened"
    note: str


class NearbyComplaintItem(BaseModel):
    opaque_id: str
    category: str
    status: str
    distance_bucket: Literal["under_25m", "25m_to_50m"]
    upvotes: int = 0
    public_photo_url: Optional[str] = None
    created_at: datetime


class NearbyComplaintsResponse(BaseModel):
    items: List[NearbyComplaintItem]
    count: int


class UpvoteResponse(BaseModel):
    opaque_id: str
    upvotes: int
    message: str = "Upvote recorded successfully"


class ComplaintDetailResponse(BaseModel):
    tracking_id: str
    category: str
    department_code: str
    description: str
    location: Dict[str, Any]  # GeoJSON Point
    locality: Optional[str] = None
    pincode: Optional[str] = None
    status: str
    public_photo_url: str
    status_history: List[StatusHistoryEntry] = Field(default_factory=list)
    messages: List[MessageEntry] = Field(default_factory=list)
    after_photo_url: Optional[str] = None
    feedback: Optional[Dict[str, Any]] = None
    has_unread_update: bool = False
    created_at: datetime
    updated_at: datetime
