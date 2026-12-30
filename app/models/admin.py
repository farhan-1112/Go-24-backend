from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class OfficerListItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    email: EmailStr
    department_id: str
    role: str
    status: str
    created_at: Optional[datetime] = None


class CreateOfficerAdminRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=2, max_length=100)
    email: EmailStr
    department_id: str = Field(..., min_length=2, max_length=30)


class UpdateOfficerStatusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str = Field(..., pattern="^(active|disabled)$")


class UpdateOfficerDeptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    department_id: str = Field(..., min_length=2, max_length=30)


class DepartmentResponse(BaseModel):
    code: str
    name: str
    categories: List[str]
    email: EmailStr
    active: bool
    service_area: str = "mysuru"


class UpdateDepartmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = Field(None, min_length=2, max_length=120)
    email: Optional[EmailStr] = None
    active: Optional[bool] = None


class ReassignComplaintRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    new_department_code: str = Field(..., min_length=2, max_length=30)
    note: str = Field(..., min_length=5, max_length=500)


class ForwardComplaintRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agency_name: str = Field(..., min_length=2, max_length=100)
    note: str = Field(..., min_length=5, max_length=500)


class AuditLogItem(BaseModel):
    id: str
    actor_id: str
    actor_role: str
    actor_email: Optional[str] = None
    action: str
    target_type: str
    target_id: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)
    ip_address: Optional[str] = None
    created_at: datetime


class AdminStatsResponse(BaseModel):
    total_complaints: int
    unassigned_complaints: int
    status_counts: Dict[str, int]
    department_counts: Dict[str, int]
    active_officers: int
    avg_resolution_hours: float
    avg_first_action_hours: float
