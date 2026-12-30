from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, EmailStr, Field


class ConsentRecord(BaseModel):
    accepted: bool
    at: datetime
    policy_version: str


class CitizenInDB(BaseModel):
    id: Optional[str] = Field(default=None, alias="_id")
    full_name: str
    email: str
    password_hash: str
    gender: Optional[str] = None
    address: str
    pincode: str
    city: str = "Mysuru"
    language: Literal["en", "kn"] = "en"
    email_verified: bool = False
    consent: ConsentRecord
    status: Literal["active", "disabled"] = "active"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class OfficerInDB(BaseModel):
    id: Optional[str] = Field(default=None, alias="_id")
    name: str
    email: str
    password_hash: str
    department_id: str
    role: Literal["officer", "admin"] = "officer"
    status: Literal["active", "disabled"] = "active"
    created_by: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class UserProfileResponse(BaseModel):
    id: str
    name: str
    email: EmailStr
    role: str
    department_id: Optional[str] = None
    language: Optional[str] = None
    status: str
