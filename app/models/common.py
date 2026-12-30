from typing import Any, Dict

from pydantic import BaseModel, ConfigDict


class BaseStrictModel(BaseModel):
    """Base model that forbids unrecognised fields on request payloads."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class BaseResponseModel(BaseModel):
    """Base response model allowing arbitrary types and ORM attribute access."""

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)


class StandardError(BaseModel):
    code: str
    message: str
    details: Dict[str, Any] = {}


class ErrorResponse(BaseModel):
    error: StandardError
