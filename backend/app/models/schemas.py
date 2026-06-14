from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from bson import ObjectId
from pydantic import BaseModel, EmailStr, Field


class PyObjectId(ObjectId):
    @classmethod
    def __get_pydantic_core_schema__(cls, source_type: Any, handler: Any) -> Any:  # pragma: no cover
        # Let pydantic treat ObjectId as a string in OpenAPI.
        return handler(str)


class Detection(BaseModel):
    label: str
    status: str | None = None
    # Unity CoordinateConverter: [x1,y1,x2,y2] in 640px space when using YOLO; normalized 0..1 for LLM fallback
    box_2d: list[float] = Field(min_length=4, max_length=4)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    scenario: Literal["1", "2", "3", "4"] | None = None
    message: str | None = None
    severity: str | None = None
    instruction: str | None = None
    pictogram_type: str | None = None


class AnalyzeResponse(BaseModel):
    inspection_id: str
    total_anomalies: int
    detections: list[Detection]
    status: str = "pending"


class DetectResponse(BaseModel):
    count: int
    detections: list[Detection]
    model: Literal["yolo", "llm"]


class StartInspectionRequest(BaseModel):
    zone: str = Field(min_length=1, max_length=64)
    agent_id: str = Field(min_length=1, max_length=128)


class StartInspectionResponse(BaseModel):
    inspection_id: str


class InspectionCreate(BaseModel):
    agent_id: str
    zone: str
    image_base64: str


InspectionStatus = Literal[
    "pending",
    "in_progress",
    "confirmed",
    "rejected",
    "corrected",
    "to_review",
    "completed",
]


class InspectionInDB(BaseModel):
    id: str = Field(alias="_id")
    agent_id: str
    zone: str
    timestamp: datetime
    image_base64: str | None = None
    detections: list[Detection] = Field(default_factory=list)
    status: InspectionStatus = "pending"


class InspectionPublic(BaseModel):
    id: str = Field(alias="_id")
    agent_id: str
    zone: str
    timestamp: datetime
    detections: list[Detection]
    status: InspectionStatus = "pending"


class ValidateInspectionRequest(BaseModel):
    inspection_id: str
    status: Literal["confirmed", "rejected", "corrected", "to_review", "completed"]


class SignupRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6, max_length=128)
    zone: str = Field(min_length=1, max_length=64)
    name: str | None = Field(default=None, max_length=120)


class SigninRequest(BaseModel):
    email: EmailStr
    password: str


class AuthResponse(BaseModel):
    user_id: str
    token: str
    message: str | None = None


class MeResponse(BaseModel):
    user_id: str
    email: EmailStr
    zone: str | None = None
    name: str | None = None
    provider: str | None = None
    is_approved: bool
    role: Literal["user", "admin"] = "user"


class UserPublic(BaseModel):
    user_id: str
    email: EmailStr
    name: str | None = None
    zone: str | None = None
    provider: str | None = None
    is_approved: bool
    role: Literal["user", "admin"] = "user"
    created_at: datetime | None = None
    updated_at: datetime | None = None
