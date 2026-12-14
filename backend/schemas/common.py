
from typing import Any

from pydantic import (
    BaseModel,
    Field
)


class RootResponse(BaseModel):

    project: str

    service: str

    version: str

    status: str

    documentation: str


class HealthResponse(BaseModel):

    status: str

    service: str

    version: str

    timestamp: str

    device: str

    gemini_configured: bool


class ErrorResponse(BaseModel):

    status: str = "error"

    error_type: str

    message: str


class APIResponse(BaseModel):

    status: str

    message: str | None = None

    data: Any = None

    limitations: list[str] = Field(
        default_factory=list
    )
