
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt
)


# ==================================================
# 1. Common Types
# ==================================================

CommentStatus = Literal[
    "pending",
    "processing",
    "completed",
    "failed",
    "skipped"
]


ReplyTone = Literal[
    "professional",
    "friendly",
    "concise"
]


# ==================================================
# 2. Webhook Comment Request
# ==================================================

class CommentReceiveRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )

    comment_id: str = Field(
        min_length=1,
        max_length=128
    )

    platform: str = Field(
        default="local",
        min_length=1,
        max_length=50
    )

    author: str | None = Field(
        default=None,
        max_length=100
    )

    comment: str = Field(
        min_length=1,
        max_length=2000
    )


# ==================================================
# 3. Comment Receive Response
# ==================================================

class CommentReceiveResponse(BaseModel):

    comment_id: str

    platform: str

    status: CommentStatus

    duplicate: bool

    message: str


# ==================================================
# 4. Comment Detail Response
# ==================================================

class CommentDetailResponse(BaseModel):

    id: int

    comment_id: str

    platform: str

    author: str | None = None

    comment: str

    status: CommentStatus

    reply: str | None = None

    intent: str | None = None

    execution_type: str | None = None

    citations: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=list
    )

    error_message: str | None = None

    retry_count: int = Field(
        ge=0
    )

    latency_ms: float | None = Field(
        default=None,
        ge=0
    )

    reply_tone: ReplyTone

    created_at: str

    updated_at: str

    completed_at: str | None = None


# ==================================================
# 5. Comment List Response
# ==================================================

class CommentListResponse(BaseModel):

    total: int = Field(
        ge=0
    )

    limit: int = Field(
        ge=1,
        le=100
    )

    offset: int = Field(
        ge=0
    )

    returned_count: int = Field(
        ge=0
    )

    results: list[
        CommentDetailResponse
    ]


# ==================================================
# 6. Comment Statistics Response
# ==================================================

class CommentStatisticsResponse(BaseModel):

    total: int = Field(
        ge=0
    )

    status_counts: dict[
        CommentStatus,
        int
    ]

    processed: int = Field(
        ge=0
    )

    success_rate: float | None = Field(
        default=None,
        ge=0,
        le=1
    )


# ==================================================
# 7. System Settings Response
# ==================================================

class SettingsResponse(BaseModel):

    auto_reply_enabled: bool

    reply_tone: ReplyTone

    max_retries: int = Field(
        ge=0,
        le=3
    )

    updated_at: str


# ==================================================
# 8. System Settings Update Request
# ==================================================

class SettingsUpdateRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    auto_reply_enabled: StrictBool | None = None

    reply_tone: ReplyTone | None = None

    max_retries: StrictInt | None = Field(
        default=None,
        ge=0,
        le=3
    )


# ==================================================
# 9. Comment Retry Response
# ==================================================

class CommentRetryResponse(BaseModel):

    comment_id: str

    status: CommentStatus

    retry_count: int = Field(
        ge=0
    )

    message: str
