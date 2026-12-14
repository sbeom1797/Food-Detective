
from pydantic import (
    BaseModel,
    ConfigDict,
    Field
)


class CommentWebhookRequest(BaseModel):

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


class CommentWebhookResponse(BaseModel):

    status: str

    comment_id: str

    platform: str

    reply: str

    intent: str | None = None

    execution_type: str | None = None

    citations: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=list
    )

    duplicate: bool = False

    posted: bool = False

    latency_ms: float
