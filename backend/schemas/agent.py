
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    model_validator
)


class RAGQueryRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    retriever: Literal[
        "bm25",
        "dense"
    ] = "bm25"


class AgentQueryRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False
    )

    question: str = Field(
        default="",
        max_length=2000
    )

    nutrition: dict[
        str,
        StrictFloat | StrictInt
    ] | None = Field(
        default=None,
        min_length=1,
        max_length=15
    )

    mode: Literal[
        "basic",
        "full"
    ] = "basic"

    @model_validator(mode="after")
    def validate_input(self):

        if (
            not self.question
            and self.nutrition is None
        ):

            raise ValueError(
                "Question or nutrition data is required."
            )

        return self
