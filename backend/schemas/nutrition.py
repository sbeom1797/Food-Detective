
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt
)


class NutritionPredictionRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    mode: Literal["basic", "full"] = "basic"

    nutrition: dict[
        str,
        StrictFloat | StrictInt
    ] = Field(

        min_length=1,

        max_length=15,

        description=(
            "Nutrient values per 100g"
        )
    )
