
from typing import Annotated

from fastapi import (
    APIRouter,
    HTTPException,
    Query
)

from backend.schemas.nutrition import (
    NutritionPredictionRequest
)

from backend.services.nutrition_lookup_service import (
    search_foods,
    get_food_nutrition
)

from backend.services.nutrition_service import (
    predict_food_origin
)


router = APIRouter(
    prefix="/api/v1/nutrition",
    tags=["Nutrition"]
)


# ==================================================
# 1. USDA 식품 검색
# ==================================================

@router.get("/search")
def nutrition_search(

    query: Annotated[
        str,
        Query(
            min_length=1,
            max_length=200
        )
    ],

    limit: Annotated[
        int,
        Query(ge=1, le=100)
    ] = 20

):

    if not query.strip():

        raise HTTPException(
            status_code=422,
            detail="Food query cannot be empty."
        )

    try:

        return search_foods(
            query=query.strip(),
            limit=limit
        )

    except (TypeError, ValueError) as error:

        raise HTTPException(
            status_code=422,
            detail="Invalid food search input."
        ) from error


# ==================================================
# 2. ML 식품 기원 분류
# ==================================================

@router.post("/predict")
def nutrition_prediction(
    request: NutritionPredictionRequest
):

    try:

        return predict_food_origin(

            nutrition=request.nutrition,

            mode=request.mode
        )

    except (TypeError, ValueError) as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=503,
            detail="Prediction model unavailable."
        ) from error


# ==================================================
# 3. USDA 상세 영양성분
# ==================================================

@router.get("/{food_id}")
def nutrition_details(

    food_id: str,

    nutrient_names: Annotated[
        list[str] | None,
        Query()
    ] = None

):

    if nutrient_names is not None:

        if len(nutrient_names) > 100:

            raise HTTPException(
                status_code=422,
                detail="Too many nutrient names."
            )

        if any(
            not name.strip()
            or len(name) > 200

            for name in nutrient_names
        ):

            raise HTTPException(
                status_code=422,
                detail="Invalid nutrient name."
            )

    try:

        result = get_food_nutrition(

            food_id=food_id,

            nutrient_names=nutrient_names
        )

    except (TypeError, ValueError) as error:

        raise HTTPException(
            status_code=422,
            detail="Invalid nutrition lookup input."
        ) from error

    if result.get("status") == "not_found":

        raise HTTPException(
            status_code=404,
            detail="Food ID not found."
        )

    return result
