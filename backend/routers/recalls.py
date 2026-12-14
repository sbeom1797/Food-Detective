
from datetime import date
from typing import Annotated

from fastapi import (
    APIRouter,
    HTTPException,
    Query
)

from backend.services.recall_service import (
    search_food_recalls,
    get_recall_statistics
)


router = APIRouter(
    prefix="/api/v1/recalls",
    tags=["Food Recall"]
)


# ==================================================
# 1. 회수 정보 검색
# ==================================================

@router.get("/search")
def recall_search(

    query: Annotated[
        str | None,
        Query(max_length=200)
    ] = None,

    product_name: Annotated[
        str | None,
        Query(max_length=200)
    ] = None,

    manufacturer: Annotated[
        str | None,
        Query(max_length=200)
    ] = None,

    barcode: Annotated[
        str | None,
        Query(max_length=100)
    ] = None,

    recall_reason: Annotated[
        str | None,
        Query(max_length=200)
    ] = None,

    recall_grade: Annotated[
        str | None,
        Query(max_length=50)
    ] = None,

    start_date: date | None = None,

    end_date: date | None = None,

    limit: Annotated[
        int,
        Query(ge=1, le=100)
    ] = 20

):

    if (
        start_date is not None

        and end_date is not None

        and start_date > end_date
    ):

        raise HTTPException(
            status_code=422,
            detail=(
                "start_date must not be "
                "later than end_date."
            )
        )

    try:

        return search_food_recalls(

            query=query,

            product_name=product_name,

            manufacturer=manufacturer,

            barcode=barcode,

            recall_reason=recall_reason,

            recall_grade=recall_grade,

            start_date=(
                start_date.isoformat()
                if start_date else None
            ),

            end_date=(
                end_date.isoformat()
                if end_date else None
            ),

            limit=limit
        )

    except (TypeError, ValueError) as error:

        raise HTTPException(
            status_code=422,
            detail="Invalid recall search input."
        ) from error


# ==================================================
# 2. 회수 데이터 통계
# ==================================================

@router.get("/statistics")
def recall_statistics():

    return get_recall_statistics()
