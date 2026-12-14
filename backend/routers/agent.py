
from typing import Annotated

from fastapi import (
    APIRouter,
    HTTPException,
    UploadFile,
    File,
    Form
)

from backend.schemas.agent import (
    AgentQueryRequest
)

from backend.routers.image_upload import (
    read_uploaded_image
)

from backend.agents.food_agent import (
    run_food_agent
)


router = APIRouter(

    prefix="/api/v1/agent",

    tags=["AI Food Agent"]
)


# ==================================================
# 1. 공통 Agent 응답 처리
# ==================================================

def validate_agent_result(result):

    status = result.get("status")

    if status == "invalid_input":

        raise HTTPException(

            status_code=422,

            detail="Invalid agent input."
        )

    if status in {

        "error",
        "generation_error",
        "validation_error",
        "tool_limit_reached"

    }:

        raise HTTPException(

            status_code=502,

            detail={

                "status": status,

                "message": (
                    "AI investigation could not "
                    "be completed."
                )
            }
        )

    return result


# ==================================================
# 2. 텍스트 및 영양성분 Agent
# ==================================================

@router.post("/query")
def agent_query(
    request: AgentQueryRequest
):

    result = run_food_agent(

        question=request.question,

        nutrition=request.nutrition,

        mode=request.mode
    )

    return validate_agent_result(
        result
    )


# ==================================================
# 3. 이미지 Agent
# ==================================================

@router.post("/image")
def agent_image(

    file: Annotated[
        UploadFile,
        File()
    ],

    question: Annotated[
        str,
        Form(max_length=2000)
    ] = "",

    top_k: Annotated[
        int,
        Form(ge=1, le=5)
    ] = 3,

    confidence: Annotated[
        float,
        Form(gt=0, le=1)
    ] = 0.25,

    iou: Annotated[
        float,
        Form(gt=0, le=1)
    ] = 0.45,

    include_utensils: Annotated[
        bool,
        Form()
    ] = True

):

    image_bytes = read_uploaded_image(file)

    result = run_food_agent(

        question=question.strip(),

        image_bytes=image_bytes,

        top_k=top_k,

        confidence=confidence,

        iou=iou,

        include_utensils=include_utensils
    )

    return validate_agent_result(
        result
    )
