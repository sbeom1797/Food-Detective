
from typing import Annotated

from fastapi import (
    APIRouter,
    File,
    Form,
    UploadFile,
    HTTPException
)

from PIL import (
    UnidentifiedImageError,
    Image
)

from backend.routers.image_upload import (
    read_uploaded_image
)

from backend.services.classification_service import (
    classify_food_image
)

from backend.services.detection_service import (
    detect_food_objects
)


router = APIRouter(

    prefix="/api/v1/images",

    tags=["Image Analysis"]
)


# ==================================================
# 1. ResNet-18 Classification
# ==================================================

@router.post("/classify")
def classify_image(

    file: Annotated[
        UploadFile,
        File()
    ],

    top_k: Annotated[
        int,
        Form(ge=1, le=5)
    ] = 3

):

    image_bytes = read_uploaded_image(file)

    try:

        return classify_food_image(

            image_bytes,

            top_k=top_k
        )

    except (
        ValueError,
        TypeError,
        UnidentifiedImageError,
        Image.DecompressionBombError
    ) as error:

        raise HTTPException(

            status_code=422,

            detail="Invalid image or input."
        ) from error

    except FileNotFoundError as error:

        raise HTTPException(

            status_code=503,

            detail="Classification model unavailable."
        ) from error


# ==================================================
# 2. YOLOv8n Object Detection
# ==================================================

@router.post("/detect")
def detect_objects(

    file: Annotated[
        UploadFile,
        File()
    ],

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

    try:

        return detect_food_objects(

            image_bytes,

            confidence=confidence,

            iou=iou,

            include_utensils=include_utensils
        )

    except (
        ValueError,
        TypeError,
        UnidentifiedImageError,
        Image.DecompressionBombError
    ) as error:

        raise HTTPException(

            status_code=422,

            detail="Invalid image or input."
        ) from error

    except FileNotFoundError as error:

        raise HTTPException(

            status_code=503,

            detail="Detection model unavailable."
        ) from error
