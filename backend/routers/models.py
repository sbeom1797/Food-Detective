
from fastapi import (
    APIRouter,
    HTTPException
)

from backend.services.metadata_service import (
    METADATA_PATHS,
    get_model_metadata
)


router = APIRouter(
    prefix="/api/v1/models",
    tags=["Model Metadata"]
)


@router.get("")
def list_models():

    models = [
        {
            "model_name": name,
            "metadata_file": path.name,
            "available": path.is_file()
        }

        for name, path
        in METADATA_PATHS.items()
    ]

    return {
        "status": "success",
        "total_models": len(models),
        "models": models
    }


@router.get("/{model_name}")
def model_metadata(model_name: str):

    try:

        return get_model_metadata(
            model_name
        )

    except ValueError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        ) from error

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=503,
            detail="Model metadata is unavailable."
        ) from error
