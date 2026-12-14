
from fastapi import (
    APIRouter,
    Depends,
    HTTPException
)

from backend.routers.webhook import (
    verify_webhook_token
)

from backend.schemas.comment_management import (
    SettingsResponse,
    SettingsUpdateRequest
)

from backend.storage.settings_repository import (
    get_settings,
    update_settings
)


router = APIRouter(
    prefix="/api/settings",
    tags=["System Settings"],
    dependencies=[
        Depends(verify_webhook_token)
    ]
)


# ==================================================
# 1. Retrieve Settings
# ==================================================

@router.get(
    "",
    response_model=SettingsResponse
)
def retrieve_settings():

    return get_settings()


# ==================================================
# 2. Update Settings
# ==================================================

@router.patch(
    "",
    response_model=SettingsResponse
)
def modify_settings(
    request: SettingsUpdateRequest
):

    changes = request.model_dump(
        exclude_none=True
    )

    try:

        return update_settings(
            **changes
        )

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail="Invalid system settings."
        ) from error
