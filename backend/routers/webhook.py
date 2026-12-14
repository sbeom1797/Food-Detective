
import hmac
import os
import secrets

from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    Header,
    HTTPException
)

from backend.schemas.webhook import (
    CommentWebhookRequest,
    CommentWebhookResponse
)

from backend.services.webhook_service import (
    process_comment,
    WebhookConflictError,
    WebhookProcessingError,
    WebhookBusyError
)


router = APIRouter(

    prefix="/api/v1/webhook",

    tags=["Comment Webhook"]
)

def is_legacy_webhook_enabled():

    return os.getenv(

        "FOOD_DETECTIVE_LEGACY_WEBHOOK_ENABLED",

        "false"

    ).strip().lower() in {

        "true",

        "1",

        "on"
    }
def verify_legacy_webhook_enabled():

    if not is_legacy_webhook_enabled():

        raise HTTPException(

            status_code=410,

            detail={

                "message": (
                    "The legacy synchronous webhook "
                    "is disabled."
                ),

                "replacement": "/webhook/comment"
            }
        )

def verify_webhook_token(
    x_webhook_token: str | None = Header(
        default=None,
        alias="X-Webhook-Token"
    )
):

    expected_token = os.getenv(
        "WEBHOOK_SECRET",
        ""
    ).strip()

    if not expected_token:

        raise HTTPException(
            status_code=503,
            detail="Webhook authentication is not configured."
        )

    if not x_webhook_token:

        raise HTTPException(
            status_code=401,
            detail="Webhook token is required."
        )

    if not hmac.compare_digest(
        x_webhook_token.encode("utf-8"),
        expected_token.encode("utf-8")
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid webhook token."
        )


@router.post(

    "/comment",

    response_model=CommentWebhookResponse,
    dependencies=[
        Depends(verify_legacy_webhook_enabled)
    ]
)

def comment_webhook(

    request: CommentWebhookRequest,

    x_webhook_token: Annotated[
        str | None,
        Header()
    ] = None

):

    # 인증을 통과해야 Agent 실행 가능

    verify_webhook_token(
        x_webhook_token
    )

    try:

        return process_comment(

            comment_id=request.comment_id,

            comment=request.comment,

            platform=request.platform,

            author=request.author
        )

    except WebhookConflictError as error:

        raise HTTPException(

            status_code=409,

            detail=str(error)

        ) from error

    except WebhookBusyError as error:

        raise HTTPException(

            status_code=503,

            detail="Webhook service is busy."

        ) from error

    except WebhookProcessingError as error:

        raise HTTPException(

            status_code=502,

            detail="Comment reply generation failed."

        ) from error

    except (ValueError, TypeError) as error:

        raise HTTPException(

            status_code=422,

            detail="Invalid comment input."

        ) from error
