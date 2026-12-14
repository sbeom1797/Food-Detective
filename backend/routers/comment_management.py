
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Query
)

from backend.routers.webhook import (
    verify_webhook_token
)

from backend.schemas.comment_management import (
    CommentStatus,
    CommentReceiveRequest,
    CommentReceiveResponse,
    CommentDetailResponse,
    CommentListResponse,
    CommentStatisticsResponse,
    CommentRetryResponse
)

from backend.storage.comment_repository import (
    get_comment,
    list_comments,
    get_comment_statistics,
    CommentConflictError,
    CommentNotFoundError,
    CommentStateError
)

from backend.services.comment_processing_service import (
    receive_comment,
    process_comment,
    request_comment_retry
)


router = APIRouter(
    tags=["Comment Management"],
    dependencies=[
        Depends(verify_webhook_token)
    ]
)


# ==================================================
# 1. Asynchronous Comment Webhook
# ==================================================

@router.post(
    "/webhook/comment",
    response_model=CommentReceiveResponse,
    status_code=202
)
def receive_comment_webhook(
    request: CommentReceiveRequest,
    background_tasks: BackgroundTasks
):

    try:

        result = receive_comment(
            comment_id=request.comment_id,
            platform=request.platform,
            author=request.author,
            comment=request.comment
        )

    except CommentConflictError as error:

        raise HTTPException(
            status_code=409,
            detail=str(error)
        ) from error

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail="Invalid comment input."
        ) from error

    if result["should_process"]:

        background_tasks.add_task(
            process_comment,
            result["comment_id"]
        )

    return CommentReceiveResponse.model_validate(
        result
    )


# ==================================================
# 2. Comment List
# ==================================================

@router.get(
    "/api/comments",
    response_model=CommentListResponse
)
def get_comments(
    status: CommentStatus | None = None,
    platform: str | None = Query(
        default=None,
        max_length=50
    ),
    query: str | None = Query(
        default=None,
        max_length=200
    ),
    limit: int = Query(
        default=20,
        ge=1,
        le=100
    ),
    offset: int = Query(
        default=0,
        ge=0
    )
):

    return list_comments(
        status=status,
        platform=platform,
        query=query,
        limit=limit,
        offset=offset
    )


# ==================================================
# 3. Comment Statistics
# ==================================================

@router.get(
    "/api/comments/statistics",
    response_model=CommentStatisticsResponse
)
def comment_statistics():

    return get_comment_statistics()


# ==================================================
# 4. Comment Detail
# ==================================================

@router.get(
    "/api/comments/{comment_id}",
    response_model=CommentDetailResponse
)
def comment_detail(comment_id: str):

    try:

        return get_comment(
            comment_id
        )

    except CommentNotFoundError as error:

        raise HTTPException(
            status_code=404,
            detail="Comment not found."
        ) from error


# ==================================================
# 5. Retry Failed Comment
# ==================================================

@router.post(
    "/api/comments/{comment_id}/retry",
    response_model=CommentRetryResponse,
    status_code=202
)
def retry_comment(
    comment_id: str,
    background_tasks: BackgroundTasks
):

    try:

        result = request_comment_retry(
            comment_id
        )

    except CommentNotFoundError as error:

        raise HTTPException(
            status_code=404,
            detail="Comment not found."
        ) from error

    except CommentStateError as error:

        raise HTTPException(
            status_code=409,
            detail=str(error)
        ) from error

    background_tasks.add_task(
        process_comment,
        comment_id
    )

    return result
