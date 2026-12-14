
import time
import logging

from threading import BoundedSemaphore

from backend.agents.food_agent import (
    run_food_agent
)

from backend.storage.comment_repository import (

    create_comment,

    get_comment,

    mark_processing,

    mark_completed,

    mark_failed,

    prepare_retry,

    CommentStateError
)

from backend.storage.settings_repository import (
    get_settings
)


logger = logging.getLogger(__name__)


# ==================================================
# 1. Processing Configuration
# ==================================================

MAX_CONCURRENT_PROCESSING = 4

PROCESSING_SEMAPHORE = BoundedSemaphore(
    MAX_CONCURRENT_PROCESSING
)


SUCCESS_STATUSES = {

    "success",

    "answered",

    "partial",

    "insufficient_evidence"
}


# ==================================================
# 2. Response Utilities
# ==================================================

def normalize_string_list(values):

    if not isinstance(values, list):

        return []

    return list(
        dict.fromkeys(

            value.strip()

            for value in values

            if isinstance(value, str)
            and value.strip()
        )
    )


def extract_citations(agent_result):

    citations = normalize_string_list(
        agent_result.get("citations", [])
    )

    result = agent_result.get(
        "result"
    )

    if isinstance(result, dict):

        citations.extend(

            normalize_string_list(

                result.get("citations", [])
            )
        )

    return list(
        dict.fromkeys(citations)
    )


def extract_limitations(agent_result):

    limitations = normalize_string_list(

        agent_result.get("limitations", [])
    )

    result = agent_result.get(
        "result"
    )

    if isinstance(result, dict):

        limitations.extend(

            normalize_string_list(

                result.get("limitations", [])
            )
        )

    return list(
        dict.fromkeys(limitations)
    )


# ==================================================
# 3. Reply Tone Formatting
# ==================================================

def format_reply_tone(
    answer,
    tone="professional"
):

    if (
        not isinstance(answer, str)
        or not answer.strip()
    ):

        raise ValueError(
            "Empty agent answer."
        )

    answer = answer.strip()

    if tone == "professional":

        return (
            "문의하신 내용에 대한 "
            "조사 결과입니다.\n\n"
            + answer
        )

    if tone == "friendly":

        return (
            "안녕하세요! "
            "FOOD DETECTIVE입니다.\n\n"
            + answer
            + "\n\n"
            "문의해 주셔서 감사합니다."
        )

    if tone == "concise":

        return answer

    raise ValueError(
        "Unsupported reply tone."
    )


# ==================================================
# 4. Receive Comment
# ==================================================

def receive_comment(

    comment_id,

    platform,

    comment,

    author=None
):

    settings = get_settings()

    registration = create_comment(

        comment_id=comment_id,

        platform=platform,

        author=author,

        comment=comment,

        auto_reply_enabled=(
            settings["auto_reply_enabled"]
        ),

        reply_tone=settings["reply_tone"]
    )

    stored = registration["comment"]

    duplicate = registration["duplicate"]

    should_process = (

        not duplicate

        and stored["status"] == "pending"
    )

    if duplicate:

        message = (
            "이미 접수된 댓글입니다."
        )

    elif stored["status"] == "skipped":

        message = (
            "댓글을 저장했습니다. "
            "자동 답변이 비활성화되어 있습니다."
        )

    else:

        message = (
            "댓글이 정상적으로 접수되었습니다."
        )

    return {

        "comment_id": stored["comment_id"],

        "platform": stored["platform"],

        "status": stored["status"],

        "duplicate": duplicate,

        "message": message,

        "should_process": should_process
    }


# ==================================================
# 5. Background Comment Processing
# ==================================================

def process_comment(comment_id):

    with PROCESSING_SEMAPHORE:

        claimed = mark_processing(
            comment_id
        )

        if not claimed:

            return {

                "comment_id": comment_id,

                "processed": False,

                "reason": "already_claimed_or_finished"
            }

        started = time.perf_counter()

        try:

            stored = get_comment(
                comment_id
            )

            # Reuse the existing Food Agent.
            agent_result = run_food_agent(

                question=stored["comment"]
            )

            if not isinstance(
                agent_result,
                dict
            ):

                raise RuntimeError(
                    "Invalid agent response."
                )

            if agent_result.get("status") not in (
                SUCCESS_STATUSES
            ):

                raise RuntimeError(
                    "Agent processing failed."
                )

            answer = agent_result.get(
                "answer"
            )

            reply = format_reply_tone(

                answer,

                tone=stored["reply_tone"]
            )

            citations = extract_citations(
                agent_result
            )

            limitations = extract_limitations(
                agent_result
            )

            latency_ms = (

                time.perf_counter()

                - started

            ) * 1000

            completed = mark_completed(

                comment_id=comment_id,

                reply=reply,

                intent=agent_result.get(
                    "intent"
                ),

                execution_type=agent_result.get(
                    "execution_type"
                ),

                citations=citations,

                limitations=limitations,

                latency_ms=latency_ms
            )

            logger.info(
                "Comment processing completed."
            )

            return {

                "comment_id": comment_id,

                "processed": True,

                "status": completed["status"]
            }

        except Exception as error:

            latency_ms = (

                time.perf_counter()

                - started

            ) * 1000

            # Do not expose raw exception contents,
            # API keys, prompts, or local paths.
            safe_error = (

                "Comment processing failed: "

                + type(error).__name__
            )

            logger.warning(

                "Comment processing failed: %s",

                type(error).__name__
            )

            failed = mark_failed(

                comment_id=comment_id,

                error_message=safe_error,

                latency_ms=latency_ms
            )

            return {

                "comment_id": comment_id,

                "processed": True,

                "status": failed["status"]
            }


# ==================================================
# 6. Prepare Manual Retry
# ==================================================

def request_comment_retry(comment_id):

    settings = get_settings()

    if not settings["auto_reply_enabled"]:

        raise CommentStateError(

            "Automatic replies are disabled."
        )

    stored = prepare_retry(

        comment_id=comment_id,

        max_retries=settings["max_retries"]
    )

    return {

        "comment_id": stored["comment_id"],

        "status": stored["status"],

        "retry_count": stored["retry_count"],

        "message": (
            "댓글 재처리가 접수되었습니다."
        )
    }
