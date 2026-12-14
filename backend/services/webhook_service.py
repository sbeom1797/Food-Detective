
import time
import hashlib

from copy import deepcopy
from threading import Lock

from backend.agents.food_agent import (
    run_food_agent
)


CACHE_TTL_SECONDS = 3600
MAX_CACHE_ENTRIES = 512

_CACHE = {}
_IN_FLIGHT = {}
_LOCK = Lock()


class WebhookConflictError(Exception):
    pass


class WebhookProcessingError(Exception):
    pass


class WebhookBusyError(Exception):
    pass


def clear_webhook_cache():

    with _LOCK:

        _CACHE.clear()


def cleanup_expired_cache():

    now = time.monotonic()

    expired_keys = [

        key

        for key, entry in _CACHE.items()

        if entry["expires_at"] <= now
    ]

    for key in expired_keys:

        del _CACHE[key]


def process_comment(
    comment_id,
    comment,
    platform="local",
    author=None
):

    started = time.perf_counter()

    comment_id = comment_id.strip()
    comment = comment.strip()
    platform = platform.strip().casefold()

    if not comment_id or not comment or not platform:

        raise ValueError(
            "Invalid comment input."
        )

    if len(comment) > 2000:

        raise ValueError(
            "Comment exceeds maximum length."
        )

    key = (platform, comment_id)

    fingerprint = hashlib.sha256(
        comment.encode("utf-8")
    ).hexdigest()

    # ==========================================
    # 1. 중복 요청 검증
    # ==========================================

    with _LOCK:

        cleanup_expired_cache()

        cached = _CACHE.get(key)

        if cached is not None:

            if cached["fingerprint"] != fingerprint:

                raise WebhookConflictError(
                    "Comment ID already exists "
                    "with different content."
                )

            response = deepcopy(
                cached["response"]
            )

            response["duplicate"] = True

            response["latency_ms"] = (
                time.perf_counter() - started
            ) * 1000

            return response

        if key in _IN_FLIGHT:

            raise WebhookConflictError(
                "Comment is already being processed."
            )

        if len(_IN_FLIGHT) >= 4:

            raise WebhookBusyError(
                "Too many active webhook requests."
            )

        _IN_FLIGHT[key] = fingerprint

    # ==========================================
    # 2. 기존 Food Agent 실행
    # ==========================================

    try:

        agent_result = run_food_agent(
            question=comment
        )

        valid_statuses = {
            "success",
            "answered",
            "partial",
            "insufficient_evidence"
        }

        status = agent_result.get(
            "status"
        )

        if status not in valid_statuses:

            raise WebhookProcessingError(
                "Agent failed to process comment."
            )

        reply = agent_result.get(
            "answer", ""
        ).strip()

        if not reply:

            raise WebhookProcessingError(
                "Agent returned an empty reply."
            )

        # ======================================
        # 3. RAG 출처 정보 유지
        # ======================================

        evidence = agent_result.get(
            "result"
        )

        if not isinstance(evidence, dict):

            evidence = {}

        citations = evidence.get(
            "citations", []
        ) or []

        # RAG 출처 ID는 실제 근거와 함께 표시
        sources = evidence.get(
            "source_registry"
        ) or evidence.get("sources") or []

        if citations and sources:

            references = []

            entries = (
                list(sources.values())
                if isinstance(sources, dict)
                else sources
            )

            for item in entries:

                if not isinstance(item, dict):
                    continue

                source_id = item.get("source_id")

                if source_id not in citations:
                    continue

                source = item.get(
                    "source", "Knowledge Base"
                )

                parent_id = item.get(
                    "parent_document_id", ""
                )

                references.append(
                    f"[{source_id}] "
                    f"{source} / {parent_id}"
                )

            if references:

                reply += (
                    "\n\n[출처 정보]\n"
                    + "\n".join(references)
                )

        response = {

            "status": status,

            "comment_id": comment_id,

            "platform": platform,

            "reply": reply,

            "intent": agent_result.get(
                "intent"
            ),

            "execution_type": agent_result.get(
                "execution_type"
            ),

            "citations": citations,

            "limitations": agent_result.get(
                "limitations", []
            ),

            "duplicate": False,

            "posted": False,

            "latency_ms": (
                time.perf_counter() - started
            ) * 1000
        }

        # ======================================
        # 4. 성공 응답 캐시 저장
        # ======================================

        with _LOCK:

            cleanup_expired_cache()

            while len(_CACHE) >= MAX_CACHE_ENTRIES:

                oldest_key = next(
                    iter(_CACHE)
                )

                del _CACHE[oldest_key]

            _CACHE[key] = {

                "fingerprint": fingerprint,

                "response": deepcopy(response),

                "expires_at": (
                    time.monotonic()
                    + CACHE_TTL_SECONDS
                )
            }

        return response

    finally:

        with _LOCK:

            _IN_FLIGHT.pop(
                key, None
            )
