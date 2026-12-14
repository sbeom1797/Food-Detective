
import os
import re

from fastapi import Request
from fastapi.responses import JSONResponse

from backend.core.rate_limiter import (
    RateLimitRule,
    SlidingWindowRateLimiter
)


# ==================================================
# 1. Global Rate Limiter
# ==================================================

RATE_LIMITER = SlidingWindowRateLimiter(

    max_keys=10000,

    cleanup_interval=60
)


# ==================================================
# 2. Security Configuration
# ==================================================

GLOBAL_AI_MINUTE_LIMIT = 10

GLOBAL_AI_HOUR_LIMIT = 60

GLOBAL_AI_DAY_LIMIT = 100


def is_rate_limit_enabled():

    return os.getenv(

        "FOOD_DETECTIVE_RATE_LIMIT_ENABLED",

        "true"

    ).strip().lower() not in {

        "false",

        "0",

        "off"
    }


# ==================================================
# 3. Client Identification
# ==================================================

def get_client_identifier(request):

    # Do not trust user-provided forwarding headers.
    if request.client is None:

        return "unknown"

    return request.client.host


# ==================================================
# 4. Endpoint Rate Limit Policy
# ==================================================

AI_ENDPOINTS = {

    "/api/v1/agent/query":
        ("agent_query", 5),

    "/api/v1/agent/image":
        ("agent_image", 5),

    "/api/v1/rag/query":
        ("rag_query", 5),

    "/webhook/comment":
        ("comment_submit", 5),

    "/api/v1/webhook/comment":
        ("legacy_webhook", 5)
}


LOCAL_MODEL_ENDPOINTS = {

    "/api/v1/images/classify":
        ("classification", 20),

    "/api/v1/images/detect":
        ("detection", 20),

    "/api/v1/nutrition/predict":
        ("nutrition_prediction", 30)
}


RETRY_PATTERN = re.compile(

    r"^/api/comments/[^/]+/retry$"
)


EXEMPT_PATHS = {

    "/",

    "/health",

    "/docs",

    "/redoc",

    "/openapi.json"
}


# ==================================================
# 5. Global AI Rules
# ==================================================

def build_global_ai_rules():

    return [

        RateLimitRule(

            key="global:ai:minute",

            limit=GLOBAL_AI_MINUTE_LIMIT,

            window_seconds=60
        ),

        RateLimitRule(

            key="global:ai:hour",

            limit=GLOBAL_AI_HOUR_LIMIT,

            window_seconds=3600
        ),

        RateLimitRule(

            key="global:ai:day",

            limit=GLOBAL_AI_DAY_LIMIT,

            window_seconds=86400
        )
    ]


# ==================================================
# 6. Build Request Rules
# ==================================================

def build_request_rules(request):

    method = request.method.upper()

    path = request.url.path.rstrip("/") or "/"

    if path in EXEMPT_PATHS:

        return []

    if method == "OPTIONS":

        return []

    client = get_client_identifier(
        request
    )

    # ==============================================
    # AI Requests
    # ==============================================

    if method == "POST" and path in AI_ENDPOINTS:

        category, limit = AI_ENDPOINTS[path]

        return [

            RateLimitRule(

                key=f"client:{client}:{category}",

                limit=limit,

                window_seconds=60
            ),

            *build_global_ai_rules()
        ]


    # ==============================================
    # Comment Retry
    # ==============================================

    if (
        method == "POST"
        and RETRY_PATTERN.fullmatch(path)
    ):

        return [

            RateLimitRule(

                key=f"client:{client}:comment_retry",

                limit=3,

                window_seconds=60
            ),

            *build_global_ai_rules()
        ]


    # ==============================================
    # Local Model Inference
    # ==============================================

    if (
        method == "POST"
        and path in LOCAL_MODEL_ENDPOINTS
    ):

        category, limit = LOCAL_MODEL_ENDPOINTS[path]

        return [

            RateLimitRule(

                key=f"client:{client}:{category}",

                limit=limit,

                window_seconds=60
            )
        ]


    # ==============================================
    # General Data and Management APIs
    # ==============================================

    if path.startswith("/api/"):

        return [

            RateLimitRule(

                key=f"client:{client}:general_api",

                limit=60,

                window_seconds=60
            )
        ]

    return []


# ==================================================
# 7. Rate Limit Middleware
# ==================================================

async def rate_limit_middleware(
    request: Request,
    call_next
):

    if not is_rate_limit_enabled():

        return await call_next(request)

    rules = build_request_rules(
        request
    )

    decision = RATE_LIMITER.check(
        rules
    )

    if not decision.allowed:

        return JSONResponse(

            status_code=429,

            content={

                "detail":
                    "Too many requests. Please try again later.",

                "retry_after":
                    decision.retry_after
            },

            headers={

                "Retry-After":
                    str(decision.retry_after),

                "Cache-Control":
                    "no-store"
            }
        )

    return await call_next(request)


# ==================================================
# 8. Security Response Headers
# ==================================================

async def security_headers_middleware(
    request: Request,
    call_next
):

    response = await call_next(
        request
    )

    response.headers[
        "X-Content-Type-Options"
    ] = "nosniff"

    response.headers[
        "X-Frame-Options"
    ] = "DENY"

    response.headers[
        "Referrer-Policy"
    ] = "no-referrer"

    path = request.url.path

    if (

        path.startswith("/api/comments")

        or path.startswith("/api/settings")

        or path.startswith("/webhook/")

        or path.startswith("/api/v1/webhook/")
    ):

        response.headers[
            "Cache-Control"
        ] = "no-store"

    return response
