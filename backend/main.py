from backend.routers import (
    models,
    nutrition,
    recalls,
    images,
    rag,
    agent,
    webhook
)

from backend.routers import (
    comment_management,
    settings
)

from backend.storage.database import (
    initialize_database
)

from backend.storage.comment_repository import (
    recover_interrupted_comments
)
from backend.core.security import (
    rate_limit_middleware,
    security_headers_middleware
)


import logging

from datetime import (
    datetime,
    timezone
)

from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    Request
)

from fastapi.responses import (
    JSONResponse
)

from backend.core.config import (
    GEMINI_API_KEY,
    INFERENCE_DEVICE
)

from backend.schemas.common import (
    RootResponse,
    HealthResponse
)


# ==================================================
# 1. Application Configuration
# ==================================================

APP_NAME = "FOOD DETECTIVE"

APP_VERSION = "1.0.0"

SERVICE_NAME = "AI Food Investigation API"


logging.basicConfig(
    level=logging.INFO,

    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(name)s | "
        "%(message)s"
    )
)

logger = logging.getLogger(
    "food_detective"
)


# ==================================================
# 2. Application Lifecycle
# ==================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info(
        "FOOD DETECTIVE API starting"
    )

    logger.info(
        "Application version: %s",
        APP_VERSION
    )

    logger.info(
        "Inference device: %s",
        INFERENCE_DEVICE
    )

    logger.info(
        "Gemini configured: %s",
        bool(GEMINI_API_KEY)
    )

    initialize_database()

    recover_interrupted_comments()


    yield

    logger.info(
        "FOOD DETECTIVE API shutting down"
    )


# ==================================================
# 3. FastAPI Application
# ==================================================

app = FastAPI(

    title=APP_NAME,

    description="""
AI 식품 미스터리 조사국 FOOD DETECTIVE

식품 관련 데이터와 인공지능 모델을 통합하여
식품 조사 서비스를 제공하는 REST API입니다.

주요 기능:

- USDA 영양성분 조회
- 영양성분 기반 식품 기원 분류
- 식품안전나라 회수 정보 조회
- ResNet-18 음식 이미지 분류
- YOLOv8n 음식 객체 탐지
- LangChain 기반 RAG
- Gemini 기반 AI Food Agent

본 서비스는 식품의 실제 원재료,
알레르기 성분 또는 안전성을
확정하거나 보증하지 않습니다.
""",

    version=APP_VERSION,

    docs_url="/docs",

    redoc_url="/redoc",

    openapi_url="/openapi.json",

    lifespan=lifespan
)


# ==================================================
# 4. Root Endpoint
# ==================================================

@app.get(
    "/",

    response_model=RootResponse,

    tags=["System"]
)
def root():

    return {

        "project": APP_NAME,

        "service": SERVICE_NAME,

        "version": APP_VERSION,

        "status": "running",

        "documentation": "/docs"
    }


# ==================================================
# 5. Health Check
# ==================================================

@app.get(
    "/health",

    response_model=HealthResponse,

    tags=["System"]
)
def health_check():

    return {

        "status": "healthy",

        "service": SERVICE_NAME,

        "version": APP_VERSION,

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "device": str(
            INFERENCE_DEVICE
        ),

        "gemini_configured": bool(
            GEMINI_API_KEY
        )
    }


# ==================================================
# 6. Unexpected Error Handling
# ==================================================

@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request,
    error: Exception
):

    logger.error(

        "Unhandled error on %s %s: %s",

        request.method,

        request.url.path,

        type(error).__name__
    )

    return JSONResponse(

        status_code=500,

        content={

            "status": "error",

            "error_type":
                "InternalServerError",

            "message": (
                "서버 요청 처리 중 "
                "오류가 발생했습니다."
            )
        }
    )
# ==================================================
# ==================================================
# 7. API Router Registration
# ==================================================

app.include_router(models.router)

app.include_router(nutrition.router)

app.include_router(recalls.router)

app.include_router(images.router)

app.include_router(rag.router)

app.include_router(agent.router)

app.include_router(webhook.router)

app.include_router(comment_management.router)

app.include_router(settings.router)

# ==================================================
# Security Middleware
# ==================================================

app.middleware("http")(
    rate_limit_middleware
)

app.middleware("http")(
    security_headers_middleware
)