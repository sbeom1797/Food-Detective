
import os

import requests


API_BASE_URL = os.getenv(
    "FOOD_DETECTIVE_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

DEFAULT_TIMEOUT = (5, 180)


class APIError(Exception):

    def __init__(
        self,
        message,
        status_code=None
    ):

        super().__init__(message)

        self.status_code = status_code


# ==================================================
# 1. HTTP Request
# ==================================================

def api_request(
    method,
    path,
    *,
    params=None,
    json_body=None,
    files=None,
    data=None,
    headers=None,
    timeout=DEFAULT_TIMEOUT
):

    url = (
        API_BASE_URL
        + "/"
        + path.lstrip("/")
    )

    try:

        response = requests.request(

            method=method.upper(),

            url=url,

            params=params,

            json=json_body,

            files=files,

            data=data,

            headers=headers,

            timeout=timeout
        )

    except requests.exceptions.Timeout as error:

        raise APIError(
            "서버 응답 시간이 초과되었습니다."
        ) from error

    except requests.exceptions.ConnectionError as error:

        raise APIError(
            "FastAPI 서버에 연결할 수 없습니다."
        ) from error

    except requests.exceptions.RequestException as error:

        raise APIError(
            "API 요청 중 오류가 발생했습니다."
        ) from error

    if not response.ok:

        message = (
            f"API 요청 실패 "
            f"(HTTP {response.status_code})"
        )

        try:

            detail = response.json().get(
                "detail"
            )

            if isinstance(detail, str):

                message = detail

            elif isinstance(detail, dict):

                message = detail.get(
                    "message",
                    message
                )

            elif isinstance(detail, list):

                message = (
                    "입력값을 확인해주세요."
                )

        except ValueError:

            pass

        raise APIError(
            message=message,
            status_code=response.status_code
        )

    try:

        return response.json()

    except ValueError as error:

        raise APIError(
            "서버 응답 형식이 올바르지 않습니다.",
            status_code=response.status_code
        ) from error


# ==================================================
# 2. System API
# ==================================================

def get_health():

    return api_request(

        "GET",

        "/health",

        timeout=(3, 5)
    )


def get_models():

    return api_request(

        "GET",

        "/api/v1/models"
    )


def get_model_metadata(model_name):

    return api_request(

        "GET",

        f"/api/v1/models/{model_name}"
    )


# ==================================================
# 3. USDA Nutrition API
# ==================================================

def search_foods(query, limit=20):

    return api_request(

        "GET",

        "/api/v1/nutrition/search",

        params={
            "query": query,
            "limit": limit
        }
    )


def get_food_nutrition(
    food_id,
    nutrient_names=None
):

    params = None

    if nutrient_names is not None:

        params = {
            "nutrient_names": nutrient_names
        }

    return api_request(

        "GET",

        f"/api/v1/nutrition/{food_id}",

        params=params
    )


# ==================================================
# 4. ML Prediction API
# ==================================================

def predict_food_origin(
    nutrition,
    mode="basic"
):

    return api_request(

        "POST",

        "/api/v1/nutrition/predict",

        json_body={
            "mode": mode,
            "nutrition": nutrition
        }
    )


# ==================================================
# 5. Food Recall API
# ==================================================

def search_recalls(**filters):

    params = {

        key: value

        for key, value in filters.items()

        if value is not None

        and value != ""
    }

    return api_request(

        "GET",

        "/api/v1/recalls/search",

        params=params
    )


def get_recall_statistics():

    return api_request(

        "GET",

        "/api/v1/recalls/statistics"
    )


# ==================================================
# 6. Image Classification API
# ==================================================

def classify_image(
    uploaded_file,
    top_k=3
):

    files = {

        "file": (

            uploaded_file.name,

            uploaded_file.getvalue(),

            uploaded_file.type
                or "application/octet-stream"
        )
    }

    return api_request(

        "POST",

        "/api/v1/images/classify",

        files=files,

        data={
            "top_k": str(top_k)
        }
    )


# ==================================================
# 7. Object Detection API
# ==================================================

def detect_objects(
    uploaded_file,
    confidence=0.25,
    iou=0.45,
    include_utensils=True
):

    files = {

        "file": (

            uploaded_file.name,

            uploaded_file.getvalue(),

            uploaded_file.type
                or "application/octet-stream"
        )
    }

    return api_request(

        "POST",

        "/api/v1/images/detect",

        files=files,

        data={

            "confidence": str(confidence),

            "iou": str(iou),

            "include_utensils":
                str(include_utensils).lower()
        }
    )


# ==================================================
# 8. RAG API
# ==================================================

def query_rag(
    question,
    retriever="bm25"
):

    return api_request(

        "POST",

        "/api/v1/rag/query",

        json_body={

            "question": question,

            "retriever": retriever
        }
    )


# ==================================================
# 9. AI Agent API
# ==================================================

def query_agent(
    question="",
    nutrition=None,
    mode="basic"
):

    return api_request(

        "POST",

        "/api/v1/agent/query",

        json_body={

            "question": question,

            "nutrition": nutrition,

            "mode": mode
        }
    )


def query_image_agent(
    uploaded_file,
    question="",
    top_k=3,
    confidence=0.25,
    iou=0.45,
    include_utensils=True
):

    files = {

        "file": (

            uploaded_file.name,

            uploaded_file.getvalue(),

            uploaded_file.type
                or "application/octet-stream"
        )
    }

    return api_request(

        "POST",

        "/api/v1/agent/image",

        files=files,

        data={

            "question": question,

            "top_k": str(top_k),

            "confidence": str(confidence),

            "iou": str(iou),

            "include_utensils":
                str(include_utensils).lower()
        }
    )


# ==================================================
# 10. Comment Webhook API
# ==================================================

def generate_comment_reply(
    comment_id,
    comment,
    token,
    platform="local",
    author=None
):

    return api_request(

        "POST",

        "/api/v1/webhook/comment",

        headers={
            "X-Webhook-Token": token
        },

        json_body={

            "comment_id": comment_id,

            "comment": comment,

            "platform": platform,

            "author": author
        }
    )

# ==================================================
# Comment Management API
# ==================================================

from urllib.parse import quote


def comment_auth_headers(token):

    if not isinstance(token, str) or not token.strip():

        raise ValueError(
            "Webhook token is required."
        )

    return {
        "X-Webhook-Token": token.strip()
    }


def encode_comment_id(comment_id):

    if (
        not isinstance(comment_id, str)
        or not comment_id.strip()
    ):

        raise ValueError(
            "Comment ID is required."
        )

    return quote(
        comment_id.strip(),
        safe=""
    )


# ==================================================
# 1. Asynchronous Comment Reception
# ==================================================

def submit_comment(
    comment_id,
    comment,
    token,
    platform="local",
    author=None
):

    payload = {
        "comment_id": comment_id,
        "platform": platform,
        "author": author,
        "comment": comment
    }

    return api_request(

        "POST",

        "/webhook/comment",

        json_body=payload,

        headers=comment_auth_headers(
            token
        ),

        timeout=(5, 30)
    )


# ==================================================
# 2. Comment History
# ==================================================

def get_comments(
    token,
    status=None,
    platform=None,
    query=None,
    limit=20,
    offset=0
):

    params = {
        "status": status,
        "platform": platform,
        "query": query,
        "limit": limit,
        "offset": offset
    }

    params = {

        key: value

        for key, value in params.items()

        if value is not None
        and value != ""
    }

    return api_request(

        "GET",

        "/api/comments",

        params=params,

        headers=comment_auth_headers(
            token
        ),

        timeout=(5, 30)
    )


# ==================================================
# 3. Comment Detail
# ==================================================

def get_comment_detail(
    comment_id,
    token
):

    encoded_id = encode_comment_id(
        comment_id
    )

    return api_request(

        "GET",

        f"/api/comments/{encoded_id}",

        headers=comment_auth_headers(
            token
        ),

        timeout=(5, 30)
    )


# ==================================================
# 4. Comment Statistics
# ==================================================

def get_comment_statistics(token):

    return api_request(

        "GET",

        "/api/comments/statistics",

        headers=comment_auth_headers(
            token
        ),

        timeout=(5, 30)
    )


# ==================================================
# 5. Retry Failed Comment
# ==================================================

def retry_comment(
    comment_id,
    token
):

    encoded_id = encode_comment_id(
        comment_id
    )

    return api_request(

        "POST",

        f"/api/comments/{encoded_id}/retry",

        headers=comment_auth_headers(
            token
        ),

        timeout=(5, 30)
    )


# ==================================================
# 6. Retrieve System Settings
# ==================================================

def get_system_settings(token):

    return api_request(

        "GET",

        "/api/settings",

        headers=comment_auth_headers(
            token
        ),

        timeout=(5, 30)
    )


# ==================================================
# 7. Update System Settings
# ==================================================

def update_system_settings(
    token,
    auto_reply_enabled=None,
    reply_tone=None,
    max_retries=None
):

    payload = {

        "auto_reply_enabled":
            auto_reply_enabled,

        "reply_tone":
            reply_tone,

        "max_retries":
            max_retries
    }

    payload = {

        key: value

        for key, value in payload.items()

        if value is not None
    }

    return api_request(

        "PATCH",

        "/api/settings",

        json_body=payload,

        headers=comment_auth_headers(
            token
        ),

        timeout=(5, 30)
    )


# ==================================================
# 8. OpenAPI Information
# ==================================================

def get_openapi_schema():

    return api_request(

        "GET",

        "/openapi.json",

        timeout=(5, 30)
    )
