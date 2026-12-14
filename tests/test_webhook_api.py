
import os

from unittest.mock import patch

from fastapi.testclient import (
    TestClient
)

from backend.main import app

from backend.services.webhook_service import (
    clear_webhook_cache
)


TEST_TOKEN = "local-webhook-test-token"

HEADERS = {
    "X-Webhook-Token": TEST_TOKEN
}

ENDPOINT = "/api/v1/webhook/comment"

COMMENT = {

    "comment_id": "COMMENT_001",

    "platform": "local",

    "author": "test_user",

    "comment": (
        "생바나나 100g의 칼륨 함량은?"
    )
}


MOCK_AGENT_RESULT = {

    "status": "success",

    "answer": (
        "생바나나 100g의 "
        "칼륨 함량은 358mg입니다."
    ),

    "intent": "nutrition_lookup",

    "execution_type": "gemini_tools",

    "limitations": [
        "USDA 데이터 기준입니다."
    ],

    "result": None
}


def test_webhook_api():

    print("=" * 70)
    print("FOOD DETECTIVE - WEBHOOK API TEST")
    print("=" * 70)

    clear_webhook_cache()

    with patch.dict(

        os.environ,

        {"WEBHOOK_SECRET": TEST_TOKEN}

    ):

        with TestClient(app) as client:

            with patch(

                "backend.services.webhook_service.run_food_agent",

                return_value=MOCK_AGENT_RESULT

            ) as mocked_agent:

                # ==============================
                # 1. 인증 없는 요청
                # ==============================

                response = client.post(

                    ENDPOINT,

                    json=COMMENT
                )

                assert response.status_code == 401

                print("Missing Token Rejection: PASS")

                # ==============================
                # 2. 잘못된 인증 토큰
                # ==============================

                response = client.post(

                    ENDPOINT,

                    json=COMMENT,

                    headers={
                        "X-Webhook-Token": "wrong-token"
                    }
                )

                assert response.status_code == 401

                assert mocked_agent.call_count == 0

                print("Invalid Token Rejection: PASS")

                # ==============================
                # 3. 정상 댓글 요청
                # ==============================

                response = client.post(

                    ENDPOINT,

                    json=COMMENT,

                    headers=HEADERS
                )

                assert response.status_code == 200, (
                    response.text
                )

                data = response.json()

                assert data["status"] == "success"

                assert (
                    data["comment_id"]
                    == COMMENT["comment_id"]
                )

                assert "358mg" in data["reply"]

                assert data["duplicate"] is False

                assert data["posted"] is False

                assert mocked_agent.call_count == 1

                first_reply = data["reply"]

                print("Comment Reply Generation: PASS")

                # ==============================
                # 4. 중복 댓글 처리
                # ==============================

                response = client.post(

                    ENDPOINT,

                    json=COMMENT,

                    headers=HEADERS
                )

                assert response.status_code == 200

                data = response.json()

                assert data["duplicate"] is True

                assert data["reply"] == first_reply

                assert mocked_agent.call_count == 1

                print("Duplicate Comment Cache: PASS")

                # ==============================
                # 5. 동일 ID / 다른 댓글
                # ==============================

                response = client.post(

                    ENDPOINT,

                    json={

                        **COMMENT,

                        "comment": "다른 댓글 내용"
                    },

                    headers=HEADERS
                )

                assert response.status_code == 409

                assert mocked_agent.call_count == 1

                print("Comment ID Conflict: PASS")

                # ==============================
                # 6. 빈 댓글
                # ==============================

                response = client.post(

                    ENDPOINT,

                    json={

                        **COMMENT,

                        "comment": "   "
                    },

                    headers=HEADERS
                )

                assert response.status_code == 422

                print("Empty Comment Rejection: PASS")

                # ==============================
                # 7. 댓글 길이 제한
                # ==============================

                response = client.post(

                    ENDPOINT,

                    json={

                        **COMMENT,

                        "comment": "a" * 2001
                    },

                    headers=HEADERS
                )

                assert response.status_code == 422

                print("Comment Length Validation: PASS")

                # ==============================
                # 8. 다른 플랫폼의 동일 댓글 ID
                # ==============================

                response = client.post(

                    ENDPOINT,

                    json={

                        **COMMENT,

                        "platform": "another_platform"
                    },

                    headers=HEADERS
                )

                assert response.status_code == 200

                assert (
                    response.json()["duplicate"]
                    is False
                )

                assert mocked_agent.call_count == 2

                print("Platform Isolation: PASS")

                # ==============================
                # 9. Agent 실패 처리
                # ==============================

                mocked_agent.return_value = {

                    "status": "error",

                    "answer": ""
                }

                failed_comment = {

                    **COMMENT,

                    "comment_id": "COMMENT_FAIL"
                }

                response = client.post(

                    ENDPOINT,

                    json=failed_comment,

                    headers=HEADERS
                )

                assert response.status_code == 502

                print("Agent Error Handling: PASS")

                # ==============================
                # 10. 실패 결과 캐시 미저장
                # ==============================

                mocked_agent.return_value = (
                    MOCK_AGENT_RESULT
                )

                response = client.post(

                    ENDPOINT,

                    json=failed_comment,

                    headers=HEADERS
                )

                assert response.status_code == 200

                assert (
                    response.json()["duplicate"]
                    is False
                )

                print("Failed Result Retry: PASS")

                # ==============================
                # 11. OpenAPI 등록
                # ==============================

                response = client.get(
                    "/openapi.json"
                )

                assert response.status_code == 200

                paths = response.json()["paths"]

                assert ENDPOINT in paths

                assert len(paths) == 21

                print("Webhook Registration: PASS")

                print(
                    "Total API Paths:",
                    len(paths)
                )

    clear_webhook_cache()

    print("\n" + "=" * 70)

    print("Additional Gemini API Requests: 0")

    print("WEBHOOK API INTEGRATION: PASS")

    print("=" * 70)


if __name__ == "__main__":

    test_webhook_api()
