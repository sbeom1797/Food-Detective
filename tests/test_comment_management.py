
import os
import tempfile

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import app


MOCK_TARGET = (
    "backend.services."
    "comment_processing_service.run_food_agent"
)

TEST_TOKEN = "local-test-token-not-for-production"

HEADERS = {
    "X-Webhook-Token": TEST_TOKEN
}

MOCK_RESPONSE = {
    "status": "success",
    "answer": "Protein 1.09g, potassium 358mg. [S1]",
    "intent": "nutrition_lookup",
    "execution_type": "nutrition_workflow",
    "limitations": ["USDA data"],
    "result": {
        "citations": ["S1"],
        "limitations": ["Per 100g"]
    }
}


def make_comment(comment_id, text="Banana nutrition"):

    return {
        "comment_id": comment_id,
        "platform": "local",
        "author": "test_user",
        "comment": text
    }


def test_comment_management():

    print("=" * 75)
    print("FOOD DETECTIVE - COMMENT MANAGEMENT API")
    print("=" * 75)

    with tempfile.TemporaryDirectory() as directory:

        database_path = str(
            Path(directory) / "test.sqlite3"
        )

        environment = {
            "FOOD_DETECTIVE_DATABASE_PATH": database_path,
            "WEBHOOK_SECRET": TEST_TOKEN
        }

        with patch.dict(os.environ, environment):

            with TestClient(app) as client:

                # ==================================
                # 1. Authentication Required
                # ==================================

                response = client.post(
                    "/webhook/comment",
                    json=make_comment("AUTH_TEST")
                )

                assert response.status_code == 401

                print("01. Authentication Required: PASS")


                # ==================================
                # 2. Invalid Authentication
                # ==================================

                response = client.get(
                    "/api/comments",
                    headers={
                        "X-Webhook-Token": "invalid"
                    }
                )

                assert response.status_code == 401

                print("02. Invalid Token Rejection: PASS")


                # ==================================
                # 3. Default Settings
                # ==================================

                response = client.get(
                    "/api/settings",
                    headers=HEADERS
                )

                assert response.status_code == 200

                assert (
                    response.json()["auto_reply_enabled"]
                    is True
                )

                print("03. Default Settings: PASS")


                # ==================================
                # 4. Asynchronous Comment Reception
                # ==================================

                with patch(
                    MOCK_TARGET,
                    return_value=MOCK_RESPONSE
                ) as agent:

                    response = client.post(
                        "/webhook/comment",
                        headers=HEADERS,
                        json=make_comment("TEST_001")
                    )

                    assert response.status_code == 202

                    assert (
                        response.json()["status"]
                        == "pending"
                    )

                    assert (
                        response.json()["duplicate"]
                        is False
                    )

                    agent.assert_called_once()

                print("04. Comment Reception HTTP 202: PASS")


                # ==================================
                # 5. Completed Comment Detail
                # ==================================

                response = client.get(
                    "/api/comments/TEST_001",
                    headers=HEADERS
                )

                assert response.status_code == 200

                detail = response.json()

                assert detail["status"] == "completed"

                assert "1.09g" in detail["reply"]

                assert detail["citations"] == ["S1"]

                print("05. Completed Comment Detail: PASS")


                # ==================================
                # 6. Duplicate Prevention
                # ==================================

                with patch(MOCK_TARGET) as agent:

                    response = client.post(
                        "/webhook/comment",
                        headers=HEADERS,
                        json=make_comment("TEST_001")
                    )

                    assert response.status_code == 202

                    assert (
                        response.json()["duplicate"]
                        is True
                    )

                    agent.assert_not_called()

                print("06. Duplicate Prevention: PASS")


                # ==================================
                # 7. Comment ID Conflict
                # ==================================

                response = client.post(
                    "/webhook/comment",
                    headers=HEADERS,
                    json=make_comment(
                        "TEST_001",
                        "Different comment"
                    )
                )

                assert response.status_code == 409

                print("07. Comment Conflict: PASS")


                # ==================================
                # 8. Invalid Input
                # ==================================

                response = client.post(
                    "/webhook/comment",
                    headers=HEADERS,
                    json={
                        "comment_id": "",
                        "comment": ""
                    }
                )

                assert response.status_code == 422

                print("08. Invalid Input Rejection: PASS")


                # ==================================
                # 9. Comment List
                # ==================================

                response = client.get(
                    "/api/comments",
                    headers=HEADERS
                )

                assert response.status_code == 200

                assert response.json()["total"] == 1

                print("09. Comment List: PASS")


                # ==================================
                # 10. Missing Comment
                # ==================================

                response = client.get(
                    "/api/comments/NOT_FOUND",
                    headers=HEADERS
                )

                assert response.status_code == 404

                print("10. Missing Comment Rejection: PASS")


                # ==================================
                # 11. Disable Auto Reply
                # ==================================

                response = client.patch(
                    "/api/settings",
                    headers=HEADERS,
                    json={
                        "auto_reply_enabled": False,
                        "reply_tone": "friendly",
                        "max_retries": 1
                    }
                )

                assert response.status_code == 200

                assert (
                    response.json()["auto_reply_enabled"]
                    is False
                )

                print("11. Settings Update: PASS")


                # ==================================
                # 12. Skipped Comment
                # ==================================

                with patch(MOCK_TARGET) as agent:

                    response = client.post(
                        "/webhook/comment",
                        headers=HEADERS,
                        json=make_comment("TEST_002")
                    )

                    assert response.status_code == 202

                    assert (
                        response.json()["status"]
                        == "skipped"
                    )

                    agent.assert_not_called()

                print("12. Disabled Auto Reply: PASS")


                # ==================================
                # 13. Invalid Settings
                # ==================================

                response = client.patch(
                    "/api/settings",
                    headers=HEADERS,
                    json={
                        "max_retries": 10
                    }
                )

                assert response.status_code == 422

                print("13. Invalid Settings Rejection: PASS")


                # ==================================
                # 14. Re-enable Auto Reply
                # ==================================

                response = client.patch(
                    "/api/settings",
                    headers=HEADERS,
                    json={
                        "auto_reply_enabled": True
                    }
                )

                assert response.status_code == 200

                assert (
                    response.json()["auto_reply_enabled"]
                    is True
                )

                print("14. Enable Auto Reply: PASS")


                # ==================================
                # 15. Agent Failure
                # ==================================

                with patch(
                    MOCK_TARGET,
                    side_effect=RuntimeError(
                        "PRIVATE_TEST_ERROR"
                    )
                ):

                    response = client.post(
                        "/webhook/comment",
                        headers=HEADERS,
                        json=make_comment("TEST_003")
                    )

                    assert response.status_code == 202

                response = client.get(
                    "/api/comments/TEST_003",
                    headers=HEADERS
                )

                assert response.status_code == 200

                assert (
                    response.json()["status"]
                    == "failed"
                )

                assert (
                    "PRIVATE_TEST_ERROR"
                    not in response.json()["error_message"]
                )

                print("15. Agent Failure Handling: PASS")


                # ==================================
                # 16. Manual Retry
                # ==================================

                with patch(
                    MOCK_TARGET,
                    return_value=MOCK_RESPONSE
                ) as agent:

                    response = client.post(
                        "/api/comments/TEST_003/retry",
                        headers=HEADERS
                    )

                    assert response.status_code == 202

                    assert response.json()["retry_count"] == 1

                    agent.assert_called_once()

                response = client.get(
                    "/api/comments/TEST_003",
                    headers=HEADERS
                )

                assert response.json()["status"] == "completed"

                assert response.json()["reply_tone"] == "friendly"

                print("16. Manual Retry: PASS")


                # ==================================
                # 17. Invalid Retry
                # ==================================

                response = client.post(
                    "/api/comments/TEST_001/retry",
                    headers=HEADERS
                )

                assert response.status_code == 409

                print("17. Invalid Retry Rejection: PASS")


                # ==================================
                # 18. Filtering and Pagination
                # ==================================

                response = client.get(
                    "/api/comments",
                    headers=HEADERS,
                    params={
                        "status": "completed",
                        "limit": 1
                    }
                )

                assert response.status_code == 200

                assert response.json()["total"] == 2

                assert response.json()["returned_count"] == 1

                print("18. Filtering and Pagination: PASS")


                # ==================================
                # 19. Comment Statistics
                # ==================================

                response = client.get(
                    "/api/comments/statistics",
                    headers=HEADERS
                )

                assert response.status_code == 200

                statistics = response.json()

                assert statistics["total"] == 3

                assert (
                    statistics["status_counts"]["completed"]
                    == 2
                )

                assert (
                    statistics["status_counts"]["skipped"]
                    == 1
                )

                print("19. Comment Statistics: PASS")


                # ==================================
                # 20. Management API Authentication
                # ==================================

                protected_routes = [
                    ("GET", "/api/comments"),
                    ("GET", "/api/comments/statistics"),
                    ("GET", "/api/comments/TEST_001"),
                    ("GET", "/api/settings"),
                    ("PATCH", "/api/settings"),
                    ("POST", "/api/comments/TEST_001/retry")
                ]

                for method, path in protected_routes:

                    kwargs = {}

                    if method == "PATCH":

                        kwargs["json"] = {
                            "auto_reply_enabled": False
                        }

                    response = client.request(
                        method,
                        path,
                        **kwargs
                    )

                    assert response.status_code == 401, (
                        method,
                        path,
                        response.status_code
                    )

                print("20. Management API Authentication: PASS")


                # ==================================
                # 21. API Registration
                # ==================================

                schema = client.get(
                    "/openapi.json"
                ).json()

                paths = schema["paths"]

                assert len(paths) == 21

                assert "get" in paths["/api/settings"]

                assert "patch" in paths["/api/settings"]

                assert (
                    "/api/v1/webhook/comment"
                    in paths
                )

                print("21. API Registration: PASS")


            # ======================================
            # 22. Database Persistence
            # ======================================

            with TestClient(app) as client:

                response = client.get(
                    "/api/comments/TEST_001",
                    headers=HEADERS
                )

                assert response.status_code == 200

                assert (
                    response.json()["status"]
                    == "completed"
                )

                response = client.get(
                    "/api/settings",
                    headers=HEADERS
                )

                assert (
                    response.json()["reply_tone"]
                    == "friendly"
                )

                print("22. Database Persistence: PASS")


    print("\n" + "=" * 75)
    print("Passed Tests: 22/22")
    print("API Paths: 21")
    print("Additional Gemini API Requests: 0")
    print("Actual Database Modified: False")
    print("COMMENT MANAGEMENT API: PASS")
    print("=" * 75)


if __name__ == "__main__":

    test_comment_management()
