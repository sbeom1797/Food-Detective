
import os

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import app

from backend.core.security import RATE_LIMITER


TEST_TOKEN = "legacy-security-test-token"

HEADERS = {
    "X-Webhook-Token": TEST_TOKEN
}

PAYLOAD = {
    "comment_id": "LEGACY_SECURITY_TEST",
    "platform": "local",
    "author": "test_user",
    "comment": "Banana nutrition"
}


MOCK_TARGET = (
    "backend.services."
    "comment_processing_service.run_food_agent"
)


MOCK_RESPONSE = {
    "status": "success",
    "answer": "Test nutrition reply",
    "intent": "nutrition_lookup",
    "execution_type": "test",
    "limitations": []
}


def test_legacy_webhook_security():

    print("=" * 75)
    print("FOOD DETECTIVE - LEGACY WEBHOOK SECURITY")
    print("=" * 75)

    RATE_LIMITER.reset()

    try:

        with TemporaryDirectory() as directory:

            environment = {
                "FOOD_DETECTIVE_DATABASE_PATH": str(
                    Path(directory) / "test.sqlite3"
                ),

                "WEBHOOK_SECRET": TEST_TOKEN,

                "FOOD_DETECTIVE_RATE_LIMIT_ENABLED":
                    "false",

                "FOOD_DETECTIVE_LEGACY_WEBHOOK_ENABLED":
                    "false"
            }

            with patch.dict(os.environ, environment):

                with TestClient(app) as client:

                    # 1. Legacy endpoint blocked

                    response = client.post(

                        "/api/v1/webhook/comment",

                        headers=HEADERS,

                        json=PAYLOAD
                    )

                    assert response.status_code == 410

                    assert (
                        response.json()["detail"]["replacement"]
                        == "/webhook/comment"
                    )

                    print("01. Legacy Webhook Disabled: PASS")


                    # 2. New endpoint remains available

                    with patch(
                        MOCK_TARGET,
                        return_value=MOCK_RESPONSE
                    ) as agent:

                        response = client.post(

                            "/webhook/comment",

                            headers=HEADERS,

                            json=PAYLOAD
                        )

                        assert response.status_code == 202

                        agent.assert_called_once()

                    print("02. Async Webhook Available: PASS")


                    # 3. SQLite result

                    response = client.get(

                        "/api/comments/LEGACY_SECURITY_TEST",

                        headers=HEADERS
                    )

                    assert response.status_code == 200

                    assert response.json()["status"] == (
                        "completed"
                    )

                    print("03. SQLite Result Storage: PASS")


                    # 4. Settings remain available

                    response = client.patch(

                        "/api/settings",

                        headers=HEADERS,

                        json={
                            "auto_reply_enabled": False
                        }
                    )

                    assert response.status_code == 200

                    assert (
                        response.json()["auto_reply_enabled"]
                        is False
                    )

                    print("04. Settings API Available: PASS")


                    # 5. Legacy bypass prevention

                    response = client.post(

                        "/api/v1/webhook/comment",

                        headers=HEADERS,

                        json=PAYLOAD
                    )

                    assert response.status_code == 410

                    print("05. Settings Bypass Prevention: PASS")


                    # 6. Disabled auto reply

                    skipped_payload = {
                        **PAYLOAD,

                        "comment_id":
                            "LEGACY_SECURITY_SKIPPED"
                    }

                    with patch(MOCK_TARGET) as agent:

                        response = client.post(

                            "/webhook/comment",

                            headers=HEADERS,

                            json=skipped_payload
                        )

                        assert response.status_code == 202

                        assert response.json()["status"] == (
                            "skipped"
                        )

                        agent.assert_not_called()

                    print("06. Disabled Auto Reply: PASS")


                    # 7. Authentication retained

                    response = client.get(
                        "/api/comments"
                    )

                    assert response.status_code == 401

                    print("07. Authentication Retained: PASS")


                    # 8. API path preservation

                    response = client.get(
                        "/openapi.json"
                    )

                    paths = response.json()["paths"]

                    assert len(paths) == 21

                    assert "/webhook/comment" in paths

                    assert (
                        "/api/v1/webhook/comment"
                        in paths
                    )

                    print("08. API Path Preservation: PASS")

    finally:

        RATE_LIMITER.reset()


    print("\n" + "=" * 75)

    print("Passed Tests: 8/8")

    print("API Paths: 21")

    print("Additional Gemini API Requests: 0")

    print("LEGACY WEBHOOK SECURITY: PASS")

    print("=" * 75)


if __name__ == "__main__":

    test_legacy_webhook_security()
