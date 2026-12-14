
import os

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.main import app

from backend.core.security import (
    RATE_LIMITER,
    rate_limit_middleware,
    security_headers_middleware,
    build_request_rules
)

from starlette.requests import Request


# ==================================================
# 1. Test Configuration
# ==================================================

TEST_TOKEN = "security-test-token-not-for-production"

HEADERS = {
    "X-Webhook-Token": TEST_TOKEN
}


# ==================================================
# 2. Mock Request
# ==================================================

def make_request(
    path,
    method="POST",
    client_ip="127.0.0.1"
):

    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "root_path": "",
        "scheme": "http",
        "headers": [],
        "query_string": b"",
        "client": (client_ip, 12345),
        "server": ("testserver", 80)
    }

    return Request(scope)


# ==================================================
# 3. Isolated Middleware Test App
# ==================================================

def create_test_app():

    test_app = FastAPI()

    test_app.middleware("http")(
        rate_limit_middleware
    )

    test_app.middleware("http")(
        security_headers_middleware
    )

    @test_app.post("/api/v1/rag/query")
    def mock_rag():

        return {
            "status": "success"
        }

    @test_app.post("/api/v1/agent/query")
    def mock_agent():

        return {
            "status": "success"
        }

    @test_app.get("/api/comments")
    def mock_comments():

        return {
            "results": []
        }

    @test_app.get("/health")
    def mock_health():

        return {
            "status": "healthy"
        }

    return test_app


# ==================================================
# 4. Main Security Test
# ==================================================

def test_security():

    print("=" * 75)

    print(
        "FOOD DETECTIVE - "
        "SECURITY INTEGRATION TEST"
    )

    print("=" * 75)

    RATE_LIMITER.reset()

    try:

        with patch.dict(
            os.environ,
            {
                "FOOD_DETECTIVE_RATE_LIMIT_ENABLED":
                    "true"
            }
        ):

            # ======================================
            # 1. Endpoint Rules
            # ======================================

            rules = build_request_rules(

                make_request(
                    "/api/v1/rag/query"
                )
            )

            assert len(rules) == 4

            assert rules[0].limit == 5

            assert [
                rule.limit
                for rule in rules[1:]
            ] == [10, 60, 100]

            print(
                "01. AI Endpoint Rules: PASS"
            )


            # ======================================
            # 2. Retry Rules
            # ======================================

            rules = build_request_rules(

                make_request(
                    "/api/comments/TEST/retry"
                )
            )

            assert len(rules) == 4

            assert rules[0].limit == 3

            print(
                "02. Retry Endpoint Rules: PASS"
            )


            # ======================================
            # 3. Local Model Rules
            # ======================================

            rules = build_request_rules(

                make_request(
                    "/api/v1/images/classify"
                )
            )

            assert len(rules) == 1

            assert rules[0].limit == 20

            print(
                "03. Local Model Rules: PASS"
            )


            # ======================================
            # 4. General API Rules
            # ======================================

            rules = build_request_rules(

                make_request(

                    "/api/v1/nutrition/search",

                    method="GET"
                )
            )

            assert len(rules) == 1

            assert rules[0].limit == 60

            print(
                "04. General API Rules: PASS"
            )


            # ======================================
            # 5. Exempt Endpoints
            # ======================================

            for path in [

                "/",

                "/health",

                "/docs",

                "/redoc",

                "/openapi.json"
            ]:

                assert build_request_rules(

                    make_request(
                        path,
                        method="GET"
                    )

                ) == []

            print(
                "05. Exempt Endpoints: PASS"
            )


            # ======================================
            # 6. HTTP Security Headers
            # ======================================

            test_app = create_test_app()

            with TestClient(test_app) as client:

                response = client.get(
                    "/health"
                )

                assert response.status_code == 200

                assert response.headers[
                    "X-Content-Type-Options"
                ] == "nosniff"

                assert response.headers[
                    "X-Frame-Options"
                ] == "DENY"

                assert response.headers[
                    "Referrer-Policy"
                ] == "no-referrer"

                print(
                    "06. Security Headers: PASS"
                )


                # ==================================
                # 7. Sensitive Response Cache Policy
                # ==================================

                response = client.get(
                    "/api/comments"
                )

                assert response.headers[
                    "Cache-Control"
                ] == "no-store"

                print(
                    "07. Sensitive Cache Policy: PASS"
                )


                # ==================================
                # 8. Endpoint Rate Limit
                # ==================================

                RATE_LIMITER.reset()

                for _ in range(5):

                    response = client.post(
                        "/api/v1/rag/query"
                    )

                    assert response.status_code == 200

                response = client.post(
                    "/api/v1/rag/query"
                )

                assert response.status_code == 429

                print(
                    "08. HTTP 429 Rate Limit: PASS"
                )


                # ==================================
                # 9. Retry-After Header
                # ==================================

                retry_after = int(
                    response.headers["Retry-After"]
                )

                assert 1 <= retry_after <= 60

                assert (
                    response.json()["retry_after"]
                    == retry_after
                )

                print(
                    "09. Retry-After Header: PASS"
                )


                # ==================================
                # 10. Rejected Response Security
                # ==================================

                assert response.headers[
                    "X-Content-Type-Options"
                ] == "nosniff"

                assert response.headers[
                    "Cache-Control"
                ] == "no-store"

                print(
                    "10. Rejection Security Headers: PASS"
                )


                # ==================================
                # 11. Global AI Rate Limit
                # ==================================

                RATE_LIMITER.reset()

                with patch(
                    "backend.core.security."
                    "GLOBAL_AI_MINUTE_LIMIT",
                    3
                ):

                    for path in [

                        "/api/v1/rag/query",

                        "/api/v1/agent/query",

                        "/api/v1/rag/query"
                    ]:

                        response = client.post(path)

                        assert (
                            response.status_code
                            == 200
                        )

                    response = client.post(
                        "/api/v1/agent/query"
                    )

                    assert response.status_code == 429

                print(
                    "11. Global AI Rate Limit: PASS"
                )


                # ==================================
                # 12. Forwarded Header Protection
                # ==================================

                RATE_LIMITER.reset()

                for index in range(5):

                    response = client.post(

                        "/api/v1/rag/query",

                        headers={
                            "X-Forwarded-For":
                                f"192.0.2.{index + 1}"
                        }
                    )

                    assert response.status_code == 200

                response = client.post(

                    "/api/v1/rag/query",

                    headers={
                        "X-Forwarded-For":
                            "198.51.100.10"
                    }
                )

                assert response.status_code == 429

                print(
                    "12. Forwarded Header Protection: PASS"
                )


                # ==================================
                # 13. Test Mode Configuration
                # ==================================

                with patch.dict(
                    os.environ,
                    {
                        "FOOD_DETECTIVE_RATE_LIMIT_ENABLED":
                            "false"
                    }
                ):

                    response = client.post(
                        "/api/v1/rag/query"
                    )

                    assert response.status_code == 200

                    assert response.headers[
                        "X-Content-Type-Options"
                    ] == "nosniff"

                print(
                    "13. Test Mode Configuration: PASS"
                )


            # ======================================
            # 14. Actual FastAPI App Registration
            # ======================================

            RATE_LIMITER.reset()

            with TemporaryDirectory() as directory:

                database_path = str(

                    Path(directory)

                    / "security_test.sqlite3"
                )

                with patch.dict(
                    os.environ,
                    {
                        "FOOD_DETECTIVE_DATABASE_PATH":
                            database_path,

                        "WEBHOOK_SECRET":
                            TEST_TOKEN
                    }
                ):

                    with TestClient(app) as client:

                        response = client.get(
                            "/health"
                        )

                        assert response.status_code == 200

                        assert response.headers[
                            "X-Content-Type-Options"
                        ] == "nosniff"

                        assert response.headers[
                            "X-Frame-Options"
                        ] == "DENY"

                        print(
                            "14. Actual App Middleware: PASS"
                        )


                        # ==========================
                        # 15. Authentication Retained
                        # ==========================

                        response = client.get(
                            "/api/comments"
                        )

                        assert response.status_code == 401

                        response = client.get(

                            "/api/comments",

                            headers=HEADERS
                        )

                        assert response.status_code == 200

                        assert response.headers[
                            "Cache-Control"
                        ] == "no-store"

                        print(
                            "15. Authentication Retained: PASS"
                        )


                        # ==========================
                        # 16. Actual App Rate Limit
                        # ==========================

                        RATE_LIMITER.reset()

                        # Invalid payloads do not invoke
                        # the Gemini model.

                        for _ in range(5):

                            response = client.post(

                                "/api/v1/rag/query",

                                json={}
                            )

                            assert (
                                response.status_code
                                == 422
                            )

                        response = client.post(

                            "/api/v1/rag/query",

                            json={}
                        )

                        assert response.status_code == 429

                        print(
                            "16. Actual App Rate Limit: PASS"
                        )


                        # ==========================
                        # 17. API Path Preservation
                        # ==========================

                        response = client.get(
                            "/openapi.json"
                        )

                        paths = response.json()[
                            "paths"
                        ]

                        assert len(paths) == 21

                        print(
                            "17. API Path Preservation: PASS"
                        )

    finally:

        RATE_LIMITER.reset()


    print("\n" + "=" * 75)

    print("Passed Tests: 17/17")

    print("API Paths: 21")

    print("Additional Gemini API Requests: 0")

    print("SECURITY INTEGRATION TEST: PASS")

    print("=" * 75)


if __name__ == "__main__":

    test_security()
