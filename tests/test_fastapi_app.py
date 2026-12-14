
import json

from fastapi.testclient import (
    TestClient
)

from backend.main import (
    app,
    APP_VERSION
)


def test_fastapi_app():

    print("=" * 70)

    print(
        "FOOD DETECTIVE - FASTAPI TEST"
    )

    print("=" * 70)

    with TestClient(app) as client:

        # ======================================
        # 1. Root Endpoint
        # ======================================

        response = client.get("/")

        assert response.status_code == 200

        data = response.json()

        assert (
            data["project"]
            == "FOOD DETECTIVE"
        )

        assert (
            data["version"]
            == APP_VERSION
        )

        assert data["status"] == "running"

        print("\n[ROOT ENDPOINT]")

        print(
            json.dumps(
                data,
                ensure_ascii=False,
                indent=4
            )
        )

        print("Root Endpoint: PASS")

        # ======================================
        # 2. Health Check
        # ======================================

        response = client.get("/health")

        assert response.status_code == 200

        data = response.json()

        assert data["status"] == "healthy"

        assert data["device"] == "cpu"

        assert isinstance(
            data["gemini_configured"],
            bool
        )

        assert data["timestamp"]

        print("\n[HEALTH CHECK]")

        print(
            json.dumps(
                data,
                ensure_ascii=False,
                indent=4
            )
        )

        print("Health Check: PASS")

        # ======================================
        # 3. OpenAPI Schema
        # ======================================

        response = client.get(
            "/openapi.json"
        )

        assert response.status_code == 200

        schema = response.json()

        assert "openapi" in schema

        assert "paths" in schema

        assert "/" in schema["paths"]

        assert "/health" in schema["paths"]

        print("OpenAPI Schema: PASS")

        # ======================================
        # 4. Swagger UI
        # ======================================

        response = client.get("/docs")

        assert response.status_code == 200

        assert "Swagger UI" in response.text

        print("Swagger UI: PASS")

        # ======================================
        # 5. ReDoc
        # ======================================

        response = client.get("/redoc")

        assert response.status_code == 200

        print("ReDoc: PASS")

        # ======================================
        # 6. Invalid Endpoint
        # ======================================

        response = client.get(
            "/unknown-endpoint"
        )

        assert response.status_code == 404

        print("Invalid Endpoint: PASS")

    print("\n" + "=" * 70)

    print("Additional Gemini API Requests: 0")

    print("FASTAPI APPLICATION: PASS")

    print("=" * 70)


if __name__ == "__main__":

    test_fastapi_app()
