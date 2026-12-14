
import math

from unittest.mock import patch

from fastapi.testclient import (
    TestClient
)

from backend.main import app

from backend.core.config import (
    PROJECT_ROOT
)


FOOD101_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "food-101"
    / "images"
)


BASIC_NUTRITION = {
    "energy": 89.0,
    "protein": 1.09,
    "fat": 0.33,
    "carbohydrate": 22.84,
    "sodium": 1.0
}


def load_sample_image():

    files = sorted(
        (FOOD101_DIR / "pizza").glob("*.jpg")
    )

    if not files:

        raise FileNotFoundError(
            "Food-101 pizza sample not found."
        )

    image_path = files[0]

    return (
        image_path.name,
        image_path.read_bytes()
    )


def test_ai_api():

    print("=" * 70)

    print("FOOD DETECTIVE - AI API TEST")

    print("=" * 70)

    filename, image_bytes = load_sample_image()

    def image_file():

        return {
            "file": (
                filename,
                image_bytes,
                "image/jpeg"
            )
        }

    with TestClient(app) as client:

        # ======================================
        # 1. Actual ResNet-18 Inference
        # ======================================

        response = client.post(

            "/api/v1/images/classify",

            files=image_file(),

            data={"top_k": "3"}
        )

        assert response.status_code == 200, (
            response.text
        )

        data = response.json()

        assert data["status"] == "success"

        assert len(
            data["top_predictions"]
        ) == 3

        assert isinstance(
            data["accepted"],
            bool
        )

        assert 0 <= data["confidence"] <= 1

        print(
            "Predicted Class:",
            data["predicted_class"]
        )

        print("ResNet-18 API: PASS")

        # ======================================
        # 2. Actual YOLOv8n Inference
        # ======================================

        response = client.post(

            "/api/v1/images/detect",

            files=image_file(),

            data={

                "confidence": "0.25",

                "iou": "0.45",

                "include_utensils": "true"
            }
        )

        assert response.status_code == 200, (
            response.text
        )

        data = response.json()

        assert data["status"] == "success"

        assert (

            data["total_count"]

            == data["food_count"]
            + data["utensil_count"]
        )

        assert (

            len(data["detections"])

            == data["total_count"]
        )

        print(
            "Detected Objects:",
            data["total_count"]
        )

        print("YOLOv8n API: PASS")

        # ======================================
        # 3. Invalid Image
        # ======================================

        response = client.post(

            "/api/v1/images/classify",

            files={

                "file": (
                    "invalid.jpg",

                    b"invalid_image",

                    "image/jpeg"
                )
            }
        )

        assert response.status_code == 422, (
            response.text
        )

        print("Invalid Image Rejection: PASS")

        # ======================================
        # 4. Invalid Content Type
        # ======================================

        response = client.post(

            "/api/v1/images/classify",

            files={

                "file": (
                    "sample.txt",

                    b"sample",

                    "text/plain"
                )
            }
        )

        assert response.status_code == 415

        print("Content Type Validation: PASS")

        # ======================================
        # 5. Empty Image
        # ======================================

        response = client.post(

            "/api/v1/images/classify",

            files={

                "file": (
                    "empty.jpg",

                    b"",

                    "image/jpeg"
                )
            }
        )

        assert response.status_code == 422

        print("Empty Image Rejection: PASS")

        # ======================================
        # 6. Oversized Image
        # ======================================

        response = client.post(

            "/api/v1/images/classify",

            files={

                "file": (
                    "large.jpg",

                    b"x" * (10 * 1024 * 1024 + 1),

                    "image/jpeg"
                )
            }
        )

        assert response.status_code == 413

        print("Image Size Validation: PASS")

        # ======================================
        # 7. Invalid Top-K
        # ======================================

        response = client.post(

            "/api/v1/images/classify",

            files=image_file(),

            data={"top_k": "10"}
        )

        assert response.status_code == 422

        print("Top-K Validation: PASS")

        # ======================================
        # 8. Invalid Detection Threshold
        # ======================================

        response = client.post(

            "/api/v1/images/detect",

            files=image_file(),

            data={"confidence": "1.5"}
        )

        assert response.status_code == 422

        print("Detection Threshold Validation: PASS")

        # ======================================
        # 9. RAG Mock Integration
        # ======================================

        mock_rag = {

            "status": "answered",

            "answer": "Mock RAG answer [S1]",

            "citations": ["S1"],

            "validation_passed": True
        }

        with patch(

            "backend.routers.rag.run_rag",

            return_value=mock_rag

        ) as mocked:

            response = client.post(

                "/api/v1/rag/query",

                json={
                    "question": "식품 안전성이란?"
                }
            )

            assert response.status_code == 200

            assert response.json() == mock_rag

            mocked.assert_called_once_with(
                "식품 안전성이란?"
            )

        print("RAG API Integration: PASS")

        # ======================================
        # 10. RAG Empty Question
        # ======================================

        response = client.post(

            "/api/v1/rag/query",

            json={"question": "   "}
        )

        assert response.status_code == 422

        print("RAG Input Validation: PASS")

        # ======================================
        # 11. RAG Abstention
        # ======================================

        with patch(

            "backend.routers.rag.run_rag",

            return_value={

                "status": "insufficient_evidence",

                "answer": "확인된 근거가 부족합니다.",

                "citations": []
            }

        ):

            response = client.post(

                "/api/v1/rag/query",

                json={
                    "question": "확인되지 않은 식품"
                }
            )

            assert response.status_code == 200

            assert (

                response.json()["status"]

                == "insufficient_evidence"
            )

        print("RAG Abstention Handling: PASS")

        # ======================================
        # 12. RAG Generation Error
        # ======================================

        with patch(

            "backend.routers.rag.run_rag",

            return_value={
                "status": "generation_error"
            }

        ):

            response = client.post(

                "/api/v1/rag/query",

                json={
                    "question": "식품 조사"
                }
            )

            assert response.status_code == 502

        print("RAG Error Handling: PASS")

        # ======================================
        # 13. Agent Text Mock Integration
        # ======================================

        with patch(

            "backend.routers.agent.run_food_agent",

            return_value={

                "status": "success",

                "answer": "Mock Agent answer",

                "execution_type": "gemini_tools"
            }

        ) as mocked:

            response = client.post(

                "/api/v1/agent/query",

                json={
                    "question": "바나나의 영양성분은?"
                }
            )

            assert response.status_code == 200

            assert (

                response.json()["status"]

                == "success"
            )

            mocked.assert_called_once_with(

                question="바나나의 영양성분은?",

                nutrition=None,

                mode="basic"
            )

        print("Text Agent API: PASS")

        # ======================================
        # 14. Actual Agent ML Inference
        # ======================================

        response = client.post(

            "/api/v1/agent/query",

            json={

                "mode": "basic",

                "nutrition": BASIC_NUTRITION
            }
        )

        assert response.status_code == 200, (
            response.text
        )

        data = response.json()

        assert data["status"] == "success"

        assert data["execution_type"] == "local_ml"

        assert data["agent_llm_calls"] == 0

        assert math.isclose(

            sum(
                data["result"]["probabilities"].values()
            ),

            1.0,

            abs_tol=1e-6
        )

        print("Agent ML API: PASS")

        # ======================================
        # 15. Actual Image Agent Inference
        # ======================================

        response = client.post(

            "/api/v1/agent/image",

            files=image_file(),

            data={

                "question": "음식 종류를 분류해줘",

                "top_k": "3"
            }
        )

        assert response.status_code == 200, (
            response.text
        )

        data = response.json()

        assert data["status"] == "success"

        assert (

            data["execution_type"]

            == "local_classification"
        )

        assert data["agent_llm_calls"] == 0

        print("Image Agent Classification: PASS")

        # ======================================
        # 16. Image Agent Detection
        # ======================================

        response = client.post(

            "/api/v1/agent/image",

            files=image_file(),

            data={
                "question": "음식 객체를 탐지해줘"
            }
        )

        assert response.status_code == 200, (
            response.text
        )

        data = response.json()

        assert data["status"] == "success"

        assert (

            data["execution_type"]

            == "local_detection"
        )

        assert data["agent_llm_calls"] == 0

        print("Image Agent Detection: PASS")

        # ======================================
        # 17. Image Task Selection
        # ======================================

        response = client.post(

            "/api/v1/agent/image",

            files=image_file()
        )

        assert response.status_code == 200

        assert (

            response.json()["status"]

            == "selection_required"
        )

        print("Image Task Selection API: PASS")

        # ======================================
        # 18. Empty Agent Input
        # ======================================

        response = client.post(

            "/api/v1/agent/query",

            json={}
        )

        assert response.status_code == 422

        print("Empty Agent Input Rejection: PASS")

        # ======================================
        # 19. OpenAPI Registration
        # ======================================

        response = client.get("/openapi.json")

        assert response.status_code == 200

        paths = response.json()["paths"]

        expected_paths = {

            "/",

            "/health",

            "/api/v1/models",

            "/api/v1/models/{model_name}",

            "/api/v1/nutrition/search",

            "/api/v1/nutrition/predict",

            "/api/v1/nutrition/{food_id}",

            "/api/v1/recalls/search",

            "/api/v1/recalls/statistics",

            "/api/v1/images/classify",

            "/api/v1/images/detect",

            "/api/v1/rag/query",

            "/api/v1/agent/query",

            "/api/v1/agent/image"
        }

        assert expected_paths.issubset(
            set(paths)
        )

        print("OpenAPI Registration: PASS")

        print("\nTotal API Paths:", len(paths))

    print("\n" + "=" * 70)

    print("Additional Gemini API Requests: 0")

    print("AI API INTEGRATION: PASS")

    print("=" * 70)


if __name__ == "__main__":

    test_ai_api()
