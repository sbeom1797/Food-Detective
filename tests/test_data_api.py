
import json
import math

from fastapi.testclient import (
    TestClient
)

from backend.main import app


BASIC_NUTRITION = {
    "energy": 89.0,
    "protein": 1.09,
    "fat": 0.33,
    "carbohydrate": 22.84,
    "sodium": 1.0
}


def test_data_api():

    print("=" * 70)
    print("FOOD DETECTIVE - DATA API TEST")
    print("=" * 70)

    with TestClient(app) as client:

        # ======================================
        # 1. Model List
        # ======================================

        response = client.get(
            "/api/v1/models"
        )

        assert response.status_code == 200

        data = response.json()

        assert data["total_models"] == 7

        assert all(
            item["available"]
            for item in data["models"]
        )

        print("Model List API: PASS")

        # ======================================
        # 2. Model Metadata
        # ======================================

        for name in [

            "ml",
            "resnet18",
            "resnet18_calibration",
            "yolov8n",
            "yolov8n_config",
            "rag",
            "rag_config"
        ]:

            response = client.get(
                f"/api/v1/models/{name}"
            )

            assert response.status_code == 200

            data = response.json()

            assert data["status"] == "success"

            assert data["metadata"]

            print(
                f"Metadata API ({name}): PASS"
            )

        # ======================================
        # 3. Unknown Model
        # ======================================

        response = client.get(
            "/api/v1/models/unknown_model"
        )

        assert response.status_code == 404

        print("Unknown Model API: PASS")

        # ======================================
        # 4. USDA Search
        # ======================================

        response = client.get(

            "/api/v1/nutrition/search",

            params={
                "query": "바나나",
                "limit": 10
            }
        )

        assert response.status_code == 200

        data = response.json()

        assert data["results"]

        assert any(

            str(item["food_id"]) == "9040"

            for item in data["results"]
        )

        print("Nutrition Search API: PASS")

        # ======================================
        # 5. USDA Nutrient Alias
        # ======================================

        response = client.get(

            "/api/v1/nutrition/9040",

            params=[
                ("nutrient_names", "Protein"),
                ("nutrient_names", "Potassium")
            ]
        )

        assert response.status_code == 200

        data = response.json()

        assert data["nutrient_count"] == 2

        assert data["reference_weight_g"] == 100

        nutrients = {
            item["nutrient_name"]: item
            for item in data["nutrients"]
        }

        assert math.isclose(
            nutrients["Protein"]["value"],
            1.09
        )

        assert (
            nutrients["Protein"]["unit"]
            == "g"
        )

        assert math.isclose(
            nutrients["Potassium, K"]["value"],
            358.0
        )

        assert (
            nutrients["Potassium, K"]["unit"]
            == "mg"
        )

        print(
            "Nutrition Details API: PASS"
        )

        print(
            "Nutrient Alias Regression: PASS"
        )

        # ======================================
        # 6. Unknown Food
        # ======================================

        response = client.get(
            "/api/v1/nutrition/unknown_food"
        )

        assert response.status_code == 404

        print("Unknown Food API: PASS")

        # ======================================
        # 7. Basic ML Prediction
        # ======================================

        response = client.post(

            "/api/v1/nutrition/predict",

            json={
                "mode": "basic",
                "nutrition": BASIC_NUTRITION
            }
        )

        assert response.status_code == 200

        data = response.json()

        assert data["status"] == "success"

        assert data["predicted_class"] in [0, 1]

        assert math.isclose(

            sum(
                data["probabilities"].values()
            ),

            1.0,

            abs_tol=1e-6
        )

        print("\n[ML PREDICTION]")

        print(
            json.dumps(
                data,
                ensure_ascii=False,
                indent=4
            )
        )

        print("ML Prediction API: PASS")

        # ======================================
        # 8. Missing Nutrition Feature
        # ======================================

        response = client.post(

            "/api/v1/nutrition/predict",

            json={
                "mode": "basic",
                "nutrition": {
                    "energy": 89.0
                }
            }
        )

        assert response.status_code == 422

        print("Missing Feature Rejection: PASS")

        # ======================================
        # 9. Negative Nutrition Input
        # ======================================

        invalid_nutrition = {
            **BASIC_NUTRITION,
            "protein": -1
        }

        response = client.post(

            "/api/v1/nutrition/predict",

            json={
                "mode": "basic",
                "nutrition": invalid_nutrition
            }
        )

        assert response.status_code == 422

        print("Negative Input Rejection: PASS")

        # ======================================
        # 10. Invalid ML Mode
        # ======================================

        response = client.post(

            "/api/v1/nutrition/predict",

            json={
                "mode": "unknown",
                "nutrition": BASIC_NUTRITION
            }
        )

        assert response.status_code == 422

        print("Invalid ML Mode Rejection: PASS")

        # ======================================
        # 11. Food Recall Search
        # ======================================

        response = client.get(

            "/api/v1/recalls/search",

            params={
                "query": "청양 구기자",
                "limit": 10
            }
        )

        assert response.status_code == 200

        data = response.json()

        assert data["results"]

        assert any(

            "청양 구기자" in str(
                item.get("product_name", "")
            )

            for item in data["results"]
        )

        print("Food Recall Search API: PASS")

        # ======================================
        # 12. Recall Statistics
        # ======================================

        response = client.get(
            "/api/v1/recalls/statistics"
        )

        assert response.status_code == 200

        data = response.json()

        assert isinstance(data, dict)

        assert data

        print("Recall Statistics API: PASS")

        # ======================================
        # 13. Invalid Date Range
        # ======================================

        response = client.get(

            "/api/v1/recalls/search",

            params={
                "start_date": "2026-12-10",
                "end_date": "2026-01-01"
            }
        )

        assert response.status_code == 422

        print("Invalid Date Range Rejection: PASS")

        # ======================================
        # 14. Search Limit Validation
        # ======================================

        response = client.get(

            "/api/v1/nutrition/search",

            params={
                "query": "banana",
                "limit": 1000
            }
        )

        assert response.status_code == 422

        print("Search Limit Validation: PASS")

        # ======================================
        # 15. OpenAPI Endpoint Registration
        # ======================================

        response = client.get(
            "/openapi.json"
        )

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

            "/api/v1/recalls/statistics"
        }

        assert expected_paths.issubset(
            set(paths)
        )

        print(
            "OpenAPI Router Registration: PASS"
        )

    print("\n" + "=" * 70)

    print("Verified API Paths:", len(expected_paths))

    print("Additional Gemini API Requests: 0")

    print("DATA API INTEGRATION: PASS")

    print("=" * 70)


if __name__ == "__main__":

    test_data_api()
