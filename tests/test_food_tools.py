
import json

from unittest.mock import patch

from backend.agents import food_tools

from backend.agents.food_tools import (
    GEMINI_TOOLS,
    TOOL_REGISTRY,
    LOCAL_IMAGE_TOOLS,
    list_available_tools,
    execute_tool
)


def test_food_tools():

    print("=" * 70)
    print("FOOD DETECTIVE - TOOL INTEGRATION")
    print("=" * 70)

    # 1. Tool Registry 검증

    available_tools = list_available_tools()

    assert len(GEMINI_TOOLS) == 6

    assert len(TOOL_REGISTRY) == 6

    assert len(LOCAL_IMAGE_TOOLS) == 2

    assert len(available_tools) == 8

    print("\n[TOOL REGISTRY]")

    for item in available_tools:

        print(
            item["name"],
            "|",
            item["type"]
        )

    print("\nTool Registry: PASS")

    # 2. Tool Schema 검증

    print("\n[TOOL SCHEMA VALIDATION]")

    for tool_item in GEMINI_TOOLS:

        schema = (
            tool_item
            .args_schema
            .model_json_schema()
        )

        assert tool_item.name

        assert tool_item.description

        assert schema["type"] == "object"

        json.dumps(
            schema,
            ensure_ascii=False
        )

        print(
            tool_item.name,
            ": PASS"
        )

    # 3. USDA 식품 검색

    nutrition_result = execute_tool(
        "lookup_nutrition",
        {
            "query": "바나나",
            "limit": 5
        }
    )

    assert nutrition_result["results"]

    print("\n[USDA SEARCH]")

    print(
        "Returned Foods:",
        len(nutrition_result["results"])
    )

    print("Nutrition Search Tool: PASS")

    # 4. 상세 영양성분 조회

    details = execute_tool(
        "get_nutrition_details",
        {
            "food_id": "9040",
            "nutrient_names": [
                "Protein",
                "Potassium"
            ]
        }
    )

    assert details["reference_weight_g"] == 100

    assert details["nutrients"]

    print("Nutrition Details Tool: PASS")

    # 5. ML 예측 Tool

    ml_result = execute_tool(
        "predict_food_origin",
        {
            "nutrition": {
                "energy": 89.0,
                "protein": 1.09,
                "fat": 0.33,
                "carbohydrate": 22.84,
                "sodium": 1.0
            },
            "mode": "basic"
        }
    )

    assert ml_result["status"] == "success"

    assert ml_result["predicted_class"] in [
        0, 1
    ]

    print("\n[ML PREDICTION]")

    print(
        "Predicted Class:",
        ml_result["predicted_class"]
    )

    print("ML Prediction Tool: PASS")

    # 6. 회수 기록 검색

    recall_result = execute_tool(
        "search_food_recalls",
        {
            "query": "청양 구기자",
            "limit": 5
        }
    )

    assert recall_result["results"]

    print("\n[FOOD RECALL]")

    print(
        "Returned Records:",
        len(recall_result["results"])
    )

    print("Food Recall Tool: PASS")

    # 7. 모델 메타데이터 조회

    for model_name in [
        "ml",
        "resnet18",
        "yolov8n",
        "rag"
    ]:

        result = execute_tool(
            "get_model_metadata",
            {
                "model_name": model_name
            }
        )

        assert result["status"] == "success"

        assert result["metadata"]

        print(
            f"Metadata Tool ({model_name}): PASS"
        )

    # 8. RAG Mock 테스트
    # 실제 Gemini API를 호출하지 않는다.

    mock_rag_response = {
        "status": "answered",

        "answer": "Mock RAG response [S1]",

        "citations": ["S1"],

        "validation_passed": True
    }

    with patch.object(
        food_tools,
        "run_rag",
        return_value=mock_rag_response
    ) as mocked_rag:

        result = execute_tool(
            "rag_search",
            {
                "question": "바나나의 칼륨 함량은?"
            }
        )

        assert result == mock_rag_response

        mocked_rag.assert_called_once_with(
            "바나나의 칼륨 함량은?"
        )

    print("\nRAG Tool Integration: PASS")

    # 9. 이미지 Tool 연결 테스트

    mock_image = b"mock_image"

    with patch.object(
        food_tools,
        "classification_service",
        return_value={
            "status": "success"
        }
    ) as mocked_classification:

        result = execute_tool(
            "classify_food_image",
            {
                "image_bytes": mock_image,
                "top_k": 3
            }
        )

        assert result["status"] == "success"

        mocked_classification.assert_called_once_with(
            mock_image,
            top_k=3
        )

    print("Classification Tool Integration: PASS")

    with patch.object(
        food_tools,
        "detection_service",
        return_value={
            "status": "success"
        }
    ) as mocked_detection:

        result = execute_tool(
            "detect_food_objects",
            {
                "image_bytes": mock_image
            }
        )

        assert result["status"] == "success"

        mocked_detection.assert_called_once_with(
            mock_image,
            confidence=0.25,
            iou=0.45,
            include_utensils=True
        )

    print("Detection Tool Integration: PASS")

    # 10. 등록되지 않은 Tool 실행 거부

    try:

        execute_tool(
            "unknown_tool",
            {}
        )

    except ValueError:

        print("Unknown Tool Rejection: PASS")

    else:

        raise AssertionError(
            "Unknown tool was accepted."
        )

    # 11. JSON 직렬화 검증

    for result in [
        nutrition_result,
        details,
        ml_result,
        recall_result,
        available_tools
    ]:

        json.dumps(
            result,
            ensure_ascii=False,
            allow_nan=False
        )

    print("JSON Serialization: PASS")

    print("\n" + "=" * 70)
    print("Registered Tools: 8")
    print("Gemini Tools: 6")
    print("Local Image Tools: 2")
    print("Additional API Requests: 0")
    print("FOOD TOOL INTEGRATION: PASS")
    print("=" * 70)


if __name__ == "__main__":

    test_food_tools()
