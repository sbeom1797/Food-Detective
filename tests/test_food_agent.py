
import json

from unittest.mock import (
    patch,
    Mock
)

from langchain_core.messages import (
    AIMessage
)

from backend.agents import food_agent

from backend.agents.food_agent import (
    run_food_agent,
    run_gemini_tools
)


def test_food_agent():

    print("=" * 70)
    print("FOOD DETECTIVE - AI AGENT TEST")
    print("=" * 70)

    # 1. ML 실제 모델 연결

    ml_result = run_food_agent(
        nutrition={
            "energy": 89.0,
            "protein": 1.09,
            "fat": 0.33,
            "carbohydrate": 22.84,
            "sodium": 1.0
        },
        mode="basic"
    )

    assert ml_result["status"] == "success"

    assert (
        ml_result["execution_type"]
        == "local_ml"
    )

    assert ml_result["agent_llm_calls"] == 0

    print("ML Direct Execution: PASS")

    # 2. ResNet-18 Routing

    with patch.object(
        food_agent,
        "execute_tool",
        return_value={
            "status": "success",
            "accepted": True,
            "predicted_class": "pizza",
            "limitations": []
        }
    ) as mocked_tool:

        result = run_food_agent(
            question="이 음식의 종류를 분류해줘",
            image_bytes=b"mock_image"
        )

        assert result["status"] == "success"

        assert (
            result["execution_type"]
            == "local_classification"
        )

        assert (
            mocked_tool.call_args.args[0]
            == "classify_food_image"
        )

        assert result["agent_llm_calls"] == 0

    print("ResNet-18 Routing: PASS")

    # 3. YOLOv8n Routing

    with patch.object(
        food_agent,
        "execute_tool",
        return_value={
            "status": "success",
            "food_count": 2,
            "utensil_count": 1,
            "limitations": []
        }
    ) as mocked_tool:

        result = run_food_agent(
            question="음식 객체를 탐지해줘",
            image_bytes=b"mock_image"
        )

        assert result["status"] == "success"

        assert (
            result["execution_type"]
            == "local_detection"
        )

        assert (
            mocked_tool.call_args.args[0]
            == "detect_food_objects"
        )

        assert result["agent_llm_calls"] == 0

    print("YOLOv8n Routing: PASS")

    # 4. 이미지 분석 유형 선택

    result = run_food_agent(
        image_bytes=b"mock_image"
    )

    assert (
        result["status"]
        == "selection_required"
    )

    print("Image Task Selection: PASS")

    # 5. RAG 직접 연결

    with patch.object(
        food_agent,
        "execute_tool",
        return_value={
            "status": "answered",
            "answer": "근거 기반 답변 [S1]",
            "citations": ["S1"],
            "validation_passed": True,
            "limitations": []
        }
    ) as mocked_tool:

        result = run_food_agent(
            question="식품에 대해 설명해줘"
        )

        assert result["status"] == "answered"

        assert result["execution_type"] == "rag"

        assert (
            mocked_tool.call_args.args[0]
            == "rag_search"
        )

    print("RAG Direct Execution: PASS")

    # 6. Gemini Tool Calling Mock

    first_message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "lookup_nutrition",
                "args": {
                    "query": "바나나",
                    "limit": 5
                },
                "id": "call_001"
            }
        ]
    )

    second_message = AIMessage(
        content="바나나 식품 검색을 완료했습니다."
    )

    mock_agent = Mock()

    mock_agent.invoke.side_effect = [
        first_message,
        second_message
    ]

    with patch.object(
        food_agent,
        "get_tool_bound_agent",
        return_value=mock_agent
    ):

        result = run_gemini_tools(
            question="바나나를 검색해줘",
            intent="nutrition_lookup"
        )

        assert result["status"] == "success"

        assert result["tool_call_count"] == 1

        assert result["agent_llm_calls"] == 2

        assert mock_agent.invoke.call_count == 2

    print("Gemini Tool Calling Loop: PASS")

    # 7. Metadata Tool Calling Mock

    mock_agent = Mock()

    mock_agent.invoke.side_effect = [

        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_model_metadata",
                    "args": {
                        "model_name": "resnet18"
                    },
                    "id": "metadata_001"
                }
            ]
        ),

        AIMessage(
            content="ResNet-18 메타데이터를 조회했습니다."
        )
    ]

    with patch.object(
        food_agent,
        "get_tool_bound_agent",
        return_value=mock_agent
    ):

        result = run_gemini_tools(
            question="ResNet-18 성능은?",
            intent="model_metadata",
            model_name="resnet18"
        )

        assert result["status"] == "success"

        assert result["tool_call_count"] == 1

    print("Metadata Tool Calling: PASS")

    # 8. 빈 입력 거부

    result = run_food_agent()

    assert result["status"] == "invalid_input"

    print("Empty Input Rejection: PASS")

    # 9. 질문 길이 제한

    result = run_food_agent(
        question="a" * 2001
    )

    assert result["status"] == "invalid_input"

    print("Question Length Validation: PASS")

    # 10. 복수 데이터 입력 제한

    result = run_food_agent(
        image_bytes=b"mock_image",
        nutrition={"energy": 100}
    )

    assert result["status"] == "invalid_input"

    print("Conflicting Input Rejection: PASS")

    # 11. 근거 없는 답변 거부

    mock_agent = Mock()

    mock_agent.invoke.return_value = AIMessage(
        content="근거 없는 답변"
    )

    with patch.object(
        food_agent,
        "get_tool_bound_agent",
        return_value=mock_agent
    ):

        result = run_gemini_tools(
            question="영양성분을 알려줘"
        )

        assert (
            result["status"]
            == "insufficient_evidence"
        )

    print("Evidence Requirement: PASS")

    # 12. JSON 직렬화

    json.dumps(
        ml_result,
        ensure_ascii=False,
        allow_nan=False
    )

    print("JSON Serialization: PASS")

    print("\n" + "=" * 70)

    print("Additional API Requests: 0")
    print("FOOD AGENT OFFLINE VALIDATION: PASS")

    print("=" * 70)


if __name__ == "__main__":

    test_food_agent()
