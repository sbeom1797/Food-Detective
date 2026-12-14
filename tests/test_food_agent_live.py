
import json
import time

from backend.agents.food_agent import (
    run_food_agent
)


TEST_CASES = [
    {
        "test_id": "AGENT_001",
        "category": "nutrition",
        "question": (
            "USDA 데이터에서 생바나나 100g의 "
            "단백질과 칼륨 함량을 알려줘."
        ),
        "expected_execution": "gemini_tools",
        "expected_tools": [
            "lookup_nutrition",
            "get_nutrition_details"
        ]
    },
    {
        "test_id": "AGENT_002",
        "category": "recall",
        "question": (
            "청양 구기자 제품의 "
            "회수 사유를 알려줘."
        ),
        "expected_execution": "gemini_tools",
        "expected_tools": [
            "search_food_recalls"
        ]
    },
    {
        "test_id": "AGENT_003",
        "category": "metadata",
        "question": (
            "FOOD DETECTIVE의 ResNet-18 모델 "
            "테스트 정확도와 Macro F1은?"
        ),
        "expected_execution": "gemini_tools",
        "expected_tools": [
            "get_model_metadata"
        ]
    },
    {
        "test_id": "AGENT_004",
        "category": "rag",
        "question": (
            "FOOD DETECTIVE가 식품의 "
            "안전성을 100% 보증할 수 있나요?"
        ),
        "expected_execution": "rag",
        "expected_tools": [
            "rag_search"
        ]
    }
]


def test_food_agent_live():

    print("=" * 70)
    print("FOOD DETECTIVE - LIVE AGENT TEST")
    print("=" * 70)

    results = []

    for index, case in enumerate(TEST_CASES):

        print("\n" + "-" * 70)

        print("Test ID:", case["test_id"])
        print("Category:", case["category"])
        print("Question:", case["question"])

        started = time.perf_counter()

        result = run_food_agent(
            question=case["question"]
        )

        elapsed_ms = (
            time.perf_counter() - started
        ) * 1000

        used_tools = [
            item["tool_name"]

            for item in result.get(
                "tool_history", []
            )

            if item.get("status") in {
                "success",
                "answered",
                "partial",
                "insufficient_evidence"
            }
        ]

        execution_match = (
            result["execution_type"]
            == case["expected_execution"]
        )

        tool_match = all(
            name in used_tools
            for name in case["expected_tools"]
        )

        valid_status = result["status"] in {
            "success",
            "answered",
            "partial",
            "insufficient_evidence"
        }

        answer_exists = bool(
            result.get("answer", "").strip()
        )

        json_serializable = True

        try:

            json.dumps(
                result,
                ensure_ascii=False,
                allow_nan=False
            )

        except (TypeError, ValueError):

            json_serializable = False

        passed = all([
            execution_match,
            tool_match,
            valid_status,
            answer_exists,
            json_serializable
        ])

        print("\n[AGENT RESULT]")

        print("Status:", result["status"])
        print("Intent:", result["intent"])

        print(
            "Execution Type:",
            result["execution_type"]
        )

        print("Used Tools:", used_tools)

        print(
            "Tool Calls:",
            result.get("tool_call_count")
        )

        print(
            "Agent LLM Calls:",
            result.get("agent_llm_calls")
        )

        print(
            "Error Type:",
            result.get("error_type")
        )

        print(
            "Latency:",
            round(elapsed_ms, 3),
            "ms"
        )

        print("\n[ANSWER]")
        print(result.get("answer", ""))

        print("\n[VALIDATION]")

        print(
            "Execution Match:",
            "PASS" if execution_match else "FAIL"
        )

        print(
            "Required Tools:",
            "PASS" if tool_match else "FAIL"
        )

        print(
            "Response Status:",
            "PASS" if valid_status else "FAIL"
        )

        print(
            "Answer Exists:",
            "PASS" if answer_exists else "FAIL"
        )

        print(
            "JSON Serialization:",
            "PASS" if json_serializable else "FAIL"
        )

        print(
            "Test Result:",
            "PASS" if passed else "FAIL"
        )

        results.append({
            "test_id": case["test_id"],
            "category": case["category"],
            "passed": passed,
            "status": result["status"],
            "execution_type":
                result["execution_type"],
            "used_tools": used_tools,
            "latency_ms": elapsed_ms,
            "agent_llm_calls":
                result.get("agent_llm_calls", 0)
        })

        if not passed:

            print(
                "\nValidation failed. "
                "Stopping additional API requests."
            )

            break

        if index < len(TEST_CASES) - 1:

            print("\nAPI Request Interval: 20 seconds")

            time.sleep(20)

    print("\n" + "=" * 70)
    print("LIVE AGENT TEST SUMMARY")
    print("=" * 70)

    passed_count = sum(
        item["passed"]
        for item in results
    )

    print("Planned Tests:", len(TEST_CASES))
    print("Executed Tests:", len(results))
    print("Passed Tests:", passed_count)

    print(
        "Failed Tests:",
        len(results) - passed_count
    )

    print(
        "Agent LLM Calls:",
        sum(
            item["agent_llm_calls"]
            for item in results
        )
    )

    for item in results:

        print(
            item["test_id"],
            item["category"],
            "PASS" if item["passed"] else "FAIL"
        )

    print("=" * 70)

    assert passed_count == len(TEST_CASES), (
        "Live Agent validation incomplete or failed."
    )

    print("FOOD AGENT LIVE VALIDATION: PASS")

    print("=" * 70)


if __name__ == "__main__":

    test_food_agent_live()
