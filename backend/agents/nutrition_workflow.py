from backend.services.nutrition_lookup_service import (
    normalize_nutrient_name
)
import json
import time
import logging

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from langchain_core.output_parsers import (
    JsonOutputParser
)

from pydantic import (
    BaseModel,
    Field
)

from backend.agents.food_tools import (
    execute_tool
)

from backend.agents.gemini_agent import (
    get_agent_llm
)


logger = logging.getLogger(__name__)


# ==================================================
# 1. 입력 분석 스키마
# ==================================================

class NutritionQuery(BaseModel):

    food_query: str = Field(
        min_length=1,
        max_length=200
    )

    nutrient_names: list[str] = Field(
        default_factory=list
    )


class FoodSelection(BaseModel):

    food_id: str | None = None

    reason: str = ""


# ==================================================
# 2. JSON 응답 생성
# ==================================================

def invoke_json(
    llm,
    schema,
    system_prompt,
    user_content
):

    parser = JsonOutputParser(
        pydantic_object=schema
    )

    messages = [

        SystemMessage(
            content=(
                system_prompt
                + "\n\n"
                + parser.get_format_instructions()
            )
        ),

        HumanMessage(
            content=user_content
        )
    ]

    message = llm.invoke(messages)

    parsed = parser.invoke(message)

    return schema.model_validate(
        parsed
    )


# ==================================================
# 3. 영양성분 답변 생성
# ==================================================

def render_nutrition_answer(result):

    food = result.get("food", {})

    food_name = food.get(
        "food_name",
        "조회된 식품"
    )

    food_id = food.get(
        "food_id",
        ""
    )

    reference_weight = result.get(
        "reference_weight_g",
        100
    )

    nutrients = result.get(
        "nutrients",
        []
    )

    lines = [

        f"USDA 식품: {food_name}",

        f"Food ID: {food_id}",

        f"기준 중량: {reference_weight}g",

        "",

        "[영양성분]"
    ]

    for nutrient in nutrients:

        name = nutrient.get(
            "nutrient_name",
            ""
        )

        value = nutrient.get(
            "value"
        )

        unit = nutrient.get(
            "unit",
            ""
        )

        if value is not None:

            lines.append(
                f"- {name}: {value} {unit}"
            )

    lines.extend([

        "",

        "출처: USDA 식품 영양성분 데이터",

        "실제 제품의 영양성분은 "
        "원재료 및 조리 방법에 따라 "
        "달라질 수 있습니다."
    ])

    return "\n".join(lines)


# ==================================================
# 4. Nutrition Workflow
# ==================================================

def run_nutrition_workflow(question):

    started = time.perf_counter()

    history = []

    llm_calls = 0

    current_stage = "initialization"

    search_result = None

    nutrition_result = None

    response = {

        "status": "pending",

        "question": question,

        "intent": "nutrition_lookup",

        "execution_type": "gemini_tools",

        "answer": "",

        "result": None,

        "error_type": None,

        "error_stage": None,

        "limitations": []
    }

    def run_tool(tool_name, arguments):

        tool_started = time.perf_counter()

        result = execute_tool(
            tool_name,
            arguments
        )

        history.append({

            "tool_name": tool_name,

            "arguments": arguments,

            "status": result.get(
                "status",
                "success"
            ),

            "result": result,

            "latency_ms": (
                time.perf_counter()
                - tool_started
            ) * 1000
        })

        return result

    try:

        if not isinstance(question, str):

            raise ValueError(
                "Question must be a string."
            )

        question = question.strip()

        if not question:

            raise ValueError(
                "Question cannot be empty."
            )

        llm = get_agent_llm()

        # ==========================================
        # Stage 1. 식품명과 영양성분 추출
        # ==========================================

        current_stage = "query_extraction"

        llm_calls += 1

        query = invoke_json(

            llm=llm,

            schema=NutritionQuery,

            system_prompt="""
사용자 질문에서 검색할 식품명과
필요한 영양성분 이름만 추출하세요.

식품명에는 질문 문장 전체를 사용하지 않습니다.

예시:
생바나나 100g의 단백질과 칼륨
food_query: 바나나
nutrient_names: ["Protein", "Potassium"]

영양성분 이름은 영어로 반환하세요.

열량: Energy
단백질: Protein
지방: Total lipid (fat)
탄수화물: Carbohydrate, by difference
나트륨: Sodium, Na
칼륨: Potassium, K
칼슘: Calcium, Ca
철분: Iron, Fe

실제 영양성분 수치나 food_id는
생성하지 마세요.

하나의 식품만 대상으로 처리합니다.
""",

            user_content=question
        )

        # ==========================================
        # Stage 2. USDA 검색
        # ==========================================

        current_stage = "food_search"

        search_result = run_tool(

            "lookup_nutrition",

            {

                "query": query.food_query,

                "limit": 10
            }
        )

        candidates = search_result.get(
            "results",
            []
        )

        allowed_ids = {

            str(item["food_id"])

            for item in candidates

            if item.get("food_id") is not None
        }

        if not allowed_ids:

            response.update({

                "status":
                    "insufficient_evidence",

                "answer": (
                    "USDA 데이터에서 "
                    "해당 식품을 찾지 못했습니다."
                ),

                "result": search_result,

                "limitations": [
                    "식품 검색 결과 없음"
                ]
            })

            return response

        # ==========================================
        # Stage 3. 실제 식품 후보 선택
        # ==========================================

        current_stage = "food_selection"

        llm_calls += 1

        selection = invoke_json(

            llm=llm,

            schema=FoodSelection,

            system_prompt="""
사용자 질문과 USDA 식품 후보 목록을 비교하세요.

식품명과 조리 상태가 일치하는 후보를 선택합니다.

반드시 후보 목록에 실제 존재하는
food_id만 반환하세요.

생과일 질문에는 주스, 건조,
가공 제품을 임의로 선택하지 않습니다.

정확한 후보를 선택할 수 없으면
food_id를 null로 반환하세요.

영양성분 수치는 생성하지 않습니다.
""",

            user_content=json.dumps(

                {

                    "question": question,

                    "candidates": candidates
                },

                ensure_ascii=False,

                allow_nan=False
            )
        )

        selected_id = selection.food_id

        if (
            selected_id is None
            or selected_id not in allowed_ids
        ):

            response.update({

                "status":
                    "insufficient_evidence",

                "answer": (
                    "검색된 식품 중 정확한 "
                    "식품을 선택하지 못했습니다."
                ),

                "result": search_result,

                "limitations": [
                    "식품 형태 확인 필요"
                ]
            })

            return response

        # ==========================================
        # Stage 4. 상세 영양성분 직접 조회
        # ==========================================

        current_stage = "nutrition_details"

        nutrition_result = run_tool(

            "get_nutrition_details",

            {

                "food_id": selected_id,

                "nutrient_names": (
                    query.nutrient_names
                    or None
                )
            }
        )

        if (

            nutrition_result.get("status")
            != "success"

            or not nutrition_result.get(
                "nutrients"
            )
        ):

            response.update({

                "status":
                    "insufficient_evidence",

                "answer": (
                    "해당 식품의 상세 "
                    "영양성분을 확인하지 못했습니다."
                ),

                "result": nutrition_result,

                "limitations": [
                    "영양성분 조회 결과 부족"
                ]
            })

            return response

        # ==========================================
       
        # ==========================================
        # Stage 5. 영양성분 조회 완전성 검증
        # ==========================================

        current_stage = "nutrient_coverage_validation"

        requested_names = {

            normalize_nutrient_name(name).casefold()

            for name in query.nutrient_names
        }

        returned_names = {

            str(item["nutrient_name"]).strip().casefold()

            for item in nutrition_result.get(
                "nutrients", []
            )

            if item.get("nutrient_name")

            and item.get("value") is not None
        }

        missing_names = sorted(
            requested_names - returned_names
        )

        matched_names = (
            requested_names & returned_names
        )

        requested_count = len(
            requested_names
        )

        matched_count = len(
            matched_names
        )

        coverage = (

            matched_count / requested_count

            if requested_count > 0

            else None
        )

        response["nutrient_validation"] = {

            "requested_nutrients": sorted(
                requested_names
            ),

            "matched_nutrients": sorted(
                matched_names
            ),

            "missing_nutrients": missing_names,

            "requested_count": requested_count,

            "matched_count": matched_count,

            "missing_count": len(missing_names),

            "coverage": coverage,

            "complete": not missing_names
        }

        # ==========================================
        # Stage 6. 확인된 데이터 직접 렌더링
        # ==========================================

        current_stage = "answer_rendering"

        answer = render_nutrition_answer(
            nutrition_result
        )

        limitations = [

            "USDA 데이터 기준입니다.",

            "실제 제품의 영양성분과 "
            "다를 수 있습니다.",

            "누락된 영양성분이 0이라는 "
            "의미는 아닙니다."
        ]

        if requested_count > 0 and matched_count == 0:

            status = "insufficient_evidence"

        elif missing_names:

            status = "partial"

        else:

            status = "success"

        if missing_names:

            answer += (
                "\n\n[조회되지 않은 영양성분]\n"

                + "\n".join(
                    f"- {name}"
                    for name in missing_names
                )

                + "\n해당 영양성분의 수치는 "
                "확인되지 않았습니다."
            )

            limitations.append(
                "일부 요청 영양성분이 누락되었습니다."
            )

        response.update({

            "status": status,

            "answer": answer,

            "result": nutrition_result,

            "limitations": limitations
        })


    except Exception as error:

        logger.error(

            "Nutrition workflow error at %s: %s",

            current_stage,

            type(error).__name__
        )

        response.update({

            "status": "error",

            "answer": (
                "영양성분 조회 중 "
                "오류가 발생했습니다."
            ),

            "error_type": type(error).__name__,

            "error_stage": current_stage,

            "result": (
                nutrition_result
                or search_result
            ),

            "limitations": [
                "영양성분 조회 작업 미완료"
            ]
        })

    finally:

        response["tool_history"] = history

        response["tool_call_count"] = len(
            history
        )

        response["agent_llm_calls"] = llm_calls

        response["total_latency_ms"] = (

            time.perf_counter() - started

        ) * 1000

    return response
