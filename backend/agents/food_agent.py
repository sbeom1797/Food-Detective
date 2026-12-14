from backend.agents.nutrition_workflow import (
    run_nutrition_workflow
)
import json
import time
import logging

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)

from backend.agents.intent_router import (
    route_intent
)

from backend.agents.food_tools import (
    execute_tool,
    TOOL_REGISTRY
)

from backend.agents.gemini_agent import (
    get_tool_bound_agent,
    AGENT_SYSTEM_PROMPT
)


logger = logging.getLogger(__name__)


MAX_TOOL_ROUNDS = 3
MAX_TOOL_CALLS = 5
MAX_QUESTION_LENGTH = 2000
MAX_TOOL_OUTPUT_CHARACTERS = 30000


# ==================================================
# 1. Gemini 응답 텍스트 추출
# ==================================================

def extract_message_text(message):

    content = message.content

    if isinstance(content, str):

        return content.strip()

    if isinstance(content, list):

        parts = []

        for block in content:

            if isinstance(block, str):

                parts.append(block)

            elif isinstance(block, dict):

                if block.get("type") == "text":

                    text = block.get("text", "")

                    if isinstance(text, str):

                        parts.append(text)

        return "\n".join(parts).strip()

    return ""


# ==================================================
# 2. 공통 응답 구조
# ==================================================

def build_agent_response(
    status,
    question,
    intent,
    execution_type,
    answer="",
    result=None,
    tool_history=None,
    llm_calls=0,
    error_type=None,
    limitations=None
):

    return {
        "status": status,

        "question": question,

        "intent": intent,

        "execution_type": execution_type,

        "answer": answer,

        "result": result,

        "tool_history": tool_history or [],

        "tool_call_count": len(
            tool_history or []
        ),

        "agent_llm_calls": llm_calls,

        "error_type": error_type,

        "limitations": limitations or []
    }


# ==================================================
# 3. Tool 결과 직렬화
# ==================================================

def serialize_tool_result(result):

    content = json.dumps(
        result,
        ensure_ascii=False,
        allow_nan=False
    )

    if len(content) > MAX_TOOL_OUTPUT_CHARACTERS:

        return json.dumps(
            {
                "status": "output_too_large",
                "message": (
                    "도구 결과가 너무 큽니다. "
                    "검색 범위 또는 limit을 줄이세요."
                )
            },
            ensure_ascii=False
        )

    return content


# ==================================================
# 4. Gemini Tool Calling 실행 루프
# ==================================================

def run_gemini_tools(
    question,
    intent="general_knowledge",
    model_name=None
):

    agent = get_tool_bound_agent()

    system_prompt = (
        AGENT_SYSTEM_PROMPT
        + "\n\n"
        + f"분석된 사용자 의도: {intent}"
        + "\n답변 생성에는 실제 Tool 결과를 사용하세요."
    )

    if model_name:

        system_prompt += (
            f"\n조회 대상 모델: {model_name}"
        )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=question)
    ]

    tool_history = []

    llm_calls = 0

    executed_calls = 0

    successful_calls = 0

    seen_calls = set()

    for round_index in range(MAX_TOOL_ROUNDS + 1):

        llm_calls += 1

        ai_message = agent.invoke(messages)

        messages.append(ai_message)

        tool_calls = getattr(
            ai_message,
            "tool_calls",
            []
        ) or []

        # 최종 답변
        if not tool_calls:

            answer = extract_message_text(
                ai_message
            )

            if not answer or successful_calls == 0:

                return build_agent_response(
                    status="insufficient_evidence",
                    question=question,
                    intent=intent,
                    execution_type="gemini_tools",
                    answer=(
                        "검증 가능한 도구 결과를 "
                        "확보하지 못했습니다."
                    ),
                    tool_history=tool_history,
                    llm_calls=llm_calls,
                    limitations=[
                        "확인된 근거 부족"
                    ]
                )

            return build_agent_response(
                status="success",
                question=question,
                intent=intent,
                execution_type="gemini_tools",
                answer=answer,
                tool_history=tool_history,
                llm_calls=llm_calls,
                limitations=[
                    "생성 답변의 사실 일치 여부는 "
                    "별도 검증이 필요합니다."
                ]
            )

        if round_index >= MAX_TOOL_ROUNDS:

            break

        for tool_call in tool_calls:

            if executed_calls >= MAX_TOOL_CALLS:

                return build_agent_response(
                    status="tool_limit_reached",
                    question=question,
                    intent=intent,
                    execution_type="gemini_tools",
                    answer="도구 호출 한도에 도달했습니다.",
                    tool_history=tool_history,
                    llm_calls=llm_calls
                )

            tool_name = tool_call["name"]

            arguments = tool_call.get(
                "args", {}
            )

            tool_call_id = tool_call["id"]

            executed_calls += 1

            started = time.perf_counter()

            try:

                if tool_name not in TOOL_REGISTRY:

                    raise ValueError(
                        "Unknown tool."
                    )

                signature = json.dumps(
                    {
                        "tool": tool_name,
                        "arguments": arguments
                    },
                    sort_keys=True,
                    ensure_ascii=False
                )

                if signature in seen_calls:

                    raise ValueError(
                        "Duplicate tool call."
                    )

                seen_calls.add(signature)

                # 중첩 Gemini 호출 방지
                # RAG는 직접 실행 경로에서 처리
                if tool_name == "rag_search":

                    raise ValueError(
                        "RAG must use direct execution."
                    )

                # 자연어에서 영양성분을 임의 생성하지 않도록 제한
                if tool_name == "predict_food_origin":

                    raise ValueError(
                        "Structured nutrition input is required."
                    )

                tool_result = execute_tool(
                    tool_name,
                    arguments
                )

                serialized = serialize_tool_result(
                    tool_result
                )

                visible_result = json.loads(
                    serialized
                )

                tool_status = visible_result.get(
                    "status",
                    "success"
                )

                if tool_status == "success":

                    successful_calls += 1

            except Exception as error:

                tool_status = "error"

                visible_result = {
                    "status": "error",
                    "error_type":
                        type(error).__name__,
                    "message": (
                        "도구 실행에 실패했습니다."
                    )
                }

                serialized = serialize_tool_result(
                    visible_result
                )

            tool_history.append({
                "tool_name": tool_name,
                "arguments": arguments,
                "status": tool_status,
                "result": visible_result,
                "latency_ms": (
                    time.perf_counter() - started
                ) * 1000
            })

            messages.append(
                ToolMessage(
                    content=serialized,
                    tool_call_id=tool_call_id,
                    name=tool_name
                )
            )

    return build_agent_response(
        status="tool_limit_reached",
        question=question,
        intent=intent,
        execution_type="gemini_tools",
        answer="도구 실행 반복 한도에 도달했습니다.",
        tool_history=tool_history,
        llm_calls=llm_calls
    )


# ==================================================
# 5. 로컬 및 RAG Tool 직접 실행
# ==================================================

def run_direct_tool(
    question,
    intent,
    tool_name,
    arguments,
    execution_type
):

    started = time.perf_counter()

    result = execute_tool(
        tool_name,
        arguments
    )

    history = [{
        "tool_name": tool_name,
        "status": result.get(
            "status", "success"
        ),
        "latency_ms": (
            time.perf_counter() - started
        ) * 1000
    }]

    answer = result.get(
        "answer", ""
    )

    if tool_name == "predict_food_origin":

        label = result.get(
            "predicted_label_ko",
            result.get(
                "predicted_label", ""
            )
        )

        answer = (
            f"식품 기원 분류 결과: {label}"
        )

    elif tool_name == "classify_food_image":

        if result.get("accepted"):

            answer = (
                "음식 분류 결과: "
                + str(result.get("predicted_class"))
            )

        else:

            answer = (
                "분류 신뢰도가 기준값보다 낮아 "
                "음식 종류를 확정하지 않았습니다."
            )

    elif tool_name == "detect_food_objects":

        answer = (
            f"음식 객체 {result.get('food_count', 0)}개, "
            f"식기 객체 {result.get('utensil_count', 0)}개를 "
            "탐지했습니다."
        )

    return build_agent_response(
        status=result.get(
            "status", "success"
        ),
        question=question,
        intent=intent,
        execution_type=execution_type,
        answer=answer,
        result=result,
        tool_history=history,
        limitations=result.get(
            "limitations", []
        )
    )


# ==================================================
# 6. FOOD DETECTIVE 통합 Agent
# ==================================================

def run_food_agent(
    question="",
    image_bytes=None,
    nutrition=None,
    mode="basic",
    top_k=3,
    confidence=0.25,
    iou=0.45,
    include_utensils=True
):

    started = time.perf_counter()

    intent = None

    try:

        if not isinstance(question, str):

            raise ValueError(
                "질문은 문자열이어야 합니다."
            )

        question = question.strip()

        if len(question) > MAX_QUESTION_LENGTH:

            raise ValueError(
                "질문이 너무 깁니다."
            )

        has_image = image_bytes is not None

        has_nutrition = nutrition is not None

        if has_image and has_nutrition:

            raise ValueError(
                "이미지와 영양성분 입력은 "
                "한 번에 하나씩 처리합니다."
            )

        if (
            not question
            and not has_image
            and not has_nutrition
        ):

            raise ValueError(
                "질문 또는 분석 데이터를 입력해주세요."
            )

        routing = route_intent(
            question=question,
            has_image=has_image,
            has_nutrition_input=has_nutrition
        )

        intent = routing.intent.value

        tool_name = routing.tool_name

        # ML 직접 실행
        if tool_name == "predict_food_origin":

            response = run_direct_tool(
                question,
                intent,
                tool_name,
                {
                    "nutrition": nutrition,
                    "mode": mode
                },
                "local_ml"
            )

        # ResNet-18 직접 실행
        elif tool_name == "classify_food_image":

            response = run_direct_tool(
                question,
                intent,
                tool_name,
                {
                    "image_bytes": image_bytes,
                    "top_k": top_k
                },
                "local_classification"
            )

        # YOLOv8n 직접 실행
        elif tool_name == "detect_food_objects":

            response = run_direct_tool(
                question,
                intent,
                tool_name,
                {
                    "image_bytes": image_bytes,
                    "confidence": confidence,
                    "iou": iou,
                    "include_utensils":
                        include_utensils
                },
                "local_detection"
            )

        # 이미지 분석 유형 선택
        elif tool_name == "select_image_task":

            response = build_agent_response(
                status="selection_required",
                question=question,
                intent=intent,
                execution_type="none",
                answer=(
                    "음식 종류 분류 또는 "
                    "음식 객체 탐지 중 "
                    "분석 방법을 선택해주세요."
                ),
                result={
                    "available_tasks": [
                        "classification",
                        "detection"
                    ]
                }
            )

        # 기존 검증 완료 RAG 직접 호출
        elif tool_name == "rag_search":

            response = run_direct_tool(
                question,
                intent,
                tool_name,
                {
                    "question": question
                },
                "rag"
            )

                # USDA 영양성분 단계별 Workflow
        elif tool_name == "lookup_nutrition":

            response = run_nutrition_workflow(
                question
            )

        # Recall, Metadata
        else:

            response = run_gemini_tools(
                question=question,
                intent=intent,
                model_name=routing.model_name
            )

        response["routing_reason"] = (
            routing.reason
        )

    except (ValueError, TypeError) as error:

        response = build_agent_response(
            status="invalid_input",
            question=(
                question
                if isinstance(question, str)
                else ""
            ),
            intent=intent,
            execution_type="none",
            answer="입력값 또는 요청을 확인해주세요.",
            error_type=type(error).__name__
        )

    except Exception as error:

        logger.error(
            "Food Agent error: %s",
            type(error).__name__
        )

        response = build_agent_response(
            status="error",
            question=question,
            intent=intent,
            execution_type="none",
            answer=(
                "조사 요청을 처리하는 중 "
                "오류가 발생했습니다."
            ),
            error_type=type(error).__name__
        )

    response["total_latency_ms"] = (
        time.perf_counter() - started
    ) * 1000

    return response
