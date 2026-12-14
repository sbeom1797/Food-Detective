
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

st.set_page_config(
    page_title="AI 조사관 | FOOD DETECTIVE",
    page_icon="🤖",
    layout="wide"
)

from frontend.api_client import (
    query_agent,
    APIError
)

from frontend.components.layout import (
    render_header,
    render_sidebar,
    render_disclaimer,
    render_api_error,
    render_limitations
)


render_sidebar()

render_header(
    "🤖 AI 조사관",
    "식품에 관한 궁금증을 AI 조사관에게 질문하세요.",
    "AI AGENT"
)


# ==================================================
# 1. 대화 기록
# ==================================================

if "investigation_messages" not in st.session_state:

    st.session_state.investigation_messages = []


def render_agent_result(result):

    st.markdown(
        result.get("answer")
        or "답변을 확인하지 못했습니다."
    )

    status = result.get("status", "-")

    if status == "partial":
        st.warning("일부 정보만 확인되었습니다.")

    elif status == "insufficient_evidence":
        st.warning("확인된 근거가 부족합니다.")

    cols = st.columns(3)

    with cols[0]:

        st.caption("Execution")

        st.write(
            result.get("execution_type", "-")
        )

    with cols[1]:

        st.caption("Tool Calls")

        st.write(
            result.get("tool_call_count", 0)
        )

    with cols[2]:

        st.caption("Response Time")

        latency = result.get(
            "total_latency_ms"
        ) or 0

        st.write(
            f"{latency / 1000:.2f}초"
        )

    evidence = result.get("result")

    if isinstance(evidence, dict):

        citations = evidence.get(
            "citations", []
        )

        if citations:

            st.caption(
                "출처: "
                + ", ".join(map(str, citations))
            )

    history = result.get(
        "tool_history", []
    )

    if history:

        with st.expander("🔍 조사 과정 및 Tool 실행 기록"):

            for item in history:

                st.markdown(
                    f"**{item.get('tool_name', '-')}**"
                )

                st.caption(
                    f"Status: {item.get('status', '-')}"
                )

            st.json(history)

    if evidence is not None:

        with st.expander("📄 상세 근거 데이터"):

            st.json(evidence)

    render_limitations(
        result.get("limitations", [])
    )


# ==================================================
# 2. 추천 질문
# ==================================================

st.markdown("#### 추천 조사 질문")

examples = [
    "생바나나 100g의 단백질과 칼륨 함량은?",
    "청양 구기자 제품의 회수 사유는?",
    "ResNet-18 모델의 테스트 정확도는?",
    "FOOD DETECTIVE는 식품 안전성을 보증할 수 있나요?"
]

selected_question = None

columns = st.columns(2)

for index, example in enumerate(examples):

    with columns[index % 2]:

        if st.button(
            example,
            key=f"example_{index}",
            use_container_width=True
        ):

            selected_question = example


if st.button("대화 기록 초기화"):

    st.session_state.investigation_messages = []

    st.rerun()


st.divider()


# ==================================================
# 3. 기존 대화 표시
# ==================================================

for message in st.session_state.investigation_messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.write(message["content"])

        else:

            render_agent_result(
                message["result"]
            )


# ==================================================
# 4. AI Agent 요청
# ==================================================

typed_question = st.chat_input(
    "조사할 식품 관련 질문을 입력하세요.",
    max_chars=2000
)

question = selected_question or typed_question

if question:

    st.session_state.investigation_messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.write(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner("AI 조사관이 정보를 조사하고 있습니다..."):

                result = query_agent(
                    question=question
                )

            render_agent_result(result)

            st.session_state.investigation_messages.append({
                "role": "assistant",
                "result": result
            })

        except APIError as error:

            render_api_error(error)


render_disclaimer()
