
import sys
import json

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import streamlit as st


st.set_page_config(
    page_title="지식 자료실 | FOOD DETECTIVE",
    page_icon="📚",
    layout="wide"
)


from frontend.api_client import (
    query_rag,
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
    "📚 지식 자료실",
    "저장된 지식 데이터베이스에서 근거를 검색하고 답변을 생성합니다.",
    "RETRIEVAL-AUGMENTED GENERATION"
)


# ==================================================
# 1. Knowledge Base 현황
# ==================================================

cols = st.columns(4)

cols[0].metric(
    "Parent Documents",
    "7,153"
)

cols[1].metric(
    "Child Chunks",
    "22,006"
)

cols[2].metric(
    "Top-K",
    "5"
)

cols[3].metric(
    "Retriever",
    "BM25"
)

st.caption(
    "현재 기본 검색 방식: BM25 Expanded + Parent Document Retrieval"
)


# ==================================================
# 2. Knowledge Base 구성
# ==================================================

with st.expander("Knowledge Base 구성 및 검색 방식"):

    st.markdown(
        """
        ### 지식 데이터 구성

        - USDA 영양성분 데이터
        - 식품안전나라 회수 기록
        - FOOD DETECTIVE 모델 및 프로젝트 문서

        ### 검색 파이프라인

        1. 사용자 질문 입력
        2. Query Expansion
        3. Metadata Routing
        4. BM25 검색
        5. Parent Document Retrieval
        6. Gemini 답변 생성
        7. Citation Validator V3
        8. 출처 기반 응답 반환
        """
    )

    st.info(
        "Multilingual E5 임베딩 및 Chroma 벡터 검색은 "
        "별도 실험에서 구축되었습니다. "
        "현재 서비스는 BM25 검색을 기본으로 사용합니다."
    )


# ==================================================
# 3. RAG 평가 결과
# ==================================================

with st.expander("RAG 검색 및 응답 평가 결과"):

    st.markdown("#### Retrieval Evaluation")

    cols = st.columns(3)

    cols[0].metric(
        "nDCG@5",
        "0.7500"
    )

    cols[1].metric(
        "Recall@5",
        "76.11%"
    )

    cols[2].metric(
        "MRR@5",
        "0.7519"
    )

    st.caption(
        "답변 가능한 테스트 질문 63개 기준"
    )

    st.markdown("#### Generation Evaluation")

    cols = st.columns(3)

    cols[0].metric(
        "구조 검증 통과율",
        "100%"
    )

    cols[1].metric(
        "인용 정밀도",
        "97.00%"
    )

    cols[2].metric(
        "인용 재현율",
        "75.32%"
    )

    st.caption(
        "기존 생성 응답에 Citation Validator V3를 "
        "사후 적용한 평가 결과입니다. "
        "인용 정밀도는 인용이 존재하는 응답 기준입니다."
    )

    st.warning(
        "사람에 의한 답변 정확도 및 근거 충실성 평가는 "
        "완료되지 않았습니다. "
        "구조 검증 통과율은 답변 정확도를 의미하지 않습니다."
    )


# ==================================================
# 4. Session State
# ==================================================

if "rag_page_result" not in st.session_state:

    st.session_state.rag_page_result = None

if "rag_page_question" not in st.session_state:

    st.session_state.rag_page_question = ""


st.divider()

st.markdown("### 지식 검색 및 질의응답")


# ==================================================
# 5. 추천 질문
# ==================================================

examples = [
    "생바나나 100g의 단백질과 칼륨 함량은?",
    "청양 구기자 제품의 회수 사유는?",
    "FOOD DETECTIVE의 식품 기원 분류 모델은 무엇인가요?",
    "FOOD DETECTIVE는 식품 안전성을 보증하나요?"
]

columns = st.columns(2)

for index, example in enumerate(examples):

    with columns[index % 2]:

        if st.button(
            example,
            key=f"rag_example_{index}",
            use_container_width=True
        ):

            st.session_state.rag_page_question = example


# ==================================================
# 6. 질문 입력
# ==================================================
retriever = st.radio(

    "지식 검색 방식",

    options=[
        "bm25",
        "dense"
    ],

    format_func=lambda value: (

        "BM25 Expanded — 기본 키워드 검색"

        if value == "bm25"

        else "Dense Vector — E5 + Chroma"
    )
)

if retriever == "bm25":

    st.caption(
        "기존 평가를 기반으로 선정된 기본 검색 방식"
    )

else:

    st.caption(
        "384차원 E5 임베딩 기반 의미 검색 방식"
    )

    st.info(
        "첫 번째 벡터 검색 요청에서는 "
        "로컬 임베딩 모델과 Chroma DB를 "
        "초기화하므로 추가 시간이 필요할 수 있습니다."
    )
with st.form("rag_query_form"):

    question = st.text_area(
        "조사 질문",
        key="rag_page_question",
        placeholder="식품 또는 AI 모델에 관한 질문을 입력하세요.",
        max_chars=2000,
        height=120
    )

    submitted = st.form_submit_button(
        "📚 지식 검색 및 답변 생성",
        type="primary",
        use_container_width=True
    )

st.caption(
    "답변 생성 시 Gemini API가 호출됩니다."
)


# ==================================================
# 7. RAG API 요청
# ==================================================

if submitted:

    st.session_state.rag_page_result = None

    if not question.strip():

        st.warning(
            "조사할 질문을 입력해주세요."
        )

    else:

        try:

            with st.spinner(
                "근거 문서를 검색하고 답변을 생성하고 있습니다..."
            ):

                result = query_rag(

                   question.strip(),

                   retriever=retriever
)

            st.session_state.rag_page_result = {
                "question": question.strip(),
                "result": result
            }

        except APIError as error:

            render_api_error(error)


# ==================================================
# 8. 출처 정보 정규화
# ==================================================

def normalize_sources(result):

    registry = (
        result.get("source_registry")
        or result.get("sources")
        or []
    )

    if isinstance(registry, dict):

        normalized = []

        for source_id, item in registry.items():

            if isinstance(item, dict):

                entry = dict(item)

                entry.setdefault(
                    "source_id",
                    str(source_id)
                )

                normalized.append(entry)

        return normalized

    if isinstance(registry, list):

        return [
            item
            for item in registry
            if isinstance(item, dict)
        ]

    return []


def normalize_citations(citations):

    if isinstance(citations, str):

        citations = [citations]

    if not isinstance(citations, list):

        return []

    return [
        str(citation).strip().strip("[]").upper()
        for citation in citations
    ]


# ==================================================
# 9. RAG 답변 표시
# ==================================================

stored = st.session_state.rag_page_result

if stored is not None:

    result = stored["result"]

    st.divider()

    st.markdown("### 조사 결과")

    st.caption(
    f"실행된 검색 방식: {result.get('retriever', '-')}"
)

    st.caption(
        f"질문: {stored['question']}"
    )

    status = result.get("status", "-")

    if status in {"answered", "success"}:

        st.success(
            "근거 기반 답변 생성 완료"
        )

    elif status == "partial":

        st.warning(
            "일부 질문에 대한 근거만 확보했습니다."
        )

    elif status == "insufficient_evidence":

        st.warning(
            "충분한 근거를 확보하지 못했습니다."
        )

    else:

        st.info(
           "BM25 Expanded를 기본 검색으로 사용하며, "
           "Multilingual E5 임베딩과 Chroma 기반 "
           "Dense Vector 검색도 선택할 수 있습니다."
)

    with st.container(border=True):

        st.markdown(
            result.get("answer")
            or "표시할 답변이 없습니다."
        )


    # ==============================================
    # 10. 인용 정보
    # ==============================================

    citations = normalize_citations(
        result.get("citations", [])
    )

    sources = normalize_sources(result)

    cols = st.columns(3)

    cols[0].metric(
        "인용 출처",
        len(set(citations))
    )

    validation = result.get(
        "validation_passed"
    )

    if validation is True:

        validation_label = "PASS"

    elif validation is False:

        validation_label = "FAIL"

    else:

        validation_label = "미제공"

    cols[1].metric(
        "응답 구조 검증",
        validation_label
    )

    latency = result.get(
        "total_latency_ms"
    )

    cols[2].metric(
        "총 응답 시간",
        f"{float(latency) / 1000:.2f}초"
        if latency is not None
        else "-"
    )

    st.markdown("### 근거 문서 및 인용 출처")

    if citations:

        st.write(
            "인용 ID:",
            ", ".join(
                f"[{citation}]"
                for citation in citations
            )
        )

    else:

        st.info(
            "답변에 인용된 출처가 없습니다."
        )

    if sources:

        for index, source in enumerate(sources):

            source_id = str(
                source.get("source_id", f"문서 {index + 1}")
            ).strip().strip("[]").upper()

            cited = source_id in citations

            name = (
                source.get("food_name")
                or source.get("product_name")
                or source.get("knowledge_name")
                or source.get("title")
                or source.get("source")
                or "근거 문서"
            )

            label = (
                f"[{source_id}] {name}"
                + (" — 인용됨" if cited else " — 검색됨")
            )

            with st.expander(
                label,
                expanded=cited
            ):

                st.write(
                    "**데이터 출처:**",
                    source.get("source") or "-"
                )

                st.write(
                    "**Parent Document ID:**",
                    source.get("parent_document_id") or "-"
                )

                st.write(
                    "**Matched Chunk ID:**",
                    source.get("matched_chunk_id") or "-"
                )

                st.write(
                    "**문서 구분:**",
                    source.get("section") or "-"
                )

                content = (
                    source.get("content")
                    or source.get("page_content")
                    or source.get("text")
                )

                if content:

                    st.text(str(content))

                else:

                    st.caption(
                        "문서 본문이 API 응답에 포함되지 않았습니다."
                    )

    elif citations:

        st.info(
            "출처 ID는 반환되었으나 "
            "상세 근거 문서가 응답에 포함되지 않았습니다."
        )


    # ==============================================
    # 11. 성능 및 조사 정보
    # ==============================================

    with st.expander("검색 및 생성 상세 정보"):

        details = {
            key: result[key]

            for key in [
                "model",
                "retriever",
                "retrieval_latency_ms",
                "generation_latency_ms",
                "total_latency_ms",
                "context_characters",
                "included_documents",
                "omitted_documents",
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "validation_passed"
            ]

            if key in result
        }

        st.json(details)


    # ==============================================
    # 12. 응답 한계
    # ==============================================

    render_limitations(
        result.get("limitations", [])
    )


    # ==============================================
    # 13. 결과 다운로드
    # ==============================================

    download_data = json.dumps(
        stored,
        ensure_ascii=False,
        indent=2
    )

    st.download_button(
        "📥 RAG 조사 결과 JSON 다운로드",
        data=download_data.encode("utf-8"),
        file_name="rag_investigation_result.json",
        mime="application/json",
        use_container_width=True
    )

    with st.expander("전체 RAG API 응답"):

        st.json(result)


render_disclaimer()
