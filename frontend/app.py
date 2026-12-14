
import sys

from pathlib import Path


PROJECT_ROOT = (
    Path(__file__).resolve().parents[1]
)

if str(PROJECT_ROOT) not in sys.path:

    sys.path.insert(
        0,
        str(PROJECT_ROOT)
    )


import streamlit as st


st.set_page_config(

    page_title="FOOD DETECTIVE",

    page_icon="🔎",

    layout="wide",

    initial_sidebar_state="expanded"
)


from frontend.components.layout import (
    render_sidebar,
    render_disclaimer,
    render_api_error
)

from frontend.api_client import (
    get_models,
    get_openapi_schema,
    APIError
)


# ==================================================
# 1. Sidebar
# ==================================================


@st.cache_data(ttl=60, show_spinner=False)
def get_api_counts():

    try:

        schema = get_openapi_schema()

        paths = schema.get("paths", {})

        valid_methods = {
            "get",
            "post",
            "put",
            "patch",
            "delete",
            "head",
            "options",
            "trace"
        }

        operation_count = sum(
            1
            for operations in paths.values()
            for method in operations
            if method.lower() in valid_methods
        )

        return len(paths), operation_count

    except Exception:

        return None, None


api_path_count, api_operation_count = get_api_counts()


render_sidebar()


# ==================================================
# 2. Hero Section
# ==================================================

st.caption(
    "AI FOOD INVESTIGATION BUREAU"
)

st.title(
    "🔎 FOOD DETECTIVE"
)

st.subheader(
    "AI 식품 정보 분석 및 조사 서비스"
)

st.markdown(
    """
식품의 영양성분부터 이미지, 회수 기록,
AI 모델의 분석 결과까지.

**데이터와 인공지능을 통해 식품의 정보를 조사합니다.**
"""
)

st.divider()


# ==================================================
# 3. Project Dataset Dashboard
# ==================================================

st.markdown(
    "### 📊 조사 데이터 현황"
)

st.caption(
    "학습 및 데이터 구축 단계의 저장된 스냅샷 기준"
)

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "USDA 식품",
        "6,636"
    )

with col2:

    st.metric(
        "식품 회수 기록",
        "399"
    )

with col3:

    st.metric(
        "음식 분류 클래스",
        "101"
    )

with col4:

    st.metric(
        "RAG 지식 청크",
        "22,006"
    )

st.divider()


# ==================================================
# 4. Service Features
# ==================================================

st.markdown(
    "### 🗂️ 주요 조사 기능"
)

features = [

    (
        "🤖 AI 조사관",
        "Gemini AI Agent",
        "사용자의 식품 관련 질문을 분석하고 "
        "필요한 데이터와 모델을 활용합니다."
    ),

    (
        "🥗 영양성분 조사",
        "USDA Database",
        "식품별 단백질, 지방, 탄수화물, "
        "비타민 및 무기질을 조회합니다."
    ),

    (
        "🧬 식품 기원 분석",
        "Machine Learning",
        "영양성분 데이터를 기반으로 "
        "동물성·식물성 식품 그룹을 예측합니다."
    ),

    (
        "📷 이미지 조사",
        "ResNet-18 / YOLOv8n",
        "음식의 종류를 분류하고 이미지 속 "
        "음식과 식기 객체를 탐지합니다."
    ),

    (
        "🚨 식품 회수 조회",
        "Food Safety Korea",
        "회수 제품과 제조사, "
        "회수 사유를 검색합니다."
    ),

    (
        "📚 지식 자료실",
        "LangChain RAG",
        "Knowledge Base에 저장된 근거를 "
        "검색하여 출처 기반 답변을 생성합니다."
    ),

    (
        "💬 자동 댓글 답변",
        "Gemini Webhook",
        "댓글 내용을 분석하고 "
        "식품 관련 자동 답변을 생성합니다."
    ),

    (
        "📈 모델 성능 보고서",
        "Model Evaluation",
        "학습 및 평가 단계에서 저장한 "
        "모델 성능과 한계를 확인합니다."
    )
]

for index in range(0, len(features), 2):

    columns = st.columns(2)

    for column, feature in zip(
        columns,
        features[index:index + 2]
    ):

        title, technology, description = feature

        with column:

            with st.container(border=True):

                st.markdown(
                    f"#### {title}"
                )

                st.caption(technology)

                st.write(description)


# ==================================================
# 5. API Metadata Availability
# ==================================================

st.divider()

st.markdown(
    "### ⚙️ 모델 서비스 상태"
)

try:

    response = get_models()

    model_entries = response.get(
        "models",
        []
    )

    available_count = sum(

        bool(item.get("available"))

        for item in model_entries
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "사용 가능한 메타데이터",
            f"{available_count}/{len(model_entries)}"
        )

    with col2:

        st.metric(
            "등록된 REST API",
            (
                api_operation_count
                if api_operation_count is not None
                else "-"
            )
        )

        st.caption(
            f"API Paths: {api_path_count}"
            if api_path_count is not None
            else "API 정보 조회 불가"
        )

    table_rows = [

        {

            "모델": item.get(
                "model_name"
            ),

            "메타데이터": item.get(
                "metadata_file"
            ),

            "상태": (

                "Available"

                if item.get("available")

                else "Unavailable"
            )
        }

        for item in model_entries
    ]

    st.dataframe(

        table_rows,

        use_container_width=True,

        hide_index=True
    )

except APIError as error:

    render_api_error(error)


# ==================================================
# 6. Footer
# ==================================================

render_disclaimer()
