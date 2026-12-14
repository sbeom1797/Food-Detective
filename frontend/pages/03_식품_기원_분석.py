
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="식품 기원 분석 | FOOD DETECTIVE",
    page_icon="🧬",
    layout="wide"
)

from frontend.api_client import (
    predict_food_origin,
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
    "🧬 식품 기원 분석",
    "영양성분 기반 머신러닝으로 식품 그룹을 분석합니다.",
    "MACHINE LEARNING CLASSIFICATION"
)


# ==================================================
# 1. 모델 선택
# ==================================================

mode = st.radio(
    "분석 모델 선택",
    options=["basic", "full"],
    format_func=lambda value: (
        "Basic — Logistic Regression (5개 특징)"
        if value == "basic"
        else "Full — Random Forest (15개 특징)"
    )
)

col1, col2, col3, col4 = st.columns(4)

if mode == "basic":

    col1.metric("Accuracy", "95.45%")
    col2.metric("Recall", "93.88%")
    col3.metric("F1-score", "95.41%")
    col4.metric("AUROC", "0.9887")

else:

    col1.metric("Accuracy", "98.26%")
    col2.metric("Recall", "97.61%")
    col3.metric("F1-score", "98.26%")
    col4.metric("AUROC", "0.9992")

st.caption(
    "기존 ML 테스트 데이터셋 748개에 대한 평가 결과입니다."
)

st.warning(
    "이 모델은 USDA 식품 그룹 기반의 동물성·식물성 "
    "분류 모델입니다. 실제 원재료, 비건 인증 또는 "
    "알레르기 성분을 판정하지 않습니다."
)


# ==================================================
# 2. 영양성분 입력 설정
# ==================================================

BASIC_FEATURES = [
    ("energy", "열량", "kcal"),
    ("protein", "단백질", "g"),
    ("fat", "지방", "g"),
    ("carbohydrate", "탄수화물", "g"),
    ("sodium", "나트륨", "mg")
]

EXTRA_FEATURES = [
    ("water", "수분", "g"),
    ("ash", "회분", "g"),
    ("iron", "철분", "mg"),
    ("calcium", "칼슘", "mg"),
    ("potassium", "칼륨", "mg"),
    ("saturated_fat", "포화지방", "g"),
    ("cholesterol", "콜레스테롤", "mg"),
    ("vitamin_c", "비타민 C", "mg"),
    ("fiber", "식이섬유", "g"),
    ("vitamin_b12", "비타민 B12", "mcg")
]

BANANA_EXAMPLE = {
    "energy": 89.0,
    "protein": 1.09,
    "fat": 0.33,
    "carbohydrate": 22.84,
    "sodium": 1.0,
    "water": 74.91,
    "ash": 0.82,
    "iron": 0.26,
    "calcium": 5.0,
    "potassium": 358.0,
    "saturated_fat": 0.112,
    "cholesterol": 0.0,
    "vitamin_c": 8.7,
    "fiber": 2.6,
    "vitamin_b12": 0.0
}

features = (
    BASIC_FEATURES
    if mode == "basic"
    else BASIC_FEATURES + EXTRA_FEATURES
)


# ==================================================
# 3. Session State
# ==================================================

if "ml_prediction_result" not in st.session_state:
    st.session_state.ml_prediction_result = None


st.divider()

st.markdown("### 영양성분 입력")

st.caption(
    "반드시 식품 100g 기준의 실제 영양성분을 입력하세요."
)

col1, col2 = st.columns(2)

with col1:

    if st.button(
        "🍌 생바나나 예제 불러오기",
        use_container_width=True
    ):

        for name, value in BANANA_EXAMPLE.items():

            st.session_state[f"ml_input_{name}"] = value

        st.session_state.ml_prediction_result = None

with col2:

    if st.button(
        "입력값 초기화",
        use_container_width=True
    ):

        for name in BANANA_EXAMPLE:

            st.session_state[f"ml_input_{name}"] = None

        st.session_state.ml_prediction_result = None


# ==================================================
# 4. ML 입력 Form
# ==================================================

with st.form(f"prediction_form_{mode}"):

    nutrition = {}

    columns = st.columns(3)

    for index, feature in enumerate(features):

        name, label, unit = feature

        with columns[index % 3]:

            nutrition[name] = st.number_input(
                f"{label} ({unit})",
                min_value=0.0,
                value=None,
                step=0.001,
                format="%.4f",
                placeholder="수치 입력",
                key=f"ml_input_{name}"
            )

    submitted = st.form_submit_button(
        "🧬 식품 기원 분석 실행",
        use_container_width=True
    )


# ==================================================
# 5. ML API 요청
# ==================================================

if submitted:

    st.session_state.ml_prediction_result = None

    missing = [
        name
        for name, value in nutrition.items()
        if value is None
    ]

    if missing:

        st.warning(
            "모든 필수 영양성분을 입력해주세요. "
            "누락값을 0으로 자동 처리하지 않습니다."
        )

    else:

        try:

            with st.spinner("머신러닝 모델 분석 중..."):

                result = predict_food_origin(
                    nutrition=nutrition,
                    mode=mode
                )

            st.session_state.ml_prediction_result = {
                "mode": mode,
                "input": dict(nutrition),
                "result": result
            }

        except APIError as error:

            render_api_error(error)


# ==================================================
# 6. 예측 결과 표시
# ==================================================

stored = st.session_state.ml_prediction_result

if stored and stored["mode"] == mode:

    result = stored["result"]

    st.divider()

    st.markdown("### 식품 기원 분석 결과")

    if stored["input"] != nutrition:

        st.info(
            "아래 결과는 마지막 분석 실행 시점의 "
            "입력값에 대한 결과입니다."
        )

    predicted_class = result.get(
        "predicted_class"
    )

    if predicted_class == 0:

        st.success("🌱 식물성 식품 그룹으로 예측")

    elif predicted_class == 1:

        st.info("🍖 동물성 식품 그룹으로 예측")

    else:

        st.warning("분류 결과를 확인해주세요.")

    probabilities = result.get(
        "probabilities", {}
    )

    plant_probability = float(
        probabilities.get("plant_based", 0)
    )

    animal_probability = float(
        probabilities.get("animal_based", 0)
    )

    confidence = float(
        result.get("confidence", 0)
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "식물성 예측 확률",
        f"{plant_probability:.2%}"
    )

    col2.metric(
        "동물성 예측 확률",
        f"{animal_probability:.2%}"
    )

    col3.metric(
        "최대 예측 확률",
        f"{confidence:.2%}"
    )

    probability_df = pd.DataFrame({
        "식품 그룹": ["식물성", "동물성"],
        "예측 확률": [
            plant_probability,
            animal_probability
        ]
    })

    fig = px.bar(
        probability_df,
        x="식품 그룹",
        y="예측 확률",
        color="식품 그룹",
        color_discrete_map={
            "식물성": "#14B8A6",
            "동물성": "#F59E0B"
        },
        text="예측 확률",
        template="plotly_dark"
    )

    fig.update_traces(
        texttemplate="%{y:.2%}",
        textposition="outside"
    )

    fig.update_layout(
        yaxis={
            "range": [0, 1.1],
            "tickformat": ".0%"
        },
        paper_bgcolor="#0B1220",
        plot_bgcolor="#0B1220",
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "표시된 예측 확률은 별도로 보정되지 않은 "
        "모델 출력값입니다."
    )

    with st.expander("입력 데이터 확인"):

        st.json(stored["input"])

    with st.expander("모델 상세 응답"):

        st.json(result)

    render_limitations(
        result.get("limitations", [])
    )


render_disclaimer()
