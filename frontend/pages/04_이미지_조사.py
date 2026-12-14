
import sys
import hashlib

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:

    sys.path.insert(0, str(PROJECT_ROOT))


import streamlit as st
import pandas as pd
import plotly.express as px


st.set_page_config(

    page_title="이미지 조사 | FOOD DETECTIVE",

    page_icon="📷",

    layout="wide"
)


from frontend.api_client import (

    classify_image,

    detect_objects,

    query_image_agent,

    APIError
)

from frontend.components.layout import (

    render_header,

    render_sidebar,

    render_disclaimer,

    render_api_error,

    render_limitations
)

from frontend.components.image_visualization import (

    load_preview_image,

    draw_detection_boxes,

    image_to_png_bytes
)


render_sidebar()

render_header(

    "📷 이미지 조사",

    "AI 모델을 이용하여 음식 사진과 이미지 내부 객체를 조사합니다.",

    "COMPUTER VISION"
)


# ==================================================
# 1. Session State
# ==================================================

if "image_analysis_result" not in st.session_state:

    st.session_state.image_analysis_result = None


# ==================================================
# 2. 분석 모델 선택
# ==================================================

analysis_mode = st.radio(

    "이미지 분석 방식",

    options=[
        "classification",
        "detection",
        "agent"
    ],

    format_func=lambda mode: {

        "classification": "🍕 음식 분류 — ResNet-18",

        "detection": "🔍 객체 탐지 — YOLOv8n",

        "agent": "🤖 AI 조사관 — 자동 분석"

    }[mode]
)


if analysis_mode == "classification":

    cols = st.columns(4)

    cols[0].metric(
        "음식 클래스", "101"
    )

    cols[1].metric(
        "Test Accuracy", "75.41%"
    )

    cols[2].metric(
        "Macro F1", "75.30%"
    )

    cols[3].metric(
        "Top-3 Accuracy", "89.19%"
    )

    st.caption(
        "Food-101 테스트 데이터 25,250개 평가 결과"
    )

elif analysis_mode == "detection":

    cols = st.columns(3)

    cols[0].metric(
        "음식 클래스", "10"
    )

    cols[1].metric(
        "식기 클래스", "7"
    )

    cols[2].metric(
        "지원 음식 탐지 적중률", "82.50%"
    )

    st.caption(
        "지원 음식 이미지 40개 중 33개에서 "
        "기대 음식 클래스 탐지 성공. "
        "객체 단위 Recall 또는 mAP는 아닙니다."
    )

else:

    st.info(
        "AI 조사관이 질문의 의도를 분석하여 "
        "음식 분류 또는 객체 탐지 모델을 선택합니다."
    )


# ==================================================
# 3. 이미지 업로드
# ==================================================

st.divider()

uploaded_file = st.file_uploader(

    "조사할 이미지 업로드",

    type=[
        "jpg",
        "jpeg",
        "png",
        "webp",
        "bmp"
    ],

    accept_multiple_files=False
)

st.caption(
    "최대 10 MiB / 2,500만 픽셀. "
    "직접 촬영하거나 사용 권한이 있는 이미지를 업로드하세요."
)


if uploaded_file is None:

    st.session_state.image_analysis_result = None

    st.info("이미지 파일을 선택하면 분석을 시작할 수 있습니다.")

    render_disclaimer()

    st.stop()


try:

    preview = load_preview_image(
        uploaded_file
    )

except Exception:

    st.error(
        "이미지 파일을 읽을 수 없거나 "
        "지원하는 형식 및 크기 제한을 초과했습니다."
    )

    st.stop()


image_hash = hashlib.sha256(

    uploaded_file.getvalue()

).hexdigest()


# ==================================================
# 4. 이미지 미리보기
# ==================================================

col1, col2 = st.columns([3, 2])

with col1:

    st.markdown("### 원본 이미지")

    st.image(

        preview,

        use_container_width=True
    )

with col2:

    st.markdown("### 이미지 정보")

    st.write(
        f"파일명: {uploaded_file.name}"
    )

    st.write(
        f"해상도: {preview.width} × {preview.height}"
    )

    st.write(
        f"파일 크기: {uploaded_file.size / 1024:.2f} KiB"
    )

    st.write(
        "분석 장치: CPU"
    )


# ==================================================
# 5. 분석 옵션
# ==================================================

st.divider()

st.markdown("### 분석 설정")

top_k = 3

confidence = 0.25

iou = 0.45

include_utensils = True

question = ""


if analysis_mode in {
    "classification",
    "agent"
}:

    top_k = st.slider(

        "Top-K 예측 결과",

        min_value=1,

        max_value=5,

        value=3
    )


if analysis_mode in {
    "detection",
    "agent"
}:

    col1, col2 = st.columns(2)

    with col1:

        confidence = st.slider(

            "Confidence Threshold",

            min_value=0.05,

            max_value=0.95,

            value=0.25,

            step=0.05
        )

    with col2:

        iou = st.slider(

            "NMS IoU Threshold",

            min_value=0.05,

            max_value=0.95,

            value=0.45,

            step=0.05
        )

    include_utensils = st.checkbox(

        "식기 객체도 탐지하기",

        value=True
    )


if analysis_mode == "agent":

    question = st.text_input(

        "AI 조사관에게 이미지 분석 지시",

        value="이 이미지의 음식 종류를 분류해줘.",

        max_chars=2000
    )

    st.caption(
        "예: 음식 종류를 분류해줘 / "
        "이미지 속 음식 객체를 탐지해줘"
    )


current_signature = (

    image_hash,

    analysis_mode,

    top_k,

    confidence,

    iou,

    include_utensils,

    question
)


# ==================================================
# 6. API 실행
# ==================================================

if st.button(

    "🔎 이미지 조사 시작",

    type="primary",

    use_container_width=True
):

    st.session_state.image_analysis_result = None

    try:

        with st.spinner(
            "AI 모델이 이미지를 분석하고 있습니다..."
        ):

            if analysis_mode == "classification":

                result = classify_image(

                    uploaded_file,

                    top_k=top_k
                )

            elif analysis_mode == "detection":

                result = detect_objects(

                    uploaded_file,

                    confidence=confidence,

                    iou=iou,

                    include_utensils=include_utensils
                )

            else:

                result = query_image_agent(

                    uploaded_file,

                    question=question,

                    top_k=top_k,

                    confidence=confidence,

                    iou=iou,

                    include_utensils=include_utensils
                )

        st.session_state.image_analysis_result = {

            "signature": current_signature,

            "result": result
        }

    except APIError as error:

        render_api_error(error)


# ==================================================
# 7. ResNet-18 결과 시각화
# ==================================================

def render_classification(result):

    st.markdown("### 🍕 음식 분류 결과")

    predicted_class = result.get(

        "predicted_class",

        "Unknown"
    )

    probability = float(
        result.get("confidence", 0)
    )

    accepted = result.get(
        "accepted",
        False
    )

    threshold = float(
        result.get("confidence_threshold", 0.61)
    )

    if accepted:

        st.success(
            f"예측 음식: {predicted_class}"
        )

    else:

        st.warning(
            f"가장 높은 후보는 {predicted_class}이지만 "
            "신뢰도 기준을 충족하지 못했습니다."
        )

    cols = st.columns(3)

    cols[0].metric(
        "Top-1 예측 확률",
        f"{probability:.2%}"
    )

    cols[1].metric(
        "Acceptance Threshold",
        f"{threshold:.0%}"
    )

    cols[2].metric(

        "판정 상태",

        "Accepted"

        if accepted

        else "Uncertain"
    )

    predictions = pd.DataFrame(

        result.get(
            "top_predictions", []
        )
    )

    if not predictions.empty:

        predictions["probability"] = pd.to_numeric(

            predictions["probability"],

            errors="coerce"
        )

        fig = px.bar(

            predictions.sort_values("probability"),

            x="probability",

            y="class_name",

            orientation="h",

            text="probability",

            labels={

                "probability": "예측 확률",

                "class_name": "음식 후보"
            },

            template="plotly_dark"
        )

        fig.update_traces(

            marker_color="#14B8A6",

            texttemplate="%{x:.2%}",

            textposition="outside"
        )

        fig.update_layout(

            xaxis={

                "range": [0, 1.1],

                "tickformat": ".0%"
            },

            paper_bgcolor="#0B1220",

            plot_bgcolor="#0B1220"
        )

        st.plotly_chart(

            fig,

            use_container_width=True
        )

        st.dataframe(

            predictions,

            hide_index=True,

            use_container_width=True
        )

    latency = float(

        result.get(
            "inference_latency_ms", 0
        )
    )

    st.caption(
        f"모델 추론 시간: {latency:.2f} ms"
    )

    st.caption(
        "Temperature Scaling으로 확률을 보정한 모델입니다. "
        "보정된 확률도 미지원 음식의 정확한 판정을 보장하지 않습니다."
    )

    render_limitations(
        result.get("limitations", [])
    )


# ==================================================
# 8. YOLOv8n 결과 시각화
# ==================================================

def render_detection(result):

    st.markdown("### 🔍 객체 탐지 결과")

    food_count = result.get(
        "food_count", 0
    )

    utensil_count = result.get(
        "utensil_count", 0
    )

    total_count = result.get(
        "total_count", 0
    )

    cols = st.columns(3)

    cols[0].metric(
        "음식 객체",
        food_count
    )

    cols[1].metric(
        "식기 객체",
        utensil_count
    )

    cols[2].metric(
        "전체 탐지 객체",
        total_count
    )

    detections = result.get(
        "detections", []
    )

    if not detections:

        st.warning(
            "현재 탐지 설정에서 지원 객체가 "
            "발견되지 않았습니다."
        )

        st.caption(
            "탐지 실패가 음식이나 객체의 "
            "실제 부재를 의미하지는 않습니다."
        )

    annotated = draw_detection_boxes(

        preview,

        detections
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Original Image")

        st.image(

            preview,

            use_container_width=True
        )

    with col2:

        st.markdown("#### Detection Result")

        st.image(

            annotated,

            use_container_width=True
        )

    st.caption(
        "🟢 청록색: 음식 객체 / 🔵 파란색: 식기 객체"
    )

    st.download_button(

        "📥 탐지 결과 이미지 다운로드",

        data=image_to_png_bytes(
            annotated
        ),

        file_name="food_detection_result.png",

        mime="image/png",

        use_container_width=True
    )

    if detections:

        detection_rows = []

        for item in detections:

            bbox = item.get(
                "bbox", {}
            )

            detection_rows.append({

                "객체": item.get("class_name"),

                "객체 종류": item.get("class_name_ko"),

                "카테고리": item.get("category"),

                "Confidence": item.get("confidence"),

                "x1": bbox.get("x1"),

                "y1": bbox.get("y1"),

                "x2": bbox.get("x2"),

                "y2": bbox.get("y2")
            })

        detection_df = pd.DataFrame(
            detection_rows
        )

        st.markdown("#### 객체별 상세 정보")

        st.dataframe(

            detection_df,

            use_container_width=True,

            hide_index=True
        )

        count_df = (

            detection_df.groupby(

                ["객체", "카테고리"]

            ).size()

            .reset_index(name="개수")
        )

        fig = px.bar(

            count_df,

            x="객체",

            y="개수",

            color="카테고리",

            color_discrete_map={

                "food": "#14B8A6",

                "utensil": "#38BDF8"
            },

            text="개수",

            template="plotly_dark"
        )

        fig.update_layout(

            paper_bgcolor="#0B1220",

            plot_bgcolor="#0B1220",

            yaxis={"dtick": 1}
        )

        st.plotly_chart(

            fig,

            use_container_width=True
        )

        st.download_button(

            "📥 객체 탐지 CSV 다운로드",

            data=detection_df.to_csv(

                index=False

            ).encode("utf-8-sig"),

            file_name="food_detection_result.csv",

            mime="text/csv",

            use_container_width=True
        )

    latency = float(

        result.get(
            "inference_latency_ms", 0
        )
    )

    st.caption(
        f"모델 추론 시간: {latency:.2f} ms"
    )

    render_limitations(

        result.get("limitations", [])
    )


# ==================================================
# 9. 최종 결과 출력
# ==================================================

stored = st.session_state.image_analysis_result


if stored is not None:

    if stored["signature"] != current_signature:

        st.info(
            "이미지 또는 분석 설정이 변경되었습니다. "
            "이미지 조사 시작 버튼을 다시 눌러주세요."
        )

    else:

        result = stored["result"]

        st.divider()

        if analysis_mode == "classification":

            render_classification(result)

        elif analysis_mode == "detection":

            render_detection(result)

        else:

            st.markdown("### 🤖 AI 조사관 답변")

            st.write(

                result.get(
                    "answer",
                    "분석 결과를 확인해주세요."
                )
            )

            execution_type = result.get(
                "execution_type"
            )

            evidence = result.get(
                "result"
            )

            if result.get("status") == "selection_required":

                st.warning(
                    "음식 분류 또는 객체 탐지 중 "
                    "원하는 분석을 질문으로 지정해주세요."
                )

            elif isinstance(evidence, dict):

                if execution_type == "local_classification":

                    render_classification(
                        evidence
                    )

                elif execution_type == "local_detection":

                    render_detection(
                        evidence
                    )

            with st.expander("AI Agent 조사 과정"):

                st.json(

                    result.get(
                        "tool_history", []
                    )
                )

            render_limitations(

                result.get(
                    "limitations", []
                )
            )

        with st.expander("전체 API 응답"):

            st.json(result)


render_disclaimer()
