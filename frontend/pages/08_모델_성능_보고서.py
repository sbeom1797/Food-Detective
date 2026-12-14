
import sys

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from frontend.components.ml_report import (
    render_ml_experiment_report
)

st.set_page_config(
    page_title="모델 성능 보고서 | FOOD DETECTIVE",
    page_icon="📊",
    layout="wide"
)


from frontend.api_client import (
    get_model_metadata,
    get_models,
    APIError
)

from frontend.components.layout import (
    render_header,
    render_sidebar,
    render_disclaimer,
    render_api_error
)


render_sidebar()

render_header(
    "📊 모델 성능 보고서",
    "FOOD DETECTIVE의 학습 및 평가 결과를 확인합니다.",
    "MODEL PERFORMANCE REPORT"
)


# ==================================================
# 1. Common Chart Settings
# ==================================================

def render_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1220",
        plot_bgcolor="#0B1220",
        margin=dict(
            l=30,
            r=30,
            t=40,
            b=30
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def download_dataframe(df, filename, key):

    st.download_button(
        "📥 평가 결과 CSV 다운로드",
        data=df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
        key=key
    )


st.info(
    "아래 평가 지표는 기존 Notebook에서 수행한 "
    "저장된 실험 결과를 요약한 것입니다. "
    "실시간 모델 재평가 결과는 아닙니다."
)


# ==================================================
# 2. Model Report Tabs
# ==================================================

ml_tab, cnn_tab, yolo_tab, rag_tab, metadata_tab = st.tabs([

    "Machine Learning",

    "ResNet-18",

    "YOLOv8n",

    "RAG",

    "Metadata"
])


# ==================================================
# 3. Machine Learning
# ==================================================

with ml_tab:

    st.subheader("영양성분 기반 식품 기원 분류")

    render_ml_experiment_report()

    st.markdown("## 최종 모델 독립 테스트 평가")

    cols = st.columns(3)

    cols[0].metric(
        "학습 데이터",
        "2,989"
    )

    cols[1].metric(
        "테스트 데이터",
        "748"
    )

    cols[2].metric(
        "비교 알고리즘",
        "6"
    )

    st.markdown(
        """
        **비교 모델**

        KNN, Logistic Regression, Naive Bayes,
        Decision Tree, Random Forest, XGBoost
        """
    )

    st.markdown("### 최종 선정 모델")

    ml_df = pd.DataFrame({

        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "AUROC",
            "PRAUC"
        ],

        "Basic LR": [
            0.9545,
            0.9698,
            0.9388,
            0.9541,
            0.9887,
            0.9910
        ],

        "Full RF": [
            0.9826,
            0.9892,
            0.9761,
            0.9826,
            0.9992,
            0.9992
        ]
    })

    st.dataframe(
        ml_df,
        hide_index=True,
        use_container_width=True
    )

    ml_long = ml_df.melt(
        id_vars="Metric",
        var_name="Model",
        value_name="Score"
    )

    fig = px.bar(
        ml_long,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        color_discrete_map={
            "Basic LR": "#38BDF8",
            "Full RF": "#14B8A6"
        },
        text="Score"
    )

    fig.update_traces(
        texttemplate="%{y:.4f}",
        textposition="outside"
    )

    fig.update_layout(
        yaxis={
            "range": [0, 1.12]
        }
    )

    render_chart(fig)

    st.markdown("### Confusion Matrix")

    matrices = {
        "Basic Logistic Regression": [
            [361, 11],
            [23, 353]
        ],

        "Full Random Forest": [
            [368, 4],
            [9, 367]
        ]
    }

    cols = st.columns(2)

    for column, (name, matrix) in zip(
        cols,
        matrices.items()
    ):

        with column:

            st.markdown(f"#### {name}")

            fig = go.Figure(
                data=go.Heatmap(
                    z=matrix,
                    x=[
                        "Predicted Plant",
                        "Predicted Animal"
                    ],
                    y=[
                        "Actual Plant",
                        "Actual Animal"
                    ],
                    text=matrix,
                    texttemplate="%{text}",
                    colorscale="Teal",
                    zmin=0,
                    zmax=376,
                    showscale=False
                )
            )

            fig.update_yaxes(
                autorange="reversed"
            )

            fig.update_layout(
                height=320
            )

            render_chart(fig)

    st.caption(
        "Positive class: 동물성 그룹(1). "
        "Precision, Recall, F1 및 PRAUC는 "
        "해당 양성 클래스를 기준으로 계산했습니다."
    )

    st.markdown("### 모델 선정 근거")

    st.write(
        "Basic 모델은 5개 영양성분 특징을 사용하며 "
        "입력 편의성과 해석 가능성을 고려하여 "
        "Logistic Regression을 선정했습니다."
    )

    st.write(
        "Full 모델은 15개 영양성분 특징을 사용하며 "
        "교차 검증 결과를 기반으로 "
        "Random Forest를 선정했습니다."
    )

    st.warning(
        "USDA 식품 그룹 기반 대리 라벨을 사용한 모델이며 "
        "실제 식품 원재료 또는 비건 여부를 판정하지 않습니다. "
        "일부 특징 사이에 다중공선성이 존재합니다."
    )

    download_dataframe(
        ml_df,
        "ml_performance_summary.csv",
        "download_ml_report"
    )


# ==================================================
# 4. ResNet-18
# ==================================================

with cnn_tab:

    st.subheader("Food-101 음식 이미지 분류")

    cols = st.columns(4)

    cols[0].metric(
        "클래스",
        "101"
    )

    cols[1].metric(
        "Test Accuracy",
        "75.41%"
    )

    cols[2].metric(
        "Macro F1",
        "75.30%"
    )

    cols[3].metric(
        "Top-5 Accuracy",
        "92.86%"
    )

    st.caption(
        "Food-101 공식 테스트 이미지 25,250개 기준"
    )

    cnn_df = pd.DataFrame({

        "Metric": [
            "Accuracy",
            "Macro F1",
            "Top-3 Accuracy",
            "Top-5 Accuracy",
            "AUROC",
            "PRAUC"
        ],

        "Score": [
            0.754059,
            0.753020,
            0.891921,
            0.928554,
            0.992581,
            0.828838
        ]
    })

    fig = px.bar(
        cnn_df,
        x="Metric",
        y="Score",
        text="Score"
    )

    fig.update_traces(
        marker_color="#14B8A6",
        texttemplate="%{y:.4f}",
        textposition="outside"
    )

    fig.update_layout(
        yaxis={"range": [0, 1.12]}
    )

    render_chart(fig)

    st.markdown("### Temperature Scaling")

    cols = st.columns(3)

    cols[0].metric(
        "Temperature",
        "1.4375"
    )

    cols[1].metric(
        "ECE Before",
        "0.06924"
    )

    cols[2].metric(
        "ECE After",
        "0.02361"
    )

    calibration_df = pd.DataFrame({

        "Metric": [
            "ECE",
            "NLL"
        ],

        "Before": [
            0.06924,
            0.965306
        ],

        "After": [
            0.023608,
            0.909876
        ]
    })

    st.dataframe(
        calibration_df,
        hide_index=True,
        use_container_width=True
    )

    st.markdown("### Selective Classification")

    cols = st.columns(3)

    cols[0].metric(
        "Threshold",
        "0.61"
    )

    cols[1].metric(
        "Accepted Accuracy",
        "91.38%"
    )

    cols[2].metric(
        "Coverage",
        "66.83%"
    )

    st.caption(
        "Acceptance Threshold 0.61 적용 시 "
        "기준을 통과한 이미지에 대한 정확도 및 전체 이미지 대비 비율"
    )

    st.warning(
        "보정된 예측 확률 및 신뢰도 기준은 "
        "Food-101 테스트 분포에서 평가했습니다. "
        "미지원 음식이나 외부 분포 이미지에 대한 "
        "정확도를 보장하지 않습니다."
    )

    download_dataframe(
        cnn_df,
        "resnet18_performance_summary.csv",
        "download_cnn_report"
    )


# ==================================================
# 5. YOLOv8n
# ==================================================

with yolo_tab:

    st.subheader("음식 및 식기 객체 탐지")

    cols = st.columns(4)

    cols[0].metric(
        "지원 음식 클래스",
        "10"
    )

    cols[1].metric(
        "지원 식기 클래스",
        "7"
    )

    cols[2].metric(
        "기대 클래스 적중률",
        "82.50%"
    )

    cols[3].metric(
        "평균 CPU 추론",
        "75.62 ms"
    )

    st.caption(
        "지원 음식 테스트 이미지 40개 중 "
        "33개에서 기대 음식 클래스가 탐지되었습니다."
    )

    st.warning(
        "객체 단위 Bounding Box 정답 라벨이 없으므로 "
        "해당 수치는 객체 단위 Recall, Precision 또는 "
        "mAP를 의미하지 않습니다."
    )

    st.markdown("### Confidence Threshold 실험")

    confidence_df = pd.DataFrame({

        "Confidence": [
            0.10,
            0.25,
            0.40,
            0.50,
            0.60,
            0.75,
            0.90
        ],

        "Hit Rate": [
            0.875,
            0.825,
            0.650,
            0.600,
            0.500,
            0.325,
            0.125
        ]
    })

    fig = px.line(
        confidence_df,
        x="Confidence",
        y="Hit Rate",
        markers=True
    )

    fig.update_traces(
        line_color="#14B8A6"
    )

    fig.add_vline(
        x=0.25,
        line_dash="dash",
        line_color="#F59E0B",
        annotation_text="Selected threshold"
    )

    fig.update_layout(
        yaxis={
            "range": [0, 1],
            "tickformat": ".0%"
        }
    )

    render_chart(fig)

    st.markdown("### 이미지 변형 강건성 평가")

    robustness_df = pd.DataFrame({

        "Condition": [
            "Original",
            "Mild Blur",
            "Strong Blur",
            "Dark",
            "Bright",
            "Low Resolution",
            "Occlusion 10%",
            "Occlusion 25%"
        ],

        "Hit Rate": [
            0.825,
            0.750,
            0.200,
            0.900,
            0.825,
            0.725,
            0.700,
            0.625
        ]
    })

    fig = px.bar(
        robustness_df,
        x="Hit Rate",
        y="Condition",
        orientation="h",
        text="Hit Rate"
    )

    fig.update_traces(
        marker_color="#38BDF8",
        texttemplate="%{x:.1%}",
        textposition="outside"
    )

    fig.update_layout(
        xaxis={
            "range": [0, 1.12],
            "tickformat": ".0%"
        }
    )

    fig.update_yaxes(
        autorange="reversed"
    )

    render_chart(fig)

    st.markdown("### 배포 설정")

    st.json({
        "model": "YOLOv8n",
        "device": "cpu",
        "imgsz": 640,
        "confidence": 0.25,
        "iou": 0.45,
        "max_det": 300
    })

    st.caption(
        "별도의 음식 객체 탐지 재학습을 수행하지 않고 "
        "COCO 사전학습 모델을 활용했습니다."
    )

    download_dataframe(
        robustness_df,
        "yolov8n_robustness_summary.csv",
        "download_yolo_report"
    )


# ==================================================
# 6. RAG
# ==================================================

with rag_tab:

    st.subheader("검색 증강 생성 시스템")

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
        "Embedding Dimension",
        "384"
    )

    cols[3].metric(
        "Test Questions",
        "70"
    )

    st.caption(
        "384차원 Multilingual E5 임베딩 및 Chroma는 "
        "별도 검색 실험에서 구축한 결과입니다."
    )

    st.markdown("### Retrieval Evaluation")

    retrieval_df = pd.DataFrame({

        "Retriever": [
            "BM25 Expanded",
            "Dense Baseline"
        ],

        "nDCG@5": [
            0.750040,
            0.616044
        ],

        "Recall@5": [
            0.761147,
            0.672961
        ]
    })

    st.dataframe(
        retrieval_df,
        hide_index=True,
        use_container_width=True
    )

    retrieval_long = retrieval_df.melt(
        id_vars="Retriever",
        var_name="Metric",
        value_name="Score"
    )

    fig = px.bar(
        retrieval_long,
        x="Metric",
        y="Score",
        color="Retriever",
        barmode="group",
        text="Score",
        color_discrete_map={
            "BM25 Expanded": "#14B8A6",
            "Dense Baseline": "#94A3B8"
        }
    )

    fig.update_traces(
        texttemplate="%{y:.4f}",
        textposition="outside"
    )

    fig.update_layout(
        yaxis={"range": [0, 1.1]}
    )

    render_chart(fig)

    st.caption(
        "답변 가능한 동일 테스트 질문 63개에 대한 검색 평가"
    )

    st.markdown("### Generation 및 Citation 평가")

    generation_df = pd.DataFrame({

        "Metric": [
            "Validation Pass",
            "Citation Precision",
            "Citation Recall",
            "Complete Citation"
        ],

        "Validator V2": [
            0.871429,
            0.964286,
            0.626226,
            0.603175
        ],

        "Validator V3": [
            1.0,
            0.97,
            0.753210,
            0.730159
        ]
    })

    generation_long = generation_df.melt(
        id_vars="Metric",
        var_name="Validator",
        value_name="Score"
    )

    fig = px.bar(
        generation_long,
        x="Metric",
        y="Score",
        color="Validator",
        barmode="group",
        text="Score",
        color_discrete_map={
            "Validator V2": "#64748B",
            "Validator V3": "#14B8A6"
        }
    )

    fig.update_traces(
        texttemplate="%{y:.2%}",
        textposition="outside"
    )

    fig.update_layout(
        yaxis={
            "range": [0, 1.15],
            "tickformat": ".0%"
        }
    )

    render_chart(fig)

    st.markdown("### 분야별 인용 재현율")

    category_df = pd.DataFrame({

        "Category": [
            "USDA",
            "Complex",
            "Recall",
            "YOLO",
            "ResNet",
            "ML"
        ],

        "Citation Recall": [
            1.0,
            0.785714,
            0.782303,
            0.714286,
            0.428571,
            0.285714
        ]
    })

    fig = px.bar(
        category_df,
        x="Citation Recall",
        y="Category",
        orientation="h",
        text="Citation Recall"
    )

    fig.update_traces(
        marker_color="#38BDF8",
        texttemplate="%{x:.2%}",
        textposition="outside"
    )

    fig.update_layout(
        xaxis={
            "range": [0, 1.15],
            "tickformat": ".0%"
        }
    )

    fig.update_yaxes(
        autorange="reversed"
    )

    render_chart(fig)

    st.markdown("### 평가 한계")

    st.warning(
        "Validator V3는 기존 테스트 생성 결과를 "
        "사후 재검증한 결과입니다. "
        "독립적인 신규 평가 결과가 아닙니다."
    )

    st.write(
        "인용 정밀도는 인용이 존재하는 응답 기준이며, "
        "인용 재현율과 완전 인용 비율은 "
        "답변 가능한 테스트 질문을 기준으로 계산했습니다."
    )

    st.write(
        "사람에 의한 답변 정확도 및 근거 충실성 평가는 "
        "아직 완료되지 않았습니다."
    )

    st.write(
        "현재 기본 검색 방식은 BM25 Expanded이며 "
        "벡터 검색은 별도 실험 결과로 유지하고 있습니다."
    )

    download_dataframe(
        generation_df,
        "rag_generation_summary.csv",
        "download_rag_report"
    )


# ==================================================
# 7. Actual Model Metadata API
# ==================================================

with metadata_tab:

    st.subheader("실제 백엔드 모델 메타데이터")

    st.caption(
        "아래 내용은 FastAPI를 통해 "
        "저장된 모델 메타데이터 JSON을 직접 조회합니다."
    )

    if "report_model_list" not in st.session_state:

        st.session_state.report_model_list = None

    if "report_metadata_result" not in st.session_state:

        st.session_state.report_metadata_result = None

    if st.button("모델 목록 조회"):

        try:

            st.session_state.report_model_list = (
                get_models()
            )

        except APIError as error:

            render_api_error(error)

    model_list = st.session_state.report_model_list

    if model_list is not None:

        entries = model_list.get("models", [])

        if entries:

            st.dataframe(
                pd.DataFrame(entries),
                hide_index=True,
                use_container_width=True
            )

            available_models = [

                item["model_name"]

                for item in entries

                if item.get("available")
                and item.get("model_name")
            ]

            if available_models:

                model_name = st.selectbox(
                    "조회할 모델",
                    options=available_models
                )

                if st.button("상세 메타데이터 조회"):

                    st.session_state.report_metadata_result = None

                    try:

                        result = get_model_metadata(
                            model_name
                        )

                        st.session_state.report_metadata_result = {
                            "model_name": model_name,
                            "result": result
                        }

                    except APIError as error:

                        render_api_error(error)

        else:

            st.info("조회된 모델이 없습니다.")

    stored_metadata = st.session_state.report_metadata_result

    if stored_metadata is not None:

        st.markdown(
            f"### {stored_metadata['model_name']}"
        )

        st.json(
            stored_metadata["result"]
        )


render_disclaimer()
