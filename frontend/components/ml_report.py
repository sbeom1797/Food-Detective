
import json

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models"


METRICS = [
    "Recall",
    "F1-score",
    "AUROC",
    "PR-AUC"
]

STD_COLUMNS = {
    "Recall": "Recall_STD",
    "F1-score": "F1_STD",
    "AUROC": "AUROC_STD",
    "PR-AUC": "PR_AUC_STD"
}


MODE_COLORS = {
    "Basic": "#38BDF8",
    "Full": "#14B8A6"
}


# ==================================================
# 1. Evaluation Data Loader
# ==================================================

@st.cache_data(show_spinner=False)
def load_csv(filename):

    path = MODEL_DIR / filename

    if not path.is_file():

        return None

    return pd.read_csv(
        path,
        encoding="utf-8-sig"
    )


@st.cache_data(show_spinner=False)
def load_json(filename):

    path = MODEL_DIR / filename

    if not path.is_file():

        return None

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


# ==================================================
# 2. Chart and Download Utilities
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


def download_csv(df, filename, key):

    st.download_button(

        "📥 CSV 다운로드",

        data=df.to_csv(
            index=False
        ).encode("utf-8-sig"),

        file_name=filename,

        mime="text/csv",

        key=key
    )


# ==================================================
# 3. Baseline CV Data Validation
# ==================================================

def load_baseline_results():

    basic = load_csv(
        "basic_model_metrics.csv"
    )

    full = load_csv(
        "full_model_metrics.csv"
    )

    if basic is None or full is None:

        raise FileNotFoundError(
            "ML baseline evaluation files not found."
        )

    required_columns = {

        "Mode",

        "Model",

        "Training_Time(s)",

        *METRICS,

        *STD_COLUMNS.values()
    }

    for mode, dataframe in [
        ("Basic", basic),
        ("Full", full)
    ]:

        missing = (
            required_columns
            - set(dataframe.columns)
        )

        if missing:

            raise ValueError(
                f"{mode} missing columns: "
                f"{sorted(missing)}"
            )

        if len(dataframe) != 6:

            raise ValueError(
                f"{mode} must contain six models."
            )

        if dataframe["Model"].nunique() != 6:

            raise ValueError(
                f"{mode} duplicate model entries."
            )

        if not dataframe["Mode"].eq(mode).all():

            raise ValueError(
                f"{mode} mode mismatch."
            )

        for metric in METRICS:

            values = pd.to_numeric(
                dataframe[metric],
                errors="raise"
            )

            if not (
                np.isfinite(values).all()
                and values.between(0, 1).all()
            ):

                raise ValueError(
                    f"Invalid metric: {metric}"
                )

        for column in STD_COLUMNS.values():

            values = pd.to_numeric(
                dataframe[column],
                errors="raise"
            )

            if not (
                np.isfinite(values).all()
                and values.between(0, 1).all()
            ):

                raise ValueError(
                    f"Invalid standard deviation: "
                    f"{column}"
                )

        training_times = pd.to_numeric(
            dataframe["Training_Time(s)"],
            errors="raise"
        )

        if not (
            np.isfinite(training_times).all()
            and training_times.ge(0).all()
        ):

            raise ValueError(
                "Invalid training time."
            )

    if set(basic["Model"]) != set(full["Model"]):

        raise ValueError(
            "Basic and Full model sets differ."
        )

    result = pd.concat(
        [basic, full],
        ignore_index=True
    )

    for column in [
        *METRICS,
        *STD_COLUMNS.values(),
        "Training_Time(s)"
    ]:

        result[column] = pd.to_numeric(
            result[column],
            errors="raise"
        )

    return result


# ==================================================
# 4. Baseline Model Comparison
# ==================================================

def render_baseline_comparison():

    st.markdown(
        "### 6종 알고리즘 교차 검증 비교"
    )

    df = load_baseline_results()

    baseline_config = (
        load_json("baseline_config.json")
        or {}
    )

    cols = st.columns(3)

    cols[0].metric(
        "알고리즘",
        df["Model"].nunique()
    )

    cols[1].metric(
        "모델 구성",
        len(df)
    )

    cols[2].metric(
        "CV Folds",
        baseline_config.get(
            "cv_folds",
            5
        )
    )

    st.caption(
        "학습 데이터 2,989개에 대한 "
        "5-Fold Cross Validation 결과입니다. "
        "독립 테스트 데이터 성능이 아닙니다."
    )

    metric = st.selectbox(

        "비교 평가 지표",

        options=METRICS,

        index=1,

        key="ml_baseline_metric"
    )

    std_column = STD_COLUMNS[metric]

    model_order = (

        df.groupby("Model")[metric]

        .mean()

        .sort_values(
            ascending=False
        )

        .index.tolist()
    )

    fig = px.bar(

        df,

        x="Model",

        y=metric,

        color="Mode",

        barmode="group",

        error_y=std_column,

        text=metric,

        category_orders={
            "Model": model_order,
            "Mode": ["Basic", "Full"]
        },

        color_discrete_map=MODE_COLORS
    )

    fig.update_traces(

        texttemplate="%{y:.4f}",

        textposition="outside"
    )

    fig.update_layout(

        yaxis={
            "range": [
                0,
                max(
                    1.10,
                    float(
                        (
                            df[metric]
                            + df[std_column]
                        ).max()
                    ) + 0.08
                )
            ]
        }
    )

    render_chart(fig)

    st.caption(
        "오차 막대는 5개 Fold 평가 점수의 "
        "표준편차입니다. "
        "신뢰구간을 의미하지 않습니다."
    )

    display_columns = [

        "Mode",

        "Model",

        "Recall",

        "Recall_STD",

        "F1-score",

        "F1_STD",

        "AUROC",

        "AUROC_STD",

        "PR-AUC",

        "PR_AUC_STD",

        "Training_Time(s)"
    ]

    st.dataframe(

        df[display_columns]

        .sort_values(
            ["Mode", metric],
            ascending=[True, False]
        )

        .round(4),

        hide_index=True,

        use_container_width=True
    )

    download_csv(

        df,

        "ml_baseline_cv_comparison.csv",

        "download_ml_baseline_cv"
    )


    # ==============================================
    # Per-mode Ranking
    # ==============================================

    st.markdown(
        "#### 평가지표별 모델 순위"
    )

    cols = st.columns(2)

    for column, mode in zip(
        cols,
        ["Basic", "Full"]
    ):

        with column:

            st.markdown(
                f"**{mode} 모델 순위**"
            )

            ranking = (

                df.loc[
                    df["Mode"] == mode,
                    ["Model", metric, std_column]
                ]

                .sort_values(
                    metric,
                    ascending=False
                )

                .reset_index(drop=True)
            )

            ranking.insert(

                0,

                "Rank",

                ranking[metric]
                .rank(
                    method="min",
                    ascending=False
                )
                .astype(int)
            )

            st.dataframe(

                ranking.round(4),

                hide_index=True,

                use_container_width=True
            )


    # ==============================================
    # Feature Configuration Comparison
    # ==============================================

    st.markdown(
        "#### Basic / Full 특징 구성 비교"
    )

    pivot = df.pivot(

        index="Model",

        columns="Mode",

        values=metric
    ).reset_index()

    pivot["Full - Basic"] = (

        pivot["Full"]
        - pivot["Basic"]
    )

    pivot = pivot.sort_values(

        "Full - Basic",

        ascending=False
    )

    fig = px.bar(

        pivot,

        x="Model",

        y="Full - Basic",

        text="Full - Basic",

        color="Full - Basic",

        color_continuous_scale="RdBu",

        color_continuous_midpoint=0
    )

    fig.update_traces(

        texttemplate="%{y:.4f}",

        textposition="outside"
    )

    fig.add_hline(

        y=0,

        line_dash="dash"
    )

    render_chart(fig)

    st.caption(
        "양수는 Full 특징 구성의 평균 점수가 "
        "Basic보다 높았음을 의미합니다. "
        "통계적 유의성을 의미하지는 않습니다."
    )

    st.dataframe(

        pivot.round(4),

        hide_index=True,

        use_container_width=True
    )


    # ==============================================
    # Evaluation Time
    # ==============================================

    with st.expander(
        "모델별 교차 검증 실행 시간"
    ):

        fig = px.bar(

            df,

            x="Model",

            y="Training_Time(s)",

            color="Mode",

            barmode="group",

            color_discrete_map=MODE_COLORS
        )

        render_chart(fig)

        st.caption(
            "기존 Notebook에서 측정한 "
            "교차 검증 전체 실행 시간입니다. "
            "개별 이미지 또는 식품 추론 시간이 아닙니다."
        )

    return df


# ==================================================
# 5. Hyperparameter Tuning Report
# ==================================================

def render_tuning_report(baseline_df):

    st.markdown(
        "### 하이퍼파라미터 튜닝 결과"
    )

    tuning_df = load_csv(
        "tuning_metrics.csv"
    )

    if tuning_df is None:

        st.warning(
            "tuning_metrics.csv 파일이 없습니다."
        )

        return

    required = {

        "Mode",

        "Model",

        *METRICS,

        "F1_STD",

        "Train_F1",

        "F1_Gap",

        "Best_Params"
    }

    if not required.issubset(
        tuning_df.columns
    ):

        st.warning(
            "튜닝 결과 컬럼 구조가 예상과 다릅니다."
        )

        st.dataframe(tuning_df)

        return

    st.caption(
        "RandomizedSearchCV 후보별 20회 탐색, "
        "5-Fold CV, F1-score refit 기준"
    )

    baseline = baseline_df[

        [
            "Mode",
            "Model",
            "F1-score"
        ]

    ].rename(
        columns={
            "F1-score": "Baseline F1"
        }
    )

    tuned = tuning_df[

        [
            "Mode",
            "Model",
            "F1-score"
        ]

    ].rename(
        columns={
            "F1-score": "Tuned F1"
        }
    )

    comparison = baseline.merge(

        tuned,

        on=["Mode", "Model"],

        how="inner",

        validate="one_to_one"
    )

    comparison["F1 Improvement"] = (

        comparison["Tuned F1"]

        - comparison["Baseline F1"]
    )

    comparison["Model Configuration"] = (

        comparison["Mode"].astype(str)

        + " - "

        + comparison["Model"].astype(str)
    )

    if not comparison.empty:

        long_df = comparison.melt(

            id_vars="Model Configuration",

            value_vars=[
                "Baseline F1",
                "Tuned F1"
            ],

            var_name="Experiment",

            value_name="F1-score"
        )

        fig = px.bar(

            long_df,

            x="Model Configuration",

            y="F1-score",

            color="Experiment",

            barmode="group",

            text="F1-score",

            color_discrete_map={

                "Baseline F1": "#64748B",

                "Tuned F1": "#14B8A6"
            }
        )

        fig.update_traces(

            texttemplate="%{y:.4f}",

            textposition="outside"
        )

        fig.update_layout(
            yaxis={
                "range": [0, 1.10]
            }
        )

        render_chart(fig)

        st.dataframe(

            comparison.drop(
                columns="Model Configuration"
            ).round(4),

            hide_index=True,

            use_container_width=True
        )

    st.caption(
        "튜닝을 수행한 후보 모델만 비교합니다. "
        "모든 12개 구성에 대해 "
        "튜닝을 수행했다는 의미는 아닙니다."
    )

    with st.expander(
        "전체 튜닝 결과 및 최적 파라미터"
    ):

        st.dataframe(

            tuning_df.round(4),

            hide_index=True,

            use_container_width=True
        )

        for _, row in tuning_df.iterrows():

            st.markdown(

                f"**{row['Mode']} — "
                f"{row['Model']}**"
            )

            st.code(

                str(row["Best_Params"]),

                language="text"
            )

    download_csv(

        tuning_df,

        "ml_tuning_metrics.csv",

        "download_ml_tuning"
    )

    st.warning(
        "튜닝 성능은 모델 선택에 사용한 "
        "교차 검증 점수입니다. "
        "독립 테스트 성능과 구분해야 합니다."
    )


# ==================================================
# 6. Overfitting Analysis
# ==================================================

def render_overfitting_report():

    df = load_csv(
        "overfitting_analysis.csv"
    )

    if df is None:

        st.info(
            "과적합 분석 결과 파일이 없습니다."
        )

        return

    required = {

        "Mode",

        "Model",

        "Train_F1",

        "Validation_F1",

        "F1_Gap"
    }

    if not required.issubset(df.columns):

        st.dataframe(df)

        return

    st.markdown(
        "### 과적합 분석"
    )

    data = df.copy()

    data["Model Configuration"] = (

        data["Mode"].astype(str)

        + " - "

        + data["Model"].astype(str)
    )

    long_df = data.melt(

        id_vars="Model Configuration",

        value_vars=[
            "Train_F1",
            "Validation_F1"
        ],

        var_name="Evaluation",

        value_name="F1-score"
    )

    fig = px.bar(

        long_df,

        x="Model Configuration",

        y="F1-score",

        color="Evaluation",

        barmode="group",

        color_discrete_map={

            "Train_F1": "#64748B",

            "Validation_F1": "#14B8A6"
        }
    )

    fig.update_layout(
        yaxis={
            "range": [0, 1.05]
        }
    )

    render_chart(fig)

    st.dataframe(

        df.sort_values(

            "F1_Gap",

            ascending=False

        ).round(4),

        hide_index=True,

        use_container_width=True
    )

    st.caption(
        "Train F1과 Validation F1의 차이가 클수록 "
        "과적합 가능성을 추가로 검토할 필요가 있습니다."
    )


# ==================================================
# 7. Robustness and Ablation Results
# ==================================================

def render_additional_evaluation():

    files = {

        "라벨 셔플 검증":
            "shuffle_test.csv",

        "식품 그룹 강건성 평가":
            "robustness_metrics.csv",

        "식품 그룹별 성능":
            "food_group_performance.csv",

        "튜닝 모델 강건성 비교":
            "robustness_comparison.csv",

        "다중공선성 개선 실험":
            "total_ablation_metrics.csv",

        "CV / 독립 테스트 비교":
            "cv_test_comparison.csv"
    }

    for title, filename in files.items():

        with st.expander(title):

            df = load_csv(filename)

            if df is None:

                st.info(
                    f"{filename} 파일이 없습니다."
                )

                continue

            st.dataframe(

                df.round(4),

                hide_index=True,

                use_container_width=True
            )

            download_csv(

                df,

                filename,

                f"ml_extra_{filename}"
            )


# ==================================================
# 8. Final Model Selection
# ==================================================

def render_final_selection():

    st.markdown(
        "### 최종 모델 선정 근거"
    )

    config = load_json(
        "selection_config.json"
    )

    if config is None:

        st.warning(
            "최종 모델 선정 설정을 찾을 수 없습니다."
        )

        return

    cols = st.columns(2)

    for column, mode in zip(

        cols,

        ["basic", "full"]
    ):

        with column:

            model_config = config[mode]

            with st.container(border=True):

                st.caption(
                    mode.upper()
                )

                st.subheader(
                    model_config["model"]
                )

                st.metric(

                    "사용 특징 수",

                    len(
                        model_config["features"]
                    )
                )

                reason = (

                    "식품 그룹 강건성과 해석 가능성"

                    if mode == "basic"

                    else "교차 검증 F1-score 우수"
                )

                st.write(
                    "**선정 근거:**",
                    reason
                )

                st.caption(
                    model_config.get(
                        "selection_reason",
                        ""
                    )
                )

                with st.expander(
                    "입력 특징 확인"
                ):

                    st.write(
                        model_config["features"]
                    )

                st.caption(
                    model_config.get(
                        "filename",
                        ""
                    )
                )

    st.info(
        "최종 모델 선정은 교차 검증 성능, "
        "강건성 및 입력 편의성을 고려한 결과이며, "
        "독립 테스트 데이터는 최종 성능 평가에 "
        "사용되었습니다."
    )


# ==================================================
# 9. Main Report Component
# ==================================================

def render_ml_experiment_report():

    st.divider()

    st.header(
        "ML 전체 실험 결과"
    )

    st.caption(
        "03_model_training.ipynb 및 "
        "04_model_evaluation.ipynb에서 "
        "저장한 실제 평가 결과를 사용합니다."
    )

    try:

        baseline_df = (
            render_baseline_comparison()
        )

        render_tuning_report(
            baseline_df
        )

        render_overfitting_report()

        render_final_selection()

        render_additional_evaluation()

    except (
        FileNotFoundError,
        ValueError,
        KeyError,
        TypeError,
        OSError
    ) as error:

        st.error(
            "ML 평가 결과를 불러오지 못했습니다."
        )

        st.caption(
            str(error)
        )

    st.divider()
