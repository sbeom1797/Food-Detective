
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="영양성분 조사 | FOOD DETECTIVE",
    page_icon="🥗",
    layout="wide"
)

from frontend.api_client import (
    search_foods,
    get_food_nutrition,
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
    "🥗 영양성분 조사",
    "USDA 식품 데이터베이스에서 영양성분을 조사합니다.",
    "USDA NUTRITION DATABASE"
)


# ==================================================
# 1. 세션 상태
# ==================================================

if "nutrition_search_result" not in st.session_state:
    st.session_state.nutrition_search_result = None

if "nutrition_detail_result" not in st.session_state:
    st.session_state.nutrition_detail_result = None


# ==================================================
# 2. 식품 검색
# ==================================================

with st.form("nutrition_search_form"):

    col1, col2 = st.columns([4, 1])

    with col1:

        query = st.text_input(
            "식품명",
            placeholder="예: 바나나, 사과, chicken",
            max_chars=200
        )

    with col2:

        limit = st.number_input(
            "검색 개수",
            min_value=1,
            max_value=100,
            value=20
        )

    submitted = st.form_submit_button(
        "🔍 식품 검색",
        use_container_width=True
    )


if submitted:

    st.session_state.nutrition_search_result = None
    st.session_state.nutrition_detail_result = None

    if not query.strip():

        st.warning("식품명을 입력해주세요.")

    else:

        try:

            with st.spinner("USDA 식품 검색 중..."):

                result = search_foods(
                    query=query.strip(),
                    limit=int(limit)
                )

            st.session_state.nutrition_search_result = result

        except APIError as error:

            render_api_error(error)


# ==================================================
# 3. 검색 결과 및 식품 선택
# ==================================================

search_result = st.session_state.nutrition_search_result

if search_result is not None:

    foods = search_result.get("results", [])

    st.markdown("### 검색 결과")

    if not foods:

        st.info("검색된 식품이 없습니다.")

    else:

        col1, col2 = st.columns(2)

        col1.metric(
            "전체 검색 결과",
            search_result.get(
                "total_matches",
                len(foods)
            )
        )

        col2.metric(
            "표시된 식품",
            len(foods)
        )

        st.dataframe(
            pd.DataFrame(foods),
            use_container_width=True,
            hide_index=True
        )

        food_options = {

            (
                f"{food.get('food_name', '-')} "
                f"[ID: {food['food_id']}]"
            ): str(food["food_id"])

            for food in foods
        }

        selected_food = st.selectbox(
            "상세 조사할 식품 선택",
            list(food_options.keys())
        )

        if st.button(
            "📋 상세 영양성분 조회",
            use_container_width=True
        ):

            st.session_state.nutrition_detail_result = None

            try:

                with st.spinner("영양성분 조회 중..."):

                    result = get_food_nutrition(
                        food_id=food_options[selected_food]
                    )

                st.session_state.nutrition_detail_result = result

            except APIError as error:

                render_api_error(error)


# ==================================================
# 4. 상세 영양성분
# ==================================================

details = st.session_state.nutrition_detail_result

if details is not None:

    st.divider()

    food = details.get("food", {})

    st.markdown(
        f"### {food.get('food_name', '식품 정보')}"
    )

    st.caption(
        f"Food ID: {food.get('food_id', '-')} | "
        f"Food Group: {food.get('food_group', '-')}"
    )

    st.info("모든 영양성분은 식품 100g 기준입니다.")

    df = pd.DataFrame(
        details.get("nutrients", [])
    )

    if df.empty:

        st.warning("조회된 영양성분이 없습니다.")

    else:

        # ==========================================
        # 5. 주요 영양성분 KPI
        # ==========================================

        def find_nutrient(name, unit):

            rows = df.loc[
                df["nutrient_name"].eq(name)
                & df["unit"].eq(unit)
            ]

            if rows.empty:
                return "정보 없음"

            value = rows.iloc[0]["value"]

            if pd.isna(value):
                return "정보 없음"

            return f"{float(value):g} {unit}"

        cols = st.columns(4)

        metrics = [
            ("열량", "Energy", "kcal"),
            ("단백질", "Protein", "g"),
            ("지방", "Total lipid (fat)", "g"),
            (
                "탄수화물",
                "Carbohydrate, by difference",
                "g"
            )
        ]

        for column, metric in zip(cols, metrics):

            label, name, unit = metric

            with column:

                st.metric(
                    label,
                    find_nutrient(name, unit)
                )

        # ==========================================
        # 6. 다량 영양소 시각화
        # ==========================================

        macro_names = [
            "Protein",
            "Total lipid (fat)",
            "Carbohydrate, by difference",
            "Water",
            "Ash"
        ]

        macro_labels = {
            "Protein": "단백질",
            "Total lipid (fat)": "지방",
            "Carbohydrate, by difference": "탄수화물",
            "Water": "수분",
            "Ash": "회분"
        }

        macro_df = df.loc[
            df["nutrient_name"].isin(macro_names)
            & df["unit"].eq("g")
        ].dropna(subset=["value"]).copy()

        if not macro_df.empty:

            macro_df["label"] = macro_df[
                "nutrient_name"
            ].map(macro_labels)

            st.markdown("### 주요 영양성분 구성")

            fig = px.bar(
                macro_df,
                x="label",
                y="value",
                text="value",
                labels={
                    "label": "영양성분",
                    "value": "100g당 함량(g)"
                },
                template="plotly_dark"
            )

            fig.update_traces(
                marker_color="#14B8A6",
                textposition="outside"
            )

            fig.update_layout(
                paper_bgcolor="#0B1220",
                plot_bgcolor="#0B1220",
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # ==========================================
        # 7. 무기질 시각화
        # ==========================================

        mineral_names = [
            "Potassium, K",
            "Sodium, Na",
            "Calcium, Ca",
            "Magnesium, Mg",
            "Phosphorus, P",
            "Iron, Fe",
            "Zinc, Zn"
        ]

        mineral_df = df.loc[
            df["nutrient_name"].isin(mineral_names)
            & df["unit"].eq("mg")
        ].dropna(subset=["value"]).copy()

        if not mineral_df.empty:

            st.markdown("### 주요 무기질 함량")

            fig = px.bar(
                mineral_df.sort_values("value"),
                x="value",
                y="nutrient_name",
                orientation="h",
                text="value",
                labels={
                    "value": "100g당 함량(mg)",
                    "nutrient_name": "무기질"
                },
                template="plotly_dark"
            )

            fig.update_traces(
                marker_color="#38BDF8"
            )

            fig.update_layout(
                paper_bgcolor="#0B1220",
                plot_bgcolor="#0B1220"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # ==========================================
        # 8. 전체 영양성분 테이블
        # ==========================================

        st.markdown("### 상세 영양성분 데이터")

        display_df = df.copy()

        if "nutrient_group" in df.columns:

            groups = sorted(
                df["nutrient_group"]
                .dropna()
                .unique()
                .tolist()
            )

            selected_group = st.selectbox(
                "영양성분 그룹",
                ["전체"] + groups
            )

            if selected_group != "전체":

                display_df = df.loc[
                    df["nutrient_group"]
                    .eq(selected_group)
                ]

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            label="📥 전체 영양성분 CSV 다운로드",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"nutrition_{food.get('food_id', 'data')}.csv",
            mime="text/csv",
            use_container_width=True
        )

        render_limitations(
            details.get("limitations", [])
        )


render_disclaimer()
