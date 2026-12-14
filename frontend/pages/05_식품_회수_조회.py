
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import streamlit as st
import pandas as pd
import plotly.express as px


st.set_page_config(
    page_title="식품 회수 조회 | FOOD DETECTIVE",
    page_icon="🚨",
    layout="wide"
)


from frontend.api_client import (
    search_recalls,
    get_recall_statistics,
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
    "🚨 식품 회수 조회",
    "식품안전나라 회수 기록을 기반으로 제품 정보를 조사합니다.",
    "FOOD SAFETY INVESTIGATION"
)


# ==================================================
# 1. 데이터 기준 및 주의사항
# ==================================================

st.warning(
    "회수 기록이 검색되지 않더라도 "
    "해당 제품의 안전성이 보장되는 것은 아닙니다."
)

st.caption(
    "저장된 회수 데이터 스냅샷 기준이며 "
    "실시간 전체 회수 이력을 제공하지 않습니다."
)


# ==================================================
# 2. 회수 데이터 구축 현황
# ==================================================

cols = st.columns(3)

cols[0].metric(
    "수집 회수 기록",
    "399"
)

cols[1].metric(
    "최초 등록일",
    "2013-01-17"
)

cols[2].metric(
    "최종 등록일",
    "2026-12-11"
)

st.caption(
    "기존 데이터 수집 및 EDA 결과 기준"
)


# ==================================================
# 3. 회수 등급 분포
# ==================================================

st.markdown("### 회수 등급 분포")

grade_df = pd.DataFrame({

    "회수 등급": [
        "1등급",
        "2등급",
        "3등급",
        "자진회수",
        "미기재"
    ],

    "건수": [
        139,
        77,
        173,
        2,
        8
    ]
})

col1, col2 = st.columns([3, 2])

with col1:

    fig = px.bar(
        grade_df,
        x="회수 등급",
        y="건수",
        color="회수 등급",
        text="건수",
        color_discrete_map={
            "1등급": "#EF4444",
            "2등급": "#F59E0B",
            "3등급": "#38BDF8",
            "자진회수": "#14B8A6",
            "미기재": "#64748B"
        },
        template="plotly_dark"
    )

    fig.update_layout(
        paper_bgcolor="#0B1220",
        plot_bgcolor="#0B1220",
        showlegend=False,
        yaxis={"range": [0, 200]}
    )

    fig.update_traces(
        textposition="outside"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with col2:

    grade_df["비율(%)"] = (
        grade_df["건수"]
        / grade_df["건수"].sum()
        * 100
    ).round(2)

    st.dataframe(
        grade_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "회수 등급은 수집된 데이터에 기록된 값을 "
        "기준으로 집계했습니다."
    )


# ==================================================
# 4. 실제 통계 API 조회
# ==================================================

if "recall_statistics_result" not in st.session_state:

    st.session_state.recall_statistics_result = None


if st.button("백엔드 회수 통계 조회"):

    try:

        with st.spinner("회수 통계 조회 중..."):

            st.session_state.recall_statistics_result = (
                get_recall_statistics()
            )

    except APIError as error:

        render_api_error(error)


if st.session_state.recall_statistics_result is not None:

    with st.expander("백엔드 회수 통계 상세 데이터"):

        st.json(
            st.session_state.recall_statistics_result
        )


# ==================================================
# 5. 검색 Session State
# ==================================================

if "recall_search_result" not in st.session_state:

    st.session_state.recall_search_result = None


st.divider()

st.markdown("### 식품 회수 기록 검색")


# ==================================================
# 6. 검색 조건
# ==================================================

with st.form("recall_search_form"):

    query = st.text_input(
        "통합 검색",
        placeholder="예: 구기자, 김치, 제조사명",
        max_chars=200
    )

    col1, col2 = st.columns(2)

    with col1:

        product_name = st.text_input(
            "제품명",
            max_chars=200
        )

        manufacturer = st.text_input(
            "제조사",
            max_chars=200
        )

        barcode = st.text_input(
            "바코드",
            max_chars=100
        )

    with col2:

        recall_reason = st.text_input(
            "회수 사유",
            placeholder="예: 잔류농약, 세균, 이물",
            max_chars=200
        )

        recall_grade = st.text_input(
            "회수 등급",
            placeholder="저장된 등급값 입력",
            max_chars=50
        )

        limit = st.number_input(
            "최대 검색 개수",
            min_value=1,
            max_value=100,
            value=20
        )

    use_date = st.checkbox(
        "등록일 범위 지정"
    )

    date_col1, date_col2 = st.columns(2)

    with date_col1:

        start_date = st.date_input(
            "시작일",
            value=pd.Timestamp("2013-01-17").date()
        )

    with date_col2:

        end_date = st.date_input(
            "종료일",
            value=pd.Timestamp("2026-12-11").date()
        )

    submitted = st.form_submit_button(
        "🔍 회수 기록 검색",
        type="primary",
        use_container_width=True
    )


# ==================================================
# 7. API 검색 요청
# ==================================================

if submitted:

    st.session_state.recall_search_result = None

    if use_date and start_date > end_date:

        st.warning(
            "시작일은 종료일보다 늦을 수 없습니다."
        )

    else:

        filters = {
            "query": query.strip() or None,
            "product_name": product_name.strip() or None,
            "manufacturer": manufacturer.strip() or None,
            "barcode": barcode.strip() or None,
            "recall_reason": recall_reason.strip() or None,
            "recall_grade": recall_grade.strip() or None,
            "start_date": (
                start_date.isoformat()
                if use_date else None
            ),
            "end_date": (
                end_date.isoformat()
                if use_date else None
            ),
            "limit": int(limit)
        }

        try:

            with st.spinner("회수 기록을 조사하고 있습니다..."):

                result = search_recalls(
                    **filters
                )

            st.session_state.recall_search_result = result

        except APIError as error:

            render_api_error(error)


# ==================================================
# 8. 검색 결과
# ==================================================

result = st.session_state.recall_search_result


if result is not None:

    st.divider()

    st.markdown("### 회수 기록 조사 결과")

    records = result.get(
        "results", []
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "전체 검색 결과",
        result.get("total_matches", len(records))
    )

    col2.metric(
        "표시된 회수 기록",
        len(records)
    )

    if not records:

        st.info(
            "현재 검색 조건과 일치하는 "
            "회수 기록이 없습니다."
        )

        st.warning(
            "검색 결과가 없다는 사실은 "
            "식품 안전성을 보증하지 않습니다."
        )

    else:

        df = pd.DataFrame(records)

        preferred_columns = [
            "recall_id",
            "product_name",
            "manufacturer",
            "barcode",
            "recall_grade",
            "recall_reason",
            "registered_datetime"
        ]

        display_columns = [
            column
            for column in preferred_columns
            if column in df.columns
        ]

        display_df = df[display_columns].copy()

        display_df = display_df.rename(columns={
            "recall_id": "회수 ID",
            "product_name": "제품명",
            "manufacturer": "제조사",
            "barcode": "바코드",
            "recall_grade": "회수 등급",
            "recall_reason": "회수 사유",
            "registered_datetime": "등록일"
        })

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )


        # ==========================================
        # 9. 상세 회수 정보
        # ==========================================

        st.markdown("### 상세 회수 정보")

        selected_index = st.selectbox(
            "조사할 회수 기록 선택",
            options=list(range(len(records))),
            format_func=lambda index: (
                f"{records[index].get('product_name', '-')} "
                f"| {records[index].get('manufacturer', '-')} "
                f"| ID: {records[index].get('recall_id', '-')}"
            )
        )

        selected = records[selected_index]

        with st.container(border=True):

            st.subheader(
                selected.get("product_name") or "제품명 미기재"
            )

            st.write(
                "**제조사:**",
                selected.get("manufacturer") or "-"
            )

            st.write(
                "**바코드:**",
                selected.get("barcode") or "-"
            )

            st.write(
                "**회수 등급:**",
                selected.get("recall_grade") or "-"
            )

            st.write(
                "**등록일:**",
                selected.get("registered_datetime") or "-"
            )

            st.markdown("**회수 사유**")

            st.warning(
                selected.get("recall_reason")
                or "회수 사유 미기재"
            )

        with st.expander("전체 회수 기록 데이터"):

            st.json(selected)


        # ==========================================
        # 10. CSV 다운로드
        # ==========================================

        st.download_button(
            "📥 검색 결과 CSV 다운로드",
            data=df.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="food_recall_search.csv",
            mime="text/csv",
            use_container_width=True
        )

    render_limitations(
        result.get("limitations", [])
    )

    with st.expander("전체 API 응답"):

        st.json(result)


render_disclaimer()
