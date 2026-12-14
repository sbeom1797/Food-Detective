
import sys
import json
import time
import uuid

from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px


# ==================================================
# 1. Project Root
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:

    sys.path.insert(
        0,
        str(PROJECT_ROOT)
    )


# ==================================================
# 2. Imports
# ==================================================

from frontend.api_client import (

    APIError,

    submit_comment,

    get_comments,

    get_comment_detail,

    get_comment_statistics,

    retry_comment,

    get_system_settings,

    update_system_settings
)

from frontend.components.layout import (

    render_header,

    render_sidebar,

    render_disclaimer,

    render_api_error,

    render_limitations
)


# ==================================================
# 3. Streamlit Configuration
# ==================================================

st.set_page_config(

    page_title="자동 댓글 답변 | FOOD DETECTIVE",

    page_icon="💬",

    layout="wide"
)


STATUS_NAMES = {

    "pending": "접수 대기",

    "processing": "처리 중",

    "completed": "처리 완료",

    "failed": "처리 실패",

    "skipped": "처리 생략"
}


STATUS_COLORS = {

    "pending": "#64748B",

    "processing": "#38BDF8",

    "completed": "#14B8A6",

    "failed": "#EF4444",

    "skipped": "#94A3B8"
}


TONE_NAMES = {

    "professional": "전문적",

    "friendly": "친근한",

    "concise": "간결한"
}


# ==================================================
# 4. Session State
# ==================================================

DEFAULT_STATE = {

    "cm_last_comment_id": None,

    "cm_last_request": None,

    "cm_last_receipt": None,

    "cm_receipt_latency": None,

    "cm_history_offset": 0,

    "cm_history_filter_signature": None,

    "cm_selected_comment": None,

    "cm_auth_session": None,

    "cm_settings_version": 0
}


for key, value in DEFAULT_STATE.items():

    if key not in st.session_state:

        st.session_state[key] = value


# ==================================================
# 5. Display Utilities
# ==================================================

def status_name(status):

    return STATUS_NAMES.get(
        status,
        status
    )


def format_datetime(value):

    if not value:

        return "-"

    try:

        timestamp = pd.to_datetime(

            value,

            utc=True
        )

        return timestamp.tz_convert(

            "Asia/Seoul"

        ).strftime(
            "%Y-%m-%d %H:%M:%S"
        )

    except Exception:

        return str(value)


def show_status(status):

    label = status_name(status)

    if status == "completed":

        st.success(
            f"상태: {label}"
        )

    elif status == "failed":

        st.error(
            f"상태: {label}"
        )

    elif status == "skipped":

        st.warning(
            f"상태: {label}"
        )

    else:

        st.info(
            f"상태: {label}"
        )


def render_chart(fig, key):

    fig.update_layout(

        template="plotly_dark",

        paper_bgcolor="#0B1220",

        plot_bgcolor="#0B1220",

        margin=dict(

            l=20,

            r=20,

            t=30,

            b=20
        )
    )

    st.plotly_chart(

        fig,

        use_container_width=True,

        key=key
    )


# ==================================================
# 6. Comment Detail Renderer
# ==================================================

def render_comment_detail(
    detail,
    token,
    key_prefix
):

    st.markdown(
        "#### 댓글 상세 정보"
    )

    show_status(
        detail["status"]
    )

    cols = st.columns(4)

    cols[0].metric(

        "플랫폼",

        detail["platform"]
    )

    cols[1].metric(

        "재시도 횟수",

        detail["retry_count"]
    )

    latency = detail.get(
        "latency_ms"
    )

    cols[2].metric(

        "처리 시간",

        (
            f"{latency / 1000:.2f}s"

            if latency is not None

            else "-"
        )
    )

    cols[3].metric(

        "답변 어조",

        TONE_NAMES.get(

            detail["reply_tone"],

            detail["reply_tone"]
        )
    )

    st.caption(
        f"댓글 ID: {detail['comment_id']}"
    )

    st.caption(

        "접수 시각: "

        + format_datetime(
            detail.get("created_at")
        )
    )

    st.caption(

        "처리 완료 시각: "

        + format_datetime(
            detail.get("completed_at")
        )
    )

    st.markdown(
        "**작성자**"
    )

    st.text(
        detail.get("author") or "익명"
    )

    st.markdown(
        "**원본 댓글**"
    )

    st.text(
        detail["comment"]
    )


    # ==============================================
    # Completed Reply
    # ==============================================

    if detail["status"] == "completed":

        st.markdown(
            "#### AI 자동 답변"
        )

        st.text(
            detail.get("reply")
            or "저장된 답변이 없습니다."
        )

        if detail.get("intent"):

            st.caption(

                "Intent: "

                + detail["intent"]
            )

        if detail.get("execution_type"):

            st.caption(

                "Execution: "

                + detail["execution_type"]
            )

        citations = detail.get(
            "citations",
            []
        )

        if citations:

            st.markdown(
                "**인용 근거 ID**"
            )

            for citation in citations:

                st.text(citation)

        render_limitations(

            detail.get(
                "limitations",
                []
            )
        )

        st.download_button(

            "답변 TXT 다운로드",

            data=(
                detail.get("reply") or ""
            ).encode("utf-8-sig"),

            file_name="food_detective_reply.txt",

            mime="text/plain",

            key=f"{key_prefix}_reply_download"
        )


    # ==============================================
    # Pending / Processing
    # ==============================================

    elif detail["status"] in {

        "pending",

        "processing"
    }:

        st.info(

            "AI 답변을 생성하고 있습니다. "

            "처리 상태 새로고침 버튼으로 "

            "결과를 확인할 수 있습니다."
        )


    # ==============================================
    # Failed Reply
    # ==============================================

    elif detail["status"] == "failed":

        st.warning(

            detail.get("error_message")

            or "댓글 처리 중 오류가 발생했습니다."
        )

        if st.button(

            "실패 댓글 재처리",

            key=f"{key_prefix}_retry"
        ):

            try:

                result = retry_comment(

                    detail["comment_id"],

                    token
                )

                st.success(

                    result.get(
                        "message",
                        "재처리가 접수되었습니다."
                    )
                )

                st.rerun()

            except APIError as error:

                render_api_error(error)


    # ==============================================
    # Skipped Reply
    # ==============================================

    elif detail["status"] == "skipped":

        st.info(

            "댓글 접수 당시 자동 답변 기능이 "

            "비활성화되어 답변을 생성하지 않았습니다."
        )


    # ==============================================
    # Raw Response
    # ==============================================

    with st.expander(
        "상세 API 응답 JSON"
    ):

        st.json(detail)


# ==================================================
# 7. Page Header
# ==================================================

render_sidebar()

render_header(

    "자동 댓글 답변 관리",

    "Gemini Agent · FastAPI BackgroundTasks · SQLite",

    section="COMMENT INVESTIGATION"
)

st.caption(

    "댓글 자동 답변 생성, 처리 상태 관리, "

    "댓글 이력 조회 및 시스템 설정 기능을 제공합니다."
)


# ==================================================
# 8. Authentication
# ==================================================

token = st.text_input(

    "Webhook 인증 토큰",

    type="password",

    key="cm_webhook_token",

    help=(
        "프로젝트 .env 파일의 "
        "WEBHOOK_SECRET 값을 입력하세요."
    )
).strip()

if not token:

    st.info(

        "댓글 관리 기능을 사용하려면 "

        "Webhook 인증 토큰을 입력하세요."
    )

    st.stop()


# ==============================================
# Clear previous authenticated view when token changes
# ==============================================

import hashlib

auth_fingerprint = hashlib.sha256(

    token.encode("utf-8")

).hexdigest()

if (

    st.session_state["cm_auth_session"]

    != auth_fingerprint
):

    for key, value in DEFAULT_STATE.items():

        st.session_state[key] = value

    st.session_state["cm_auth_session"] = (
        auth_fingerprint
    )


# ==================================================
# 9. Authentication Verification
# ==================================================

try:

    settings = get_system_settings(
        token
    )

    statistics = get_comment_statistics(
        token
    )

except APIError as error:

    render_api_error(error)

    st.stop()


st.success(
    "댓글 관리 API 인증 완료"
)


# ==================================================
# 10. Dashboard Statistics
# ==================================================

st.markdown(
    "### 댓글 처리 현황"
)

status_counts = statistics.get(

    "status_counts",

    {}
)

cols = st.columns(5)

cols[0].metric(

    "전체 댓글",

    statistics.get("total", 0)
)

cols[1].metric(

    "처리 완료",

    status_counts.get("completed", 0)
)

cols[2].metric(

    "대기 / 처리 중",

    status_counts.get("pending", 0)

    + status_counts.get("processing", 0)
)

cols[3].metric(

    "처리 실패",

    status_counts.get("failed", 0)
)

cols[4].metric(

    "처리 생략",

    status_counts.get("skipped", 0)
)


success_rate = statistics.get(
    "success_rate"
)

cols = st.columns(3)

cols[0].metric(

    "처리 성공률",

    (

        f"{success_rate * 100:.2f}%"

        if success_rate is not None

        else "-"
    )
)

cols[1].metric(

    "자동 답변",

    (

        "ON"

        if settings["auto_reply_enabled"]

        else "OFF"
    )
)

cols[2].metric(

    "현재 답변 어조",

    TONE_NAMES.get(

        settings["reply_tone"],

        settings["reply_tone"]
    )
)

st.caption(

    "처리 성공률은 completed / "

    "(completed + failed) 기준입니다. "

    "답변의 사실 정확도를 의미하지 않습니다."
)


if st.button(
    "전체 현황 새로고침",
    key="cm_refresh_dashboard"
):

    st.rerun()


if statistics.get("total", 0) > 0:

    stats_df = pd.DataFrame([

        {

            "Status": status_name(status),

            "Status_Code": status,

            "Count": count
        }

        for status, count in status_counts.items()
    ])

    fig = px.bar(

        stats_df,

        x="Status",

        y="Count",

        color="Status_Code",

        color_discrete_map=STATUS_COLORS,

        text="Count"
    )

    fig.update_layout(
        showlegend=False
    )

    render_chart(

        fig,

        "cm_status_chart"
    )


# ==================================================
# 11. Dashboard Tabs
# ==================================================

submit_tab, history_tab, settings_tab = st.tabs([

    "💬 댓글 접수",

    "📋 댓글 이력",

    "⚙️ 시스템 설정"
])


# ==================================================
# 12. Comment Submission
# ==================================================

with submit_tab:

    st.subheader(
        "신규 댓글 접수"
    )

    st.caption(

        "댓글은 SQLite에 먼저 저장되며, "

        "답변 생성은 BackgroundTasks에서 처리됩니다."
    )

    if not settings["auto_reply_enabled"]:

        st.warning(

            "자동 답변이 비활성화되어 있습니다. "

            "신규 댓글은 skipped 상태로 저장됩니다."
        )

    with st.form(
        "cm_submit_form"
    ):

        cols = st.columns(2)

        platform = cols[0].selectbox(

            "플랫폼",

            [

                "local",

                "youtube",

                "instagram",

                "blog"
            ]
        )

        author = cols[1].text_input(

            "작성자",

            value="test_user",

            max_chars=100
        )

        comment = st.text_area(

            "댓글 내용",

            placeholder=(
                "생바나나 100g의 단백질과 "
                "칼륨 함량을 알려줘."
            ),

            max_chars=2000,

            height=130
        )

        submitted = st.form_submit_button(

            "댓글 접수",

            type="primary",

            use_container_width=True
        )


    if submitted:

        if not comment.strip():

            st.warning(
                "댓글 내용을 입력하세요."
            )

        else:

            comment_id = (
                "FD-" + uuid.uuid4().hex
            )

            request_data = {

                "comment_id": comment_id,

                "comment": comment.strip(),

                "platform": platform,

                "author": author.strip() or None
            }

            # Preserve the ID before the request,
            # including when network errors occur.
            st.session_state["cm_last_comment_id"] = (
                comment_id
            )

            st.session_state["cm_last_request"] = (
                request_data
            )

            st.session_state["cm_last_receipt"] = None

            st.session_state["cm_receipt_latency"] = None

            try:

                start = time.perf_counter()

                receipt = submit_comment(

                    token=token,

                    **request_data
                )

                latency_ms = (

                    time.perf_counter()

                    - start

                ) * 1000

                st.session_state["cm_last_receipt"] = (
                    receipt
                )

                st.session_state["cm_receipt_latency"] = (
                    latency_ms
                )

            except APIError as error:

                render_api_error(error)


    # ==============================================
    # Latest Receipt
    # ==============================================

    last_id = st.session_state.get(
        "cm_last_comment_id"
    )

    receipt = st.session_state.get(
        "cm_last_receipt"
    )

    if last_id:

        st.divider()

        st.markdown(
            "### 최근 접수 결과"
        )

        st.code(

            last_id,

            language="text"
        )

        if receipt:

            cols = st.columns(3)

            cols[0].metric(

                "접수 상태",

                status_name(
                    receipt["status"]
                )
            )

            latency = st.session_state.get(
                "cm_receipt_latency"
            )

            cols[1].metric(

                "접수 응답 시간",

                (

                    f"{latency:.2f}ms"

                    if latency is not None

                    else "-"
                )
            )

            cols[2].metric(

                "중복 요청",

                (

                    "YES"

                    if receipt["duplicate"]

                    else "NO"
                )
            )

            st.success(
                receipt["message"]
            )

        else:

            st.warning(

                "접수 응답을 확인하지 못했습니다. "

                "동일한 댓글 ID로 다시 요청할 수 있습니다."
            )


        if st.button(

            "동일 댓글 재접수",

            key="cm_duplicate_submit"
        ):

            try:

                start = time.perf_counter()

                duplicate_receipt = submit_comment(

                    token=token,

                    **st.session_state[
                        "cm_last_request"
                    ]
                )

                st.session_state[
                    "cm_last_receipt"
                ] = duplicate_receipt

                st.session_state[
                    "cm_receipt_latency"
                ] = (

                    time.perf_counter()

                    - start

                ) * 1000

                st.rerun()

            except APIError as error:

                render_api_error(error)


        if st.button(

            "처리 상태 새로고침",

            key="cm_refresh_latest"
        ):

            st.rerun()


        try:

            detail = get_comment_detail(

                last_id,

                token
            )

            render_comment_detail(

                detail,

                token,

                "cm_latest"
            )

        except APIError as error:

            render_api_error(error)


# ==================================================
# 13. Comment History
# ==================================================

with history_tab:

    st.subheader(
        "댓글 처리 이력"
    )

    cols = st.columns(3)

    status_filter = cols[0].selectbox(

        "처리 상태",

        ["all", *STATUS_NAMES.keys()],

        format_func=lambda value: (

            "전체"

            if value == "all"

            else status_name(value)
        ),

        key="cm_history_status"
    )

    platform_filter = cols[1].text_input(

        "플랫폼 필터",

        placeholder="local",

        max_chars=50,

        key="cm_history_platform"
    )

    query_filter = cols[2].text_input(

        "댓글 검색",

        placeholder="바나나",

        max_chars=200,

        key="cm_history_query"
    )

    page_size = st.selectbox(

        "페이지당 표시 개수",

        [10, 20, 50, 100],

        index=1,

        key="cm_history_page_size"
    )


    # ==============================================
    # Reset Pagination When Filters Change
    # ==============================================

    filter_signature = (

        status_filter,

        platform_filter.strip(),

        query_filter.strip(),

        page_size
    )

    if (

        filter_signature

        != st.session_state[
            "cm_history_filter_signature"
        ]
    ):

        st.session_state[
            "cm_history_offset"
        ] = 0

        st.session_state[
            "cm_history_filter_signature"
        ] = filter_signature


    try:

        history = get_comments(

            token=token,

            status=(

                None

                if status_filter == "all"

                else status_filter
            ),

            platform=(
                platform_filter.strip() or None
            ),

            query=(
                query_filter.strip() or None
            ),

            limit=page_size,

            offset=st.session_state[
                "cm_history_offset"
            ]
        )

    except APIError as error:

        render_api_error(error)

        history = None


    if history is not None:

        records = history.get(
            "results",
            []
        )

        total = history.get(
            "total",
            0
        )

        offset = history.get(
            "offset",
            0
        )

        if records:

            st.caption(

                f"검색 결과 {total:,}건 | "

                f"{offset + 1}~"

                f"{offset + len(records)}건 표시"
            )

            df = pd.DataFrame(records)

            display_df = df[

                [

                    "comment_id",

                    "platform",

                    "author",

                    "comment",

                    "status",

                    "retry_count",

                    "created_at"
                ]

            ].copy()

            display_df["status"] = (

                display_df["status"]

                .map(status_name)
            )

            display_df["created_at"] = (

                display_df["created_at"]

                .map(format_datetime)
            )

            display_df = display_df.rename(

                columns={

                    "comment_id": "댓글 ID",

                    "platform": "플랫폼",

                    "author": "작성자",

                    "comment": "댓글 내용",

                    "status": "처리 상태",

                    "retry_count": "재시도",

                    "created_at": "접수 시각"
                }
            )

            st.dataframe(

                display_df,

                hide_index=True,

                use_container_width=True
            )


            st.download_button(

                "현재 페이지 이력 JSON 다운로드",

                data=json.dumps(

                    records,

                    ensure_ascii=False,

                    indent=2
                ).encode("utf-8"),

                file_name="comment_history.json",

                mime="application/json",

                key="cm_history_download"
            )


            # ======================================
            # Pagination
            # ======================================

            prev_col, next_col = st.columns(2)

            if prev_col.button(

                "이전 페이지",

                disabled=(offset == 0),

                key="cm_previous_page"
            ):

                st.session_state[
                    "cm_history_offset"
                ] = max(

                    0,

                    offset - page_size
                )

                st.rerun()

            if next_col.button(

                "다음 페이지",

                disabled=(

                    offset + len(records) >= total
                ),

                key="cm_next_page"
            ):

                st.session_state[
                    "cm_history_offset"
                ] = offset + page_size

                st.rerun()


            # ======================================
            # Comment Selection
            # ======================================

            st.divider()

            labels = {

                item["comment_id"]:

                    (

                        f"{item['comment_id']} | "

                        f"{item['comment'][:50]}"
                    )

                for item in records
            }

            selected_id = st.selectbox(

                "상세 조회할 댓글 선택",

                options=list(labels.keys()),

                format_func=lambda value: labels[value],

                key="cm_history_selected"
            )

            try:

                detail = get_comment_detail(

                    selected_id,

                    token
                )

                render_comment_detail(

                    detail,

                    token,

                    "cm_history"
                )

            except APIError as error:

                render_api_error(error)

        else:

            st.info(

                "현재 조회 조건에 해당하는 "

                "댓글이 없습니다."
            )

            if offset > 0:

                if st.button(
                    "첫 페이지로 이동"
                ):

                    st.session_state[
                        "cm_history_offset"
                    ] = 0

                    st.rerun()


# ==================================================
# 14. System Settings
# ==================================================

with settings_tab:

    st.subheader(
        "자동 댓글 답변 시스템 설정"
    )

    st.caption(

        "변경 사항은 SQLite에 저장되며 "

        "서버 재시작 후에도 유지됩니다."
    )

    version = st.session_state[
        "cm_settings_version"
    ]

    if st.button(

        "서버 설정 다시 불러오기",

        key="cm_reload_settings"
    ):

        st.session_state[
            "cm_settings_version"
        ] += 1

        st.rerun()


    with st.form(
        f"cm_settings_form_{version}"
    ):

        auto_reply_enabled = st.toggle(

            "자동 댓글 답변 활성화",

            value=settings[
                "auto_reply_enabled"
            ],

            key=f"cm_auto_reply_{version}"
        )

        tone_options = list(
            TONE_NAMES.keys()
        )

        reply_tone = st.selectbox(

            "답변 어조",

            tone_options,

            index=tone_options.index(

                settings["reply_tone"]
            ),

            format_func=lambda value: (
                TONE_NAMES[value]
            ),

            key=f"cm_reply_tone_{version}"
        )

        max_retries = st.slider(

            "최대 수동 재시도 횟수",

            min_value=0,

            max_value=3,

            value=int(

                settings["max_retries"]
            ),

            step=1,

            key=f"cm_max_retries_{version}"
        )

        save_settings = st.form_submit_button(

            "설정 저장",

            type="primary",

            use_container_width=True
        )


    if save_settings:

        try:

            update_system_settings(

                token=token,

                auto_reply_enabled=(
                    auto_reply_enabled
                ),

                reply_tone=reply_tone,

                max_retries=max_retries
            )

            st.session_state[
                "cm_settings_version"
            ] += 1

            st.rerun()

        except APIError as error:

            render_api_error(error)


    st.markdown(
        "#### 현재 서버 설정"
    )

    st.json(settings)

    st.caption(

        "마지막 설정 변경: "

        + format_datetime(
            settings["updated_at"]
        )
    )

    st.info(

        "자동 답변 설정 및 답변 어조는 "

        "신규 댓글 접수 시점에 적용됩니다. "

        "기존에 접수된 작업을 취소하지는 않습니다. "

        "재시도 횟수는 최초 실행 이후의 "

        "추가 수동 처리 횟수를 의미합니다."
    )


# ==================================================
# 15. Service Limitations
# ==================================================

st.divider()

render_limitations([

    "실제 SNS 게시 기능은 수행하지 않습니다.",

    "자동 생성된 답변은 사실 확인이 필요할 수 있습니다.",

    "BackgroundTasks는 영속적인 분산 작업 큐가 아닙니다.",

    "답변 어조 설정은 안내 문구를 변경하며 원본 AI 답변을 재작성하지 않습니다.",

    "댓글 원문과 작성자 정보는 SQLite에 저장됩니다."
])

render_disclaimer()
