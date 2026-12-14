
import streamlit as st

from frontend.api_client import (
    get_health,
    APIError
)


# ==================================================
# 1. Page Header
# ==================================================

def render_header(
    title,
    subtitle,
    section="INVESTIGATION"
):

    st.caption(
        f"FOOD DETECTIVE / {section}"
    )

    st.title(title)

    st.markdown(subtitle)

    st.divider()


# ==================================================
# 2. Backend Health Check
# ==================================================

@st.cache_data(
    ttl=15,
    show_spinner=False
)
def cached_health():

    try:

        return get_health()

    except APIError:

        return None


def render_sidebar():

    with st.sidebar:

        st.markdown(
            "## 🔎 FOOD DETECTIVE"
        )

        st.caption(
            "AI 식품 미스터리 조사국"
        )

        st.divider()

        health = cached_health()

        if health:

            st.success(
                "Backend Online"
            )

            st.caption(
                "FastAPI 연결 정상"
            )

            st.caption(
                f"API Version: "
                f"{health.get('version', '-')}"
            )

            st.caption(
                f"Device: "
                f"{health.get('device', '-')}"
            )

            if health.get(
                "gemini_configured"
            ):

                st.caption(
                    "Gemini: Configured"
                )

            else:

                st.warning(
                    "Gemini 설정 필요"
                )

        else:

            st.error(
                "Backend Offline"
            )

            st.caption(
                "FastAPI 서버 실행 상태를 "
                "확인해주세요."
            )

        if st.button(
            "서버 상태 새로고침",
            key="refresh_health",
            use_container_width=True
        ):

            cached_health.clear()

            st.rerun()

        st.divider()

        st.caption(
            "Machine Learning"
        )

        st.caption(
            "Computer Vision"
        )

        st.caption(
            "Retrieval-Augmented Generation"
        )

        st.caption(
            "Gemini AI Agent"
        )


# ==================================================
# 3. Common Disclaimer
# ==================================================

def render_disclaimer():

    st.divider()

    st.caption(

        "FOOD DETECTIVE는 식품 데이터와 "
        "AI 모델을 활용한 교육 및 조사용 서비스입니다. "

        "실제 원재료, 알레르기 성분, "
        "식품 안전성을 확정하거나 "
        "보증하지 않습니다."
    )


# ==================================================
# 4. API Error Display
# ==================================================

def render_api_error(error):

    st.error(str(error))

    status_code = getattr(
        error,
        "status_code",
        None
    )

    if status_code is not None:

        st.caption(
            f"HTTP Status: {status_code}"
        )


# ==================================================
# 5. Model Limitations
# ==================================================

def render_limitations(limitations):

    if not limitations:

        return

    with st.expander(
        "⚠️ 분석 한계 및 주의사항"
    ):

        for limitation in limitations:

            st.markdown(
                f"- {limitation}"
            )
