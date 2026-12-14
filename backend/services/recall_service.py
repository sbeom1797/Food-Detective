
import time
import json

import pandas as pd

from functools import lru_cache

from backend.core.config import (
    FOOD_RECALL_PATH
)


SEARCHABLE_COLUMNS = [
    "product_name",
    "manufacturer",
    "barcode",
    "recall_reason",
    "food_category",
    "food_type"
]


@lru_cache(maxsize=1)
def load_recall_data():

    frame = pd.read_parquet(
        FOOD_RECALL_PATH
    )

    required_columns = {
        "recall_id",
        "product_name",
        "manufacturer",
        "barcode",
        "recall_reason",
        "recall_grade",
        "registered_datetime"
    }

    missing = (
        required_columns - set(frame.columns)
    )

    if missing:

        raise ValueError(
            f"Missing recall columns: {sorted(missing)}"
        )

    frame = frame.copy()

    frame["recall_id"] = (
        frame["recall_id"].astype("string")
    )

    frame["barcode"] = (
        frame["barcode"].astype("string")
    )

    frame["registered_datetime"] = (
        pd.to_datetime(
            frame["registered_datetime"],
            errors="coerce"
        )
    )

    if not frame["recall_id"].is_unique:
        raise ValueError("Duplicate recall IDs.")

    return frame


def to_json_records(frame):

    return json.loads(
        frame.to_json(
            orient="records",
            force_ascii=False,
            date_format="iso"
        )
    )


def validate_recall_limit(limit):

    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= 100
    ):

        raise ValueError(
            "limit must be between 1 and 100."
        )


def apply_text_filter(
    frame,
    column,
    value,
    exact=False
):

    if value is None:

        return frame

    value = str(value).strip()

    if not value:

        return frame

    if len(value) > 200:

        raise ValueError(
            "Search value is too long."
        )

    values = (
        frame[column]
        .astype("string")
        .fillna("")
        .str.strip()
    )

    if exact:

        mask = values.str.casefold().eq(
            value.casefold()
        )

    else:

        mask = values.str.contains(
            value,
            case=False,
            regex=False,
            na=False
        )

    return frame.loc[mask]


def search_food_recalls(
    query=None,
    product_name=None,
    manufacturer=None,
    barcode=None,
    recall_reason=None,
    recall_grade=None,
    start_date=None,
    end_date=None,
    limit=20
):

    started = time.perf_counter()

    validate_recall_limit(limit)

    source_data = load_recall_data()

    results = source_data.copy()

    # 1. 통합 검색
    if query is not None:

        query = str(query).strip()

        if len(query) > 200:

            raise ValueError(
                "Search query is too long."
            )

        if query:

            mask = pd.Series(
                False,
                index=results.index
            )

            for column in SEARCHABLE_COLUMNS:

                if column not in results.columns:
                    continue

                mask |= (
                    results[column]
                    .astype("string")
                    .fillna("")
                    .str.contains(
                        query,
                        case=False,
                        regex=False,
                        na=False
                    )
                )

            results = results.loc[mask]

    # 2. 세부 조건 검색
    filters = [
        ("product_name", product_name, False),
        ("manufacturer", manufacturer, False),
        ("barcode", barcode, True),
        ("recall_reason", recall_reason, False),
        ("recall_grade", recall_grade, True)
    ]

    for column, value, exact in filters:

        results = apply_text_filter(
            results,
            column,
            value,
            exact=exact
        )

    # 3. 날짜 필터
    start = (
        pd.Timestamp(start_date).normalize()
        if start_date is not None
        else None
    )

    end = (
        pd.Timestamp(end_date).normalize()
        if end_date is not None
        else None
    )

    if (
        start is not None
        and end is not None
        and start > end
    ):

        raise ValueError(
            "start_date must not exceed end_date."
        )

    if start is not None:

        results = results.loc[
            results["registered_datetime"].ge(
                start
            )
        ]

    if end is not None:

        results = results.loc[
            results["registered_datetime"].lt(
                end + pd.Timedelta(days=1)
            )
        ]

    # 4. 최신 등록일 순서
    results = results.sort_values(
        "registered_datetime",
        ascending=False,
        na_position="last"
    )

    total_matches = len(results)

    results = results.head(limit)

    # 5. 사용자에게 전달할 필드
    output_columns = [
        "recall_id",
        "product_name",
        "manufacturer",
        "recall_reason",
        "recall_grade",
        "barcode",
        "food_category",
        "food_type",
        "manufactured_date",
        "expiration_date",
        "recall_method",
        "registered_datetime",
        "image_url"
    ]

    available_columns = [
        column
        for column in output_columns
        if column in results.columns
    ]

    output = results[available_columns]

    latest_date = (
        source_data["registered_datetime"].max()
    )

    return {
        "status": "success",
        "source": "식품안전나라",
        "dataset_records": len(source_data),
        "latest_registered_date": (
            latest_date.isoformat()
            if pd.notna(latest_date)
            else None
        ),
        "total_matches": total_matches,
        "returned_count": len(output),
        "results": to_json_records(output),
        "latency_ms": (
            time.perf_counter() - started
        ) * 1000,
        "limitations": [
            "수집된 회수·판매중지 데이터 기준입니다.",
            "실시간 회수 정보를 보장하지 않습니다.",
            "검색 결과가 없다고 안전한 식품이라는 뜻은 아닙니다.",
            "제품명, 제조사, 제조일자, 소비기한 등을 함께 확인해야 합니다."
        ]
    }


def get_recall_by_id(recall_id):

    recall_id = str(recall_id).strip()

    if not recall_id:

        raise ValueError(
            "Recall ID is required."
        )

    frame = load_recall_data()

    selected = frame.loc[
        frame["recall_id"].eq(recall_id)
    ]

    if selected.empty:

        return {
            "status": "not_found",
            "source": "식품안전나라",
            "recall_id": recall_id,
            "record": None
        }

    return {
        "status": "success",
        "source": "식품안전나라",
        "recall_id": recall_id,
        "record": to_json_records(selected)[0]
    }


def get_recall_statistics():

    frame = load_recall_data()

    grade_counts = (
        frame["recall_grade"]
        .fillna("미제공")
        .value_counts()
    )

    category_counts = (
        frame["food_category"]
        .fillna("미제공")
        .value_counts()
    )

    return {
        "status": "success",
        "source": "식품안전나라",
        "total_records": len(frame),
        "grade_distribution": {
            str(key): int(value)

            for key, value in grade_counts.items()
        },
        "category_distribution": {
            str(key): int(value)

            for key, value in category_counts.items()
        },
        "limitations": [
            "수집된 데이터 스냅샷에 대한 통계입니다.",
            "전체 기간의 회수 발생률을 의미하지 않습니다."
        ]
    }


def clear_recall_cache():

    load_recall_data.cache_clear()
