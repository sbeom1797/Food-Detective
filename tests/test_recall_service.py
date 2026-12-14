
import json

import pandas as pd

from backend.services.recall_service import (
    load_recall_data,
    search_food_recalls,
    get_recall_by_id,
    get_recall_statistics
)


def test_recall_service():

    print("=" * 70)
    print("FOOD DETECTIVE - FOOD RECALL SERVICE")
    print("=" * 70)

    frame = load_recall_data()

    print("Recall Dataset Shape:", frame.shape)

    assert len(frame) == 399

    assert frame["recall_id"].is_unique

    assert load_recall_data() is frame

    print("Data Loading: PASS")
    print("Recall ID Integrity: PASS")
    print("Data Cache: PASS")

    # 1. 기본 검색
    latest = search_food_recalls(
        limit=5
    )

    assert latest["total_matches"] == 399

    assert latest["returned_count"] == 5

    print("\n[LATEST RECALL RECORDS]")

    for record in latest["results"]:

        print(
            record["recall_id"],
            record["product_name"],
            record["recall_grade"]
        )

    print("Default Search: PASS")

    # 2. 회수 사유 검색
    for reason in [
        "잔류농약",
        "대장균"
    ]:

        result = search_food_recalls(
            recall_reason=reason,
            limit=10
        )

        expected = frame[
            frame["recall_reason"]
            .astype("string")
            .str.contains(
                reason,
                regex=False,
                na=False
            )
        ]

        assert (
            result["total_matches"]
            == len(expected)
        )

        print("\nRecall Reason:", reason)

        print(
            "Total Matches:",
            result["total_matches"]
        )

        for record in result["results"]:

            assert reason in record["recall_reason"]

        print("Recall Reason Search: PASS")

    # 3. 실제 제품명 검색
    sample = frame.dropna(
        subset=["product_name"]
    ).iloc[0]

    product_name = str(
        sample["product_name"]
    )

    product_result = search_food_recalls(
        product_name=product_name,
        limit=100
    )

    assert product_result["total_matches"] > 0

    print("\nProduct:", product_name)

    print("Product Name Search: PASS")

    # 4. 실제 바코드 검색
    valid_barcodes = frame.loc[
        frame["barcode"].notna()
        & frame["barcode"].str.strip().ne("")
        & frame["barcode"].str.strip().str.fullmatch(
            r"\d+",
            na=False
        )
    ]

    assert not valid_barcodes.empty

    sample_barcode = str(
        valid_barcodes.iloc[0]["barcode"]
    ).strip()

    barcode_result = search_food_recalls(
        barcode=sample_barcode,
        limit=100
    )

    assert barcode_result["total_matches"] > 0

    for record in barcode_result["results"]:

        assert (
            str(record["barcode"]).strip()
            == sample_barcode
        )

    print("\nBarcode:", sample_barcode)

    print("Exact Barcode Search: PASS")

    # 5. 회수 ID 직접 조회
    sample_id = str(
        sample["recall_id"]
    )

    id_result = get_recall_by_id(
        sample_id
    )

    assert id_result["status"] == "success"

    assert (
        id_result["record"]["recall_id"]
        == sample_id
    )

    print("\n[RECALL ID LOOKUP]")

    print(
        json.dumps(
            id_result,
            ensure_ascii=False,
            indent=4,
            allow_nan=False
        )
    )

    print("Recall ID Lookup: PASS")

    # 6. 회수 등급 필터
    grades = frame[
        "recall_grade"
    ].dropna().unique()

    assert len(grades) > 0

    for grade in grades:

        if not str(grade).strip():
            continue

        result = search_food_recalls(
            recall_grade=str(grade),
            limit=5
        )

        assert result["total_matches"] > 0

        for record in result["results"]:

            assert (
                str(record["recall_grade"]).strip()
                == str(grade).strip()
            )

    print("\nRecall Grade Filter: PASS")

    # 7. 날짜 필터
    valid_dates = frame[
        "registered_datetime"
    ].dropna()

    test_date = valid_dates.max().normalize()

    date_result = search_food_recalls(
        start_date=test_date.date().isoformat(),
        end_date=test_date.date().isoformat(),
        limit=100
    )

    expected_count = int(
        frame["registered_datetime"]
        .dt.normalize()
        .eq(test_date)
        .sum()
    )

    assert (
        date_result["total_matches"]
        == expected_count
    )

    print("Date Range Filter: PASS")

    # 8. 존재하지 않는 제품
    missing = search_food_recalls(
        product_name="FD_UNKNOWN_PRODUCT_99999"
    )

    assert missing["total_matches"] == 0

    assert missing["results"] == []

    print("Empty Search Handling: PASS")

    # 9. 존재하지 않는 회수 ID
    missing_id = get_recall_by_id(
        "FD_INVALID_999999"
    )

    assert missing_id["status"] == "not_found"

    print("Unknown Recall ID: PASS")

    # 10. 통계 검증
    statistics = get_recall_statistics()

    assert statistics["total_records"] == 399

    assert sum(
        statistics["grade_distribution"].values()
    ) == 399

    assert sum(
        statistics["category_distribution"].values()
    ) == 399

    print("\n[RECALL STATISTICS]")

    print(
        json.dumps(
            statistics,
            ensure_ascii=False,
            indent=4,
            allow_nan=False
        )
    )

    print("Recall Statistics: PASS")

    # 11. 잘못된 입력 거부
    invalid_cases = [
        {"limit": 0},
        {"limit": 101},
        {
            "start_date": "2026-12-31",
            "end_date": "2026-01-01"
        }
    ]

    for case in invalid_cases:

        try:

            search_food_recalls(**case)

        except ValueError:

            print("Invalid Input Rejection: PASS")

        else:

            raise AssertionError(
                f"Invalid input accepted: {case}"
            )

    print("=" * 70)
    print("FOOD RECALL SERVICE VALIDATION: PASS")
    print("=" * 70)


if __name__ == "__main__":

    test_recall_service()
