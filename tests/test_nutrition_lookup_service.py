
import json
import math

from backend.services.nutrition_lookup_service import (
    load_food_data,
    search_foods,
    get_food_nutrition
)


def test_nutrition_lookup_service():

    print("=" * 70)
    print("FOOD DETECTIVE - USDA LOOKUP SERVICE")
    print("=" * 70)

    food_info, nutrients = load_food_data()

    print("Food Records:", len(food_info))
    print("Nutrient Records:", len(nutrients))

    assert len(food_info) == 6636

    assert not nutrients.empty

    assert load_food_data()[0] is food_info

    print("Data Loading: PASS")
    print("Data Cache: PASS")

    # 1. 한국어 식품명 검색
    test_queries = [
        "사과",
        "바나나",
        "당근",
        "닭고기",
        "우유"
    ]

    for query in test_queries:

        result = search_foods(
            query,
            limit=5
        )

        assert result["status"] == "success"
        assert result["total_matches"] > 0
        assert result["returned_count"] <= 5

        print("\nSearch Query:", query)

        print(
            "Total Matches:",
            result["total_matches"]
        )

        for food in result["results"]:

            print(
                food["food_id"],
                food["food_name"]
            )

        print("Search: PASS")

    # 2. 생사과 영양성분 조회
    apple_result = get_food_nutrition(
        "9003",
        nutrient_names=[
            "열량",
            "단백질",
            "지방"
        ]
    )

    assert apple_result["status"] == "success"

    assert (
        apple_result["food"]["food_name"]
        == "Apples, raw, with skin"
    )

    assert apple_result["nutrient_count"] > 0

    print("\n[APPLE NUTRITION]")

    print(
        json.dumps(
            apple_result,
            ensure_ascii=False,
            indent=4,
            allow_nan=False
        )
    )

    print("Apple Lookup: PASS")

    # 3. 생바나나 영양성분 조회
    banana_result = get_food_nutrition(
        "9040",
        nutrient_names=[
            "단백질",
            "칼륨"
        ]
    )

    assert banana_result["status"] == "success"

    assert (
        banana_result["food"]["food_name"]
        == "Bananas, raw"
    )

    banana_values = {
        item["nutrient_name"]: item["value"]

        for item in banana_result["nutrients"]
    }

    assert math.isclose(
        banana_values["Protein"],
        1.09,
        abs_tol=1e-6
    )

    assert math.isclose(
        banana_values["Potassium, K"],
        358.0,
        abs_tol=1e-6
    )

    print("\n[BANANA NUTRITION]")

    print(
        json.dumps(
            banana_result,
            ensure_ascii=False,
            indent=4,
            allow_nan=False
        )
    )

    print("Banana Nutrient Values: PASS")

    # 4. 존재하지 않는 식품 검색
    no_food = search_foods(
        "nonexistent_food_fd_999999"
    )

    assert no_food["total_matches"] == 0

    print("\nEmpty Search Handling: PASS")

    # 5. 존재하지 않는 식품 ID
    invalid_food = get_food_nutrition(
        "FD_INVALID_999999"
    )

    assert invalid_food["status"] == "not_found"

    print("Unknown Food ID Handling: PASS")

    # 6. 잘못된 입력
    invalid_cases = [
        {"query": "", "limit": 5},
        {"query": "apple", "limit": 0},
        {"query": "apple", "limit": 101},
        {"query": "apple", "limit": -1}
    ]

    for case in invalid_cases:

        try:
            search_foods(**case)

        except ValueError:
            print("Invalid Input Rejection: PASS")

        else:
            raise AssertionError(
                f"Input was not rejected: {case}"
            )

    print("=" * 70)
    print("USDA LOOKUP SERVICE VALIDATION: PASS")
    print("=" * 70)


if __name__ == "__main__":

    test_nutrition_lookup_service()
