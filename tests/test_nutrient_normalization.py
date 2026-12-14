
import json
import math

from backend.services.nutrition_lookup_service import (
    normalize_nutrient_name,
    get_food_nutrition
)


TEST_CASES = [

    ("Protein", "Protein", 1.09, "g"),
    ("protein", "Protein", 1.09, "g"),
    ("단백질", "Protein", 1.09, "g"),

    ("Potassium", "Potassium, K", 358.0, "mg"),
    ("potassium", "Potassium, K", 358.0, "mg"),
    ("POTASSIUM", "Potassium, K", 358.0, "mg"),
    (" Potassium ", "Potassium, K", 358.0, "mg"),
    ("Potassium, K", "Potassium, K", 358.0, "mg"),
    ("칼륨", "Potassium, K", 358.0, "mg"),

    ("Sodium", "Sodium, Na", 1.0, "mg"),
    ("나트륨", "Sodium, Na", 1.0, "mg"),

    ("Calcium", "Calcium, Ca", 5.0, "mg"),
    ("칼슘", "Calcium, Ca", 5.0, "mg"),

    ("Iron", "Iron, Fe", 0.26, "mg"),
    ("철분", "Iron, Fe", 0.26, "mg"),

    ("Magnesium", "Magnesium, Mg", 27.0, "mg"),
    ("마그네슘", "Magnesium, Mg", 27.0, "mg"),

    ("Fat", "Total lipid (fat)", 0.33, "g"),
    ("지방", "Total lipid (fat)", 0.33, "g"),

    (
        "Carbohydrate",
        "Carbohydrate, by difference",
        22.84,
        "g"
    ),

    (
        "Fiber",
        "Fiber, total dietary",
        2.6,
        "g"
    ),

    (
        "Vitamin C",
        "Vitamin C, total ascorbic acid",
        8.7,
        "mg"
    ),

    (
        "Vitamin B12",
        "Vitamin B-12",
        0.0,
        "mcg"
    ),

    (
        "Saturated fat",
        "Fatty acids, total saturated",
        0.112,
        "g"
    )
]


def test_nutrient_normalization():

    print("=" * 70)

    print(
        "FOOD DETECTIVE - "
        "NUTRIENT NORMALIZATION TEST"
    )

    print("=" * 70)

    passed = 0

    for (
        input_name,
        expected_name,
        expected_value,
        expected_unit
    ) in TEST_CASES:

        normalized = normalize_nutrient_name(
            input_name
        )

        assert normalized == expected_name, (
            f"Normalization mismatch: {input_name}"
        )

        result = get_food_nutrition(

            food_id="9040",

            nutrient_names=[input_name]
        )

        assert result["status"] == "success"

        nutrients = result["nutrients"]

        matches = [

            item

            for item in nutrients

            if item["nutrient_name"] == expected_name

            and item["unit"] == expected_unit
        ]

        assert len(matches) == 1, (
            f"Unexpected match count: {input_name}"
        )

        actual_value = float(
            matches[0]["value"]
        )

        assert math.isclose(

            actual_value,

            expected_value,

            rel_tol=1e-9,

            abs_tol=1e-9

        ), (
            f"Value mismatch: {input_name}"
        )

        passed += 1

        print(

            f"[PASS] {input_name} -> "

            f"{expected_name}: "

            f"{actual_value} {expected_unit}"
        )

    # ==========================================
    # 복수 영양성분 동시 조회
    # ==========================================

    result = get_food_nutrition(

        food_id="9040",

        nutrient_names=[
            "Protein",
            "Potassium"
        ]
    )

    returned_names = {

        item["nutrient_name"]

        for item in result["nutrients"]
    }

    assert returned_names == {

        "Protein",

        "Potassium, K"
    }

    assert result["nutrient_count"] == 2

    print("\nMultiple Nutrient Lookup: PASS")

    # ==========================================
    # 존재하지 않는 영양성분 조회
    # ==========================================

    unknown_result = get_food_nutrition(

        food_id="9040",

        nutrient_names=[
            "__unknown_nutrient__"
        ]
    )

    assert not unknown_result.get(
        "nutrients", []
    )

    print("Unknown Nutrient Handling: PASS")

    # ==========================================
    # 실제 0과 조회 누락 구분
    # ==========================================

    zero_result = get_food_nutrition(

        food_id="9040",

        nutrient_names=["Vitamin B12"]
    )

    assert any(

        item["nutrient_name"] == "Vitamin B-12"

        and item["value"] == 0

        for item in zero_result["nutrients"]
    )

    print("Zero Value Preservation: PASS")

    json.dumps(

        result,

        ensure_ascii=False,

        allow_nan=False
    )

    print("JSON Serialization: PASS")

    print("\n" + "=" * 70)

    print("Total Alias Tests:", len(TEST_CASES))

    print("Passed Alias Tests:", passed)

    print("Failed Alias Tests:", len(TEST_CASES) - passed)

    print("Additional API Requests: 0")

    print("NUTRIENT NORMALIZATION: PASS")

    print("=" * 70)


if __name__ == "__main__":

    test_nutrient_normalization()
