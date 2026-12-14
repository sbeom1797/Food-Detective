
import re
import time

import pandas as pd

from functools import lru_cache

from backend.core.config import (
    FOOD_INFO_PATH,
    NUTRIENTS_PATH
)


FOOD_NAME_ALIASES = {
    "사과": ["apple", "apples"],
    "바나나": ["banana", "bananas"],
    "오렌지": ["orange", "oranges"],
    "포도": ["grape", "grapes"],
    "딸기": ["strawberry", "strawberries"],
    "수박": ["watermelon"],
    "복숭아": ["peach", "peaches"],
    "당근": ["carrot", "carrots"],
    "감자": ["potato", "potatoes"],
    "고구마": ["sweet potato", "sweet potatoes"],
    "양파": ["onion", "onions"],
    "토마토": ["tomato", "tomatoes"],
    "브로콜리": ["broccoli"],
    "시금치": ["spinach"],
    "쌀": ["rice"],
    "밀": ["wheat"],
    "귀리": ["oat", "oats"],
    "콩": ["bean", "beans", "soybeans"],
    "두부": ["tofu"],
    "쇠고기": ["beef"],
    "소고기": ["beef"],
    "돼지고기": ["pork"],
    "닭고기": ["chicken"],
    "연어": ["salmon"],
    "참치": ["tuna"],
    "우유": ["milk"],
    "달걀": ["egg", "eggs"],
    "계란": ["egg", "eggs"],
    "치즈": ["cheese"],
    "요거트": ["yogurt"],
    "버터": ["butter"]
}



NUTRIENT_ALIASES = {

    # ==========================================
    # 1. Energy
    # ==========================================

    "열량": "Energy",
    "칼로리": "Energy",
    "에너지": "Energy",
    "energy": "Energy",
    "calorie": "Energy",
    "calories": "Energy",

    # ==========================================
    # 2. Macronutrients
    # ==========================================

    "단백질": "Protein",
    "protein": "Protein",

    "지방": "Total lipid (fat)",
    "총지방": "Total lipid (fat)",
    "fat": "Total lipid (fat)",
    "total fat": "Total lipid (fat)",
    "total lipid": "Total lipid (fat)",

    "탄수화물": "Carbohydrate, by difference",
    "carbohydrate": "Carbohydrate, by difference",
    "carbohydrates": "Carbohydrate, by difference",
    "total carbohydrate": "Carbohydrate, by difference",
    "carbs": "Carbohydrate, by difference",

    # ==========================================
    # 3. Minerals
    # ==========================================

    "칼륨": "Potassium, K",
    "potassium": "Potassium, K",

    "나트륨": "Sodium, Na",
    "sodium": "Sodium, Na",

    "칼슘": "Calcium, Ca",
    "calcium": "Calcium, Ca",

    "철분": "Iron, Fe",
    "철": "Iron, Fe",
    "iron": "Iron, Fe",

    "마그네슘": "Magnesium, Mg",
    "magnesium": "Magnesium, Mg",

    "인": "Phosphorus, P",
    "phosphorus": "Phosphorus, P",

    "아연": "Zinc, Zn",
    "zinc": "Zinc, Zn",

    "구리": "Copper, Cu",
    "copper": "Copper, Cu",

    "망간": "Manganese, Mn",
    "manganese": "Manganese, Mn",

    "셀레늄": "Selenium, Se",
    "selenium": "Selenium, Se",

    "불소": "Fluoride, F",
    "fluoride": "Fluoride, F",

    # ==========================================
    # 4. Fiber and Sugars
    # ==========================================

    "식이섬유": "Fiber, total dietary",
    "섬유질": "Fiber, total dietary",
    "fiber": "Fiber, total dietary",
    "dietary fiber": "Fiber, total dietary",
    "total dietary fiber": "Fiber, total dietary",

    "당류": "Sugars, total",
    "sugar": "Sugars, total",
    "sugars": "Sugars, total",
    "total sugars": "Sugars, total",

    # ==========================================
    # 5. Vitamins
    # ==========================================

    "비타민C": "Vitamin C, total ascorbic acid",
    "비타민 C": "Vitamin C, total ascorbic acid",
    "vitamin c": "Vitamin C, total ascorbic acid",
    "ascorbic acid": "Vitamin C, total ascorbic acid",

    "비타민B12": "Vitamin B-12",
    "비타민 B12": "Vitamin B-12",
    "vitamin b12": "Vitamin B-12",
    "vitamin b-12": "Vitamin B-12",

    "비타민B6": "Vitamin B-6",
    "비타민 B6": "Vitamin B-6",
    "vitamin b6": "Vitamin B-6",
    "vitamin b-6": "Vitamin B-6",

    # ==========================================
    # 6. Fatty acids
    # ==========================================

    "콜레스테롤": "Cholesterol",
    "cholesterol": "Cholesterol",

    "포화지방": "Fatty acids, total saturated",
    "saturated fat": "Fatty acids, total saturated",
    "saturated fatty acids": "Fatty acids, total saturated",

    "단일불포화지방": "Fatty acids, total monounsaturated",
    "monounsaturated fat": "Fatty acids, total monounsaturated",

    "다중불포화지방": "Fatty acids, total polyunsaturated",
    "polyunsaturated fat": "Fatty acids, total polyunsaturated",

    # ==========================================
    # 7. Other nutrients
    # ==========================================

    "수분": "Water",
    "water": "Water",

    "회분": "Ash",
    "ash": "Ash",

    "카페인": "Caffeine",
    "caffeine": "Caffeine"
}


# 대소문자 및 앞뒤 공백 정규화
NUTRIENT_ALIASES = {
    key.strip().casefold(): value
    for key, value in NUTRIENT_ALIASES.items()
}


def normalize_nutrient_name(name: str) -> str:

    if not isinstance(name, str):

        raise TypeError(
            "Nutrient name must be a string."
        )

    cleaned = name.strip()

    if not cleaned:

        raise ValueError(
            "Nutrient name cannot be empty."
        )

    return NUTRIENT_ALIASES.get(
        cleaned.casefold(),
        cleaned
    )



def dataframe_records(frame):

    return (
        frame.astype(object)
        .where(pd.notna(frame), None)
        .to_dict(orient="records")
    )


@lru_cache(maxsize=1)
def load_food_data():

    food_info = pd.read_csv(
        FOOD_INFO_PATH,
        dtype={"food_id": str}
    )

    nutrients = pd.read_csv(
        NUTRIENTS_PATH,
        dtype={"food_id": str}
    )

    required_food_columns = {
        "food_id",
        "food_name",
        "food_group"
    }

    required_nutrient_columns = {
        "food_id",
        "nutrient_name",
        "unit",
        "value"
    }

    if not required_food_columns.issubset(
        food_info.columns
    ):
        raise ValueError(
            "Invalid food information schema."
        )

    if not required_nutrient_columns.issubset(
        nutrients.columns
    ):
        raise ValueError(
            "Invalid nutrient data schema."
        )

    if not food_info["food_id"].is_unique:
        raise ValueError("Duplicate food IDs.")

    food_info["food_name"] = (
        food_info["food_name"].fillna("")
    )

    return food_info, nutrients


def validate_limit(limit):

    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= 100
    ):
        raise ValueError(
            "limit must be an integer between 1 and 100."
        )


def search_foods(query, limit=20):

    started = time.perf_counter()

    validate_limit(limit)

    query = str(query).strip()

    if not query or len(query) > 200:
        raise ValueError("Invalid food query.")

    food_info, _ = load_food_data()

    search_terms = FOOD_NAME_ALIASES.get(
        query,
        [query.lower()]
    )

    names = food_info["food_name"].str.lower()

    matched = pd.Series(
        False,
        index=food_info.index
    )

    primary_match = matched.copy()

    for term in search_terms:

        escaped = re.escape(term.lower())

        matched |= names.str.contains(
            rf"\b{escaped}\b",
            regex=True,
            na=False
        )

        primary_match |= names.str.contains(
            rf"^{escaped}\b",
            regex=True,
            na=False
        )

    results = food_info.loc[matched].copy()

    results["primary_match"] = (
        primary_match.loc[results.index]
    )

    results["name_length"] = (
        results["food_name"].str.len()
    )

    results = results.sort_values(
        [
            "primary_match",
            "name_length",
            "food_name"
        ],
        ascending=[False, True, True]
    )

    total_matches = len(results)

    results = results.head(limit).drop(
        columns=["primary_match", "name_length"]
    )

    return {
        "status": "success",
        "query": query,
        "search_terms": search_terms,
        "source": "USDA",
        "total_matches": total_matches,
        "returned_count": len(results),
        "results": dataframe_records(results),
        "latency_ms": (
            time.perf_counter() - started
        ) * 1000
    }



def get_food_nutrition(
    food_id,
    nutrient_names=None
):

    started = time.perf_counter()

    food_id = str(food_id).strip()

    if not food_id:

        raise ValueError(
            "Food ID is required."
        )

    food_info, nutrients = load_food_data()

    # ==========================================
    # 1. 식품 ID 조회
    # ==========================================

    food = food_info.loc[
        food_info["food_id"].eq(food_id)
    ]

    if food.empty:

        return {
            "status": "not_found",
            "food_id": food_id,
            "source": "USDA",
            "nutrients": []
        }

    # ==========================================
    # 2. 해당 식품의 영양성분 조회
    # ==========================================

    selected = nutrients.loc[
        nutrients["food_id"].eq(food_id)
    ].copy()

    # ==========================================
    # 3. 영양성분 명칭 정규화 및 필터링
    # ==========================================

    if nutrient_names is not None:

        if isinstance(nutrient_names, str):

            nutrient_names = [nutrient_names]

        normalized = {

            normalize_nutrient_name(name)
            .strip()
            .casefold()

            for name in nutrient_names
        }

        selected = selected.loc[

            selected["nutrient_name"]
            .str.strip()
            .str.casefold()
            .isin(normalized)

        ].copy()

    # ==========================================
    # 4. 응답 데이터 구성
    # ==========================================

    selected = selected.drop(
        columns=["food_id"]
    )

    return {

        "status": "success",

        "source": "USDA",

        "food": dataframe_records(food)[0],

        "reference_weight_g": 100,

        "nutrient_count": len(selected),

        "nutrients": dataframe_records(
            selected
        ),

        "latency_ms": (
            time.perf_counter() - started
        ) * 1000,

        "limitations": [
            "Values are based on USDA reference data.",
            "Actual nutrient values may vary.",
            "Missing nutrient values do not mean zero.",
            "Food name and preparation method must be checked."
        ]
    }



def clear_food_lookup_cache():

    load_food_data.cache_clear()
