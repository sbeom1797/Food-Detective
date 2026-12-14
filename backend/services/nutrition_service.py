import json
import math
import time
import joblib
import numpy as np
import pandas as pd

from functools import lru_cache
from numbers import Real

from backend.core.config import (
    MODEL_DIR,
    ML_FULL_MODEL_PATH,
    ML_BASIC_MODEL_PATH,
    ML_METADATA_PATH
)


SELECTION_CONFIG_PATH = (
    MODEL_DIR / "selection_config.json"
)


MODEL_PATHS = {
    "full": ML_FULL_MODEL_PATH,
    "basic": ML_BASIC_MODEL_PATH
}


CLASS_MAPPING = {
    0: "Plant-based",
    1: "Animal-based"
}


CLASS_MAPPING_KO = {
    0: "식물성",
    1: "동물성"
}


@lru_cache(maxsize=1)
def load_selection_config():

    with SELECTION_CONFIG_PATH.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        return json.load(file)


@lru_cache(maxsize=1)
def load_model_metadata():

    with ML_METADATA_PATH.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        return json.load(file)


def normalize_mode(mode):

    mode = str(mode).strip().lower()

    if mode not in MODEL_PATHS:

        raise ValueError(
            "mode must be 'full' or 'basic'."
        )

    return mode


@lru_cache(maxsize=2)
def load_nutrition_model(mode):

    mode = normalize_mode(mode)

    model_path = MODEL_PATHS[mode]

    if not model_path.is_file():

        raise FileNotFoundError(
            f"Model not found: {model_path.name}"
        )

    model = joblib.load(model_path)

    if not hasattr(model, "predict_proba"):

        raise TypeError(
            "Model does not support predict_proba."
        )

    return model


def get_required_features(mode="basic"):

    mode = normalize_mode(mode)

    config = load_selection_config()

    return list(config[mode]["features"])


def validate_nutrition_input(
    nutrition,
    mode="basic"
):

    mode = normalize_mode(mode)

    if not isinstance(nutrition, dict):

        raise TypeError(
            "Nutrition input must be a dictionary."
        )

    features = get_required_features(mode)

    missing_features = [
        feature
        for feature in features
        if feature not in nutrition
    ]

    if missing_features:

        raise ValueError(
            f"Missing features: {missing_features}"
        )

    unknown_features = [
        feature
        for feature in nutrition
        if feature not in features
    ]

    if unknown_features:

        raise ValueError(
            f"Unknown features: {unknown_features}"
        )

    validated = {}

    for feature in features:

        value = nutrition[feature]

        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
        ):

            raise ValueError(
                f"{feature} must be numeric."
            )

        value = float(value)

        if not math.isfinite(value):

            raise ValueError(
                f"{feature} must be finite."
            )

        if value < 0:

            raise ValueError(
                f"{feature} cannot be negative."
            )

        validated[feature] = value

    return validated


def predict_food_origin(
    nutrition,
    mode="basic"
):

    started = time.perf_counter()

    mode = normalize_mode(mode)

    validated = validate_nutrition_input(
        nutrition,
        mode
    )

    features = get_required_features(mode)

    model = load_nutrition_model(mode)

    config = load_selection_config()

    input_df = pd.DataFrame(
        [validated],
        columns=features
    )

    if hasattr(model, "feature_names_in_"):

        expected_features = list(
            model.feature_names_in_
        )

        if expected_features != features:

            raise ValueError(
                "Model feature configuration mismatch."
            )

    prediction = int(
        model.predict(input_df)[0]
    )

    probabilities = model.predict_proba(
        input_df
    )[0]

    classes = [
        int(value)
        for value in model.classes_
    ]

    if set(classes) != {0, 1}:

        raise ValueError(
            "Unexpected model classes."
        )

    probability_map = {
        class_id: float(probability)

        for class_id, probability

        in zip(classes, probabilities)
    }

    if not np.isclose(
        sum(probability_map.values()),
        1.0
    ):

        raise ValueError(
            "Invalid probability sum."
        )

    latency_ms = (
        time.perf_counter() - started
    ) * 1000

    return {

        "status": "success",

        "mode": mode,

        "model": config[mode]["model"],

        "predicted_class": prediction,

        "predicted_label":
            CLASS_MAPPING[prediction],

        "predicted_label_ko":
            CLASS_MAPPING_KO[prediction],

        "probabilities": {

            "plant_based":
                probability_map[0],

            "animal_based":
                probability_map[1]
        },

        "confidence":
            probability_map[prediction],

        "probability_calibrated": False,

        "feature_count": len(features),

        "input_nutrition": validated,

        "reference_weight_g": 100,

        "latency_ms": latency_ms,

        "limitations": [

            "Prediction is based on USDA food-group labels.",

            "Model probabilities are not calibrated.",

            "Prediction does not verify actual ingredients.",

            "Not suitable for vegan or allergen certification."
        ]
    }


def clear_nutrition_cache():

    load_nutrition_model.cache_clear()

    load_selection_config.cache_clear()

    load_model_metadata.cache_clear()