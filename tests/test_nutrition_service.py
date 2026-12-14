import json
import numpy as np
import pandas as pd

from backend.core.config import (
    PROCESSED_DATA_DIR
)

from backend.services.nutrition_service import (
    get_required_features,
    load_nutrition_model,
    predict_food_origin,
    validate_nutrition_input
)


TEST_DATA_PATH = (
    PROCESSED_DATA_DIR / "test.csv"
)


def test_nutrition_service():

    print("=" * 70)

    print("FOOD DETECTIVE - NUTRITION SERVICE")

    print("=" * 70)

    test_df = pd.read_csv(
        TEST_DATA_PATH
    )

    print("Test Dataset Shape:", test_df.shape)

    for mode in ["basic", "full"]:

        print("\n" + "=" * 60)

        print("Mode:", mode)

        features = get_required_features(mode)

        print("Required Features:", features)

        model = load_nutrition_model(mode)

        print("Model Type:", type(model).__name__)

        assert model is load_nutrition_model(mode)

        print("Model Cache: PASS")

        valid_samples = test_df.dropna(
            subset=features
        )

        assert not valid_samples.empty

        sample = valid_samples.iloc[0]

        nutrition = {

            feature: float(sample[feature])

            for feature in features
        }

        result = predict_food_origin(
            nutrition,
            mode
        )

        assert result["status"] == "success"

        assert result["predicted_class"] in [0, 1]

        assert np.isclose(

            sum(
                result["probabilities"].values()
            ),

            1.0
        )

        direct_input = pd.DataFrame(
            [nutrition],
            columns=features
        )

        direct_prediction = int(
            model.predict(direct_input)[0]
        )

        assert (
            result["predicted_class"]
            == direct_prediction
        )

        assert np.allclose(

            [
                result["probabilities"][
                    "plant_based"
                ],

                result["probabilities"][
                    "animal_based"
                ]
            ],

            [
                model.predict_proba(direct_input)[0][
                    list(model.classes_).index(class_id)
                ]

                for class_id in [0, 1]
            ]
        )

        print(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=4
            )
        )

        print("Prediction Consistency: PASS")

        print("Probability Validation: PASS")

        print("Model Inference: PASS")

    print("\n" + "=" * 60)

    print("INPUT VALIDATION TESTS")

    print("=" * 60)

    basic_features = get_required_features(
        "basic"
    )

    valid_input = {

        feature: 1.0

        for feature in basic_features
    }

    validate_nutrition_input(
        valid_input,
        "basic"
    )

    invalid_cases = {}

    missing_input = valid_input.copy()

    missing_input.pop(
        basic_features[0]
    )

    invalid_cases["missing_feature"] = (
        missing_input
    )

    invalid_cases["negative_value"] = {

        **valid_input,

        basic_features[0]: -1.0
    }

    invalid_cases["nan_value"] = {

        **valid_input,

        basic_features[0]: float("nan")
    }

    invalid_cases["infinite_value"] = {

        **valid_input,

        basic_features[0]: float("inf")
    }

    invalid_cases["string_value"] = {

        **valid_input,

        basic_features[0]: "invalid"
    }

    invalid_cases["unknown_feature"] = {

        **valid_input,

        "unknown_nutrient": 10
    }

    for name, nutrition in invalid_cases.items():

        try:

            validate_nutrition_input(
                nutrition,
                "basic"
            )

        except (ValueError, TypeError):

            print(f"{name}: PASS")

        else:

            raise AssertionError(
                f"{name} was not rejected."
            )

    print("=" * 70)

    print("NUTRITION SERVICE VALIDATION: PASS")

    print("=" * 70)


if __name__ == "__main__":

    test_nutrition_service()