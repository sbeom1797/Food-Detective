
import json

from pathlib import Path

import numpy as np
import pandas as pd

from frontend.components.ml_report import (
    load_baseline_results,
    METRICS,
    STD_COLUMNS
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models"


def test_ml_report():

    print("=" * 75)

    print(
        "FOOD DETECTIVE - "
        "ML EXPERIMENT REPORT VALIDATION"
    )

    print("=" * 75)


    # ==========================================
    # 1. Required Evaluation Files
    # ==========================================

    required_files = [

        "basic_model_metrics.csv",

        "full_model_metrics.csv",

        "baseline_config.json",

        "tuning_metrics.csv",

        "overfitting_analysis.csv",

        "selection_config.json",

        "test_metrics.csv"
    ]

    for filename in required_files:

        path = MODEL_DIR / filename

        assert path.is_file(), filename

        assert path.stat().st_size > 0

        print("PASS |", filename)


    # ==========================================
    # 2. Baseline Model Validation
    # ==========================================

    df = load_baseline_results()

    assert len(df) == 12

    assert df["Model"].nunique() == 6

    assert set(df["Mode"]) == {
        "Basic",
        "Full"
    }

    assert not df.duplicated(

        subset=["Mode", "Model"]

    ).any()

    print("\nBaseline Configurations:", len(df))

    print("Algorithms:", df["Model"].nunique())

    print("Baseline Data Validation: PASS")


    # ==========================================
    # 3. Metric Validation
    # ==========================================

    for metric in METRICS:

        values = df[metric]

        assert np.isfinite(values).all()

        assert values.between(0, 1).all()

        std_values = df[
            STD_COLUMNS[metric]
        ]

        assert np.isfinite(
            std_values
        ).all()

        assert std_values.between(
            0, 1
        ).all()

        print(metric + ": PASS")


    # ==========================================
    # 4. CV Configuration
    # ==========================================

    baseline_config = json.loads(

        (
            MODEL_DIR
            / "baseline_config.json"
        ).read_text(
            encoding="utf-8-sig"
        )
    )

    assert baseline_config["cv_folds"] == 5

    print("\nCV Folds: 5")

    print("CV Configuration: PASS")


    # ==========================================
    # 5. Actual Baseline Results
    # ==========================================

    for mode in ["Basic", "Full"]:

        print("\n[" + mode + " Baseline]")

        result = df.loc[

            df["Mode"] == mode,

            ["Model", *METRICS]
        ]

        result = result.sort_values(

            "F1-score",

            ascending=False
        )

        print(

            result.round(4)

            .to_string(index=False)
        )


    # ==========================================
    # 6. Tuning Results
    # ==========================================

    tuning_df = pd.read_csv(

        MODEL_DIR / "tuning_metrics.csv",

        encoding="utf-8-sig"
    )

    required_columns = {

        "Mode",

        "Model",

        *METRICS,

        "F1_STD",

        "Best_Params"
    }

    assert required_columns.issubset(

        tuning_df.columns
    )

    assert not tuning_df.empty

    assert not tuning_df.duplicated(

        subset=["Mode", "Model"]

    ).any()

    for metric in METRICS:

        values = pd.to_numeric(
            tuning_df[metric],
            errors="raise"
        )

        assert np.isfinite(values).all()

        assert values.between(0, 1).all()

    print("\nTuned Candidates:", len(tuning_df))

    print(

        tuning_df[

            ["Mode", "Model", *METRICS]

        ].round(4).to_string(
            index=False
        )
    )

    print("Tuning Results: PASS")


    # ==========================================
    # 7. Final Model Selection
    # ==========================================

    selection = json.loads(

        (
            MODEL_DIR
            / "selection_config.json"

        ).read_text(
            encoding="utf-8-sig"
        )
    )

    assert selection["basic"]["model"] == (
        "Logistic Regression"
    )

    assert selection["full"]["model"] == (
        "Random Forest"
    )

    assert len(
        selection["basic"]["features"]
    ) == 5

    assert len(
        selection["full"]["features"]
    ) == 15

    for mode in ["basic", "full"]:

        model_path = (

            MODEL_DIR

            / selection[mode]["filename"]
        )

        assert model_path.is_file()

        matching_tuned_model = tuning_df[

            (
                tuning_df["Mode"]
                == mode.capitalize()
            )

            &

            (
                tuning_df["Model"]
                == selection[mode]["model"]
            )
        ]

        assert len(matching_tuned_model) == 1

    print("\nBasic: Logistic Regression")

    print("Full: Random Forest")

    print("Final Model Selection: PASS")


    # ==========================================
    # 8. Independent Test Results
    # ==========================================

    test_df = pd.read_csv(

        MODEL_DIR / "test_metrics.csv",

        encoding="utf-8-sig"
    )

    assert len(test_df) == 2

    print("\n[Independent Test Results]")

    print(
        test_df.round(4).to_string(
            index=False
        )
    )

    print("Independent Test Report: PASS")


    # ==========================================
    # 9. Final Summary
    # ==========================================

    print("\n" + "=" * 75)

    print("Algorithms: 6")

    print("Baseline Configurations: 12")

    print("CV Folds: 5")

    print("Selected Deployment Models: 2")

    print("Additional Gemini API Requests: 0")

    print("Model Retraining: False")

    print("\nML EXPERIMENT REPORT: PASS")

    print("=" * 75)


if __name__ == "__main__":

    test_ml_report()
