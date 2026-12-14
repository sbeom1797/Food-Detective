
import time
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve,
    auc
)

from backend.core.config import (
    PROCESSED_DATA_DIR
)

from backend.services.nutrition_service import (
    load_nutrition_model,
    get_required_features
)


def test_nutrition_reproduction():

    print("=" * 70)
    print("FOOD DETECTIVE - NUTRITION MODEL REPRODUCTION")
    print("=" * 70)

    # 1. Test Dataset 로딩
    test_df = pd.read_csv(
        PROCESSED_DATA_DIR / "test.csv"
    )

    print("Test Dataset Shape:", test_df.shape)

    print("\nAvailable Columns:")
    print(test_df.columns.tolist())

    # 2. 정답 변수 검증
    TARGET_COLUMN = "target"

    assert TARGET_COLUMN in test_df.columns, (
        "Target column is missing."
    )

    assert test_df[TARGET_COLUMN].notna().all(), (
        "Missing target values detected."
    )

    assert set(
        test_df[TARGET_COLUMN].unique()
    ) == {0, 1}, (
        "Unexpected target classes."
    )

    assert len(test_df) == 748, (
        "Unexpected test dataset size."
    )

    y_true = test_df[
        TARGET_COLUMN
    ].to_numpy(dtype=int)

    print("\nTarget Column:", TARGET_COLUMN)

    print("\nTarget Distribution:")
    print(
        test_df[TARGET_COLUMN].value_counts()
    )

    print("Target Validation: PASS")

    # 3. 모델별 추론 및 성능 평가
    records = []

    for mode in ["full", "basic"]:

        print("\n" + "=" * 60)
        print("Mode:", mode.upper())
        print("=" * 60)

        features = get_required_features(mode)

        print("Required Features:", features)
        print("Feature Count:", len(features))

        # 입력 변수 존재 여부 검증
        missing_features = [
            feature
            for feature in features
            if feature not in test_df.columns
        ]

        assert not missing_features, (
            f"Missing features: {missing_features}"
        )

        print("Feature Validation: PASS")

        # 기존 학습 모델 로딩
        model = load_nutrition_model(mode)

        print("Model Type:", type(model).__name__)

        assert set(model.classes_) == {0, 1}, (
            "Unexpected model classes."
        )

        # 학습 당시 Feature 순서 검증
        if hasattr(model, "feature_names_in_"):

            assert list(
                model.feature_names_in_
            ) == features, (
                "Model feature order mismatch."
            )

        print("Model Feature Order: PASS")

        X_test = test_df[features]

        print("Test Input Shape:", X_test.shape)

        # 기존 Pipeline의 결측값 처리 기능 사용
        started = time.perf_counter()

        predictions = model.predict(X_test)

        all_probabilities = model.predict_proba(
            X_test
        )

        positive_class_index = list(
            model.classes_
        ).index(1)

        probabilities = all_probabilities[
            :, positive_class_index
        ]

        latency_ms = (
            time.perf_counter() - started
        ) * 1000

        # 4. 추론 결과 검증
        assert len(predictions) == len(y_true)

        assert len(probabilities) == len(y_true)

        assert np.isfinite(
            all_probabilities
        ).all()

        assert (
            (all_probabilities >= 0)
            & (all_probabilities <= 1)
        ).all()

        assert np.allclose(
            all_probabilities.sum(axis=1),
            1.0
        )

        print("Prediction Validation: PASS")

        print("Probability Validation: PASS")

        # 5. PR-AUC 계산
        precision, recall, _ = (
            precision_recall_curve(
                y_true,
                probabilities
            )
        )

        # 6. 성능 지표 계산
        result = {

            "mode": mode,

            "samples": len(X_test),

            "features": len(features),

            "accuracy": accuracy_score(
                y_true,
                predictions
            ),

            "recall": recall_score(
                y_true,
                predictions
            ),

            "f1": f1_score(
                y_true,
                predictions
            ),

            "auroc": roc_auc_score(
                y_true,
                probabilities
            ),

            "prauc": auc(
                recall,
                precision
            ),

            "batch_latency_ms": latency_ms,

            "mean_latency_ms": (
                latency_ms / len(X_test)
            )
        }

        records.append(result)

        print("\nModel Performance:")

        for metric, value in result.items():

            if isinstance(
                value,
                (float, np.floating)
            ):
                print(f"{metric}: {value:.6f}")

            else:
                print(f"{metric}: {value}")

    # 7. 전체 성능 비교
    results_df = pd.DataFrame(records)

    print("\n" + "=" * 70)
    print("NUTRITION MODEL REPRODUCTION")
    print("=" * 70)

    print(
        results_df.round(6).to_string(
            index=False
        )
    )

    # 8. 기존 Notebook 평가 결과
    expected_metrics = {

        "full": {

            "accuracy": 0.9826,
            "recall": 0.9761,
            "f1": 0.9826,
            "auroc": 0.9992,
            "prauc": 0.9992
        },

        "basic": {

            "accuracy": 0.9545,
            "recall": 0.9388,
            "f1": 0.9541,
            "auroc": 0.9887,
            "prauc": 0.9910
        }
    }

    # 9. 성능 재현 검증
    comparison_records = []

    for record in records:

        mode = record["mode"]

        for metric, expected in (
            expected_metrics[mode].items()
        ):

            actual = record[metric]

            difference = actual - expected

            passed = bool(
                np.isclose(
                    actual,
                    expected,
                    atol=0.00015,
                    rtol=0
                )
            )

            comparison_records.append({

                "mode": mode,

                "metric": metric,

                "expected": expected,

                "actual": actual,

                "difference": difference,

                "passed": passed
            })

    comparison_df = pd.DataFrame(
        comparison_records
    )

    print("\n" + "=" * 70)
    print("METRIC CONSISTENCY VALIDATION")
    print("=" * 70)

    print(
        comparison_df.round(6).to_string(
            index=False
        )
    )

    failed_metrics = comparison_df.loc[
        ~comparison_df["passed"]
    ]

    print("\nTotal Metric Tests:",
          len(comparison_df))

    print("Passed Metric Tests:",
          comparison_df["passed"].sum())

    print("Failed Metric Tests:",
          len(failed_metrics))

    assert comparison_df["passed"].all(), (
        "Metric reproduction failed:\n"
        + failed_metrics.to_string(index=False)
    )

    print("\n" + "=" * 70)

    print("Test Dataset Validation: PASS")

    print("Target Validation: PASS")

    print("Feature Validation: PASS")

    print("Prediction Validation: PASS")

    print("Probability Validation: PASS")

    print("Metric Consistency: PASS")

    print("NUTRITION MODEL REPRODUCTION: PASS")

    print("=" * 70)


if __name__ == "__main__":

    test_nutrition_reproduction()
