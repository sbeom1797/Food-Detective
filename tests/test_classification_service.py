
import json
import math
import hashlib
import torch

from backend.core.config import (
    RAW_DATA_DIR,
    RESNET18_MODEL_PATH,
    RESNET18_METADATA_PATH
)

from backend.services.classification_service import (
    load_classification_model,
    load_class_names,
    load_calibration_config,
    classify_food_image,
    CLASS_NAMES_PATH
)


FOOD101_DIR = RAW_DATA_DIR / "food-101"

TEST_LIST_PATH = (
    FOOD101_DIR / "meta" / "test.txt"
)

OFFICIAL_CLASSES_PATH = (
    FOOD101_DIR / "meta" / "classes.txt"
)

IMAGE_DIR = FOOD101_DIR / "images"


def test_classification_service():

    print("=" * 70)
    print("FOOD DETECTIVE - CLASSIFICATION SERVICE")
    print("=" * 70)

    # 1. 기존 학습 메타데이터 로딩
    with RESNET18_METADATA_PATH.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        metadata = json.load(file)

    metadata_classes = metadata["class_names"]

    metadata_class_to_idx = metadata["class_to_idx"]

    class_names = load_class_names()

    assert len(class_names) == 101

    assert len(set(class_names)) == 101

    print("Class Count:", len(class_names))

    # 2. 기존 학습 클래스 순서 검증
    assert class_names == metadata_classes, (
        "Training class order mismatch."
    )

    expected_class_to_idx = {

        class_name: index

        for index, class_name in enumerate(
            class_names
        )
    }

    assert (
        expected_class_to_idx
        == metadata_class_to_idx
    ), (
        "Training class index mismatch."
    )

    print("Training Class Order: PASS")

    print("Class-to-Index Mapping: PASS")

    # 3. Food-101 공식 클래스 순서 확인
    official_classes = [

        name.strip()

        for name in OFFICIAL_CLASSES_PATH.read_text(
            encoding="utf-8"
        ).splitlines()

        if name.strip()
    ]

    assert len(official_classes) == 101

    assert set(official_classes) == set(class_names)

    print(
        "Official Class Order Match:",
        official_classes == class_names
    )

    print("Official Class Set: PASS")

    # 4. 실제 이미지 폴더 검증
    # 폴더 정렬 순서가 아닌 클래스 집합 비교
    folder_classes = sorted([

        path.name

        for path in IMAGE_DIR.iterdir()

        if path.is_dir()
    ])

    assert len(folder_classes) == 101

    assert set(class_names) == set(folder_classes), (
        "Class set mismatch."
    )

    print("Image Folder Class Set: PASS")

    # 학습 당시 클래스 인덱스 유지
    assert class_names[16] == "cheesecake"

    assert class_names[17] == "cheese_plate"

    print("Index 16:", class_names[16])

    print("Index 17:", class_names[17])

    print("Original Class Mapping: PASS")

    # 5. 배포용 클래스 매핑 저장
    if not CLASS_NAMES_PATH.exists():

        CLASS_NAMES_PATH.write_text(

            json.dumps(
                class_names,
                ensure_ascii=False,
                indent=4
            ),

            encoding="utf-8"
        )

    saved_classes = json.loads(

        CLASS_NAMES_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    assert saved_classes == metadata_classes

    print("Class Mapping Artifact: PASS")

    # 6. 모델 가중치 무결성 검증
    actual_sha256 = hashlib.sha256(
        RESNET18_MODEL_PATH.read_bytes()
    ).hexdigest()

    expected_sha256 = metadata.get(
        "model_sha256"
    )

    if expected_sha256:

        assert actual_sha256 == expected_sha256, (
            "Model SHA-256 mismatch."
        )

        print("Model SHA-256 Integrity: PASS")

    else:

        print("Model SHA-256 Integrity: NOT AVAILABLE")

    # 7. 모델 로딩 및 캐시 검증
    model = load_classification_model()

    assert model is load_classification_model()

    assert not model.training

    assert model.fc.out_features == 101

    print("Model Loading: PASS")

    print("Model Cache: PASS")

    print("Evaluation Mode: PASS")

    print("Output Dimension: PASS")

    # 8. Calibration 설정 확인
    calibration = load_calibration_config()

    print("\n[CALIBRATION CONFIGURATION]")

    print(
        "Temperature:",
        calibration["temperature"]
    )

    print(
        "Threshold:",
        calibration["threshold"]
    )

    assert calibration["temperature"] > 0

    assert 0 < calibration["threshold"] <= 1

    print("Calibration Configuration: PASS")

    # 9. 기존 공식 Test Dataset 사용
    test_paths = (

        TEST_LIST_PATH.read_text(
            encoding="utf-8"
        ).splitlines()
    )

    selected_classes = [

        "pizza",

        "hamburger",

        "sushi",

        "ramen",

        "ice_cream",

        "cheesecake",

        "cheese_plate"
    ]

    results = []

    # 10. 클래스별 이미지 추론
    for class_name in selected_classes:

        relative_path = next(

            path

            for path in test_paths

            if path.startswith(
                class_name + "/"
            )
        )

        image_path = (
            IMAGE_DIR
            / f"{relative_path}.jpg"
        )

        assert image_path.is_file()

        result = classify_food_image(
            image_path,
            top_k=3
        )

        assert result["status"] == "success"

        assert len(
            result["top_predictions"]
        ) == 3

        scores = [

            item["probability"]

            for item in result["top_predictions"]
        ]

        assert all(

            math.isfinite(score)
            and 0 <= score <= 1

            for score in scores
        )

        assert scores == sorted(
            scores,
            reverse=True
        )

        assert sum(scores) <= 1.0 + 1e-6

        # 모델 출력 인덱스와 음식 이름 일치 검증
        for prediction in result["top_predictions"]:

            class_id = prediction["class_id"]

            assert 0 <= class_id < 101

            assert (

                prediction["class_name"]
                == metadata_classes[class_id]
            )

        # Confidence Threshold 검증
        assert result["accepted"] == (

            result["confidence"]
            >= result["confidence_threshold"]
        )

        assert result["uncertain"] == (
            not result["accepted"]
        )

        if result["accepted"]:

            assert (

                result["accepted_class"]
                == result["predicted_class"]
            )

        else:

            assert result["accepted_class"] is None

        top3_classes = [

            item["class_name"]

            for item in result["top_predictions"]
        ]

        # JSON 직렬화 검증
        json.dumps(
            result,
            ensure_ascii=False,
            allow_nan=False
        )

        results.append({

            "true_class": class_name,

            "predicted_class":
                result["predicted_class"],

            "top1_correct": (

                class_name
                == result["predicted_class"]
            ),

            "top3_correct": (
                class_name in top3_classes
            ),

            "confidence": result["confidence"],

            "accepted": result["accepted"]
        })

        print("\n" + "-" * 60)

        print("Image:", image_path.name)

        print("True Class:", class_name)

        print(
            "Predicted Class:",
            result["predicted_class"]
        )

        print("\nTop-3 Predictions:")

        for item in result["top_predictions"]:

            print(

                item["rank"],

                "Class ID:", item["class_id"],

                item["class_name"],

                f'{item["probability"]:.4f}'
            )

        print("Accepted:", result["accepted"])

        print(

            "Inference Latency:",

            round(
                result["inference_latency_ms"],
                3
            ),

            "ms"
        )

        print("Class Index Validation: PASS")

        print("Probability Validation: PASS")

        print("JSON Serialization: PASS")

        print("Inference: PASS")

    # 11. 파일 경로와 이미지 Bytes 일치 검증
    sample_bytes = image_path.read_bytes()

    byte_result = classify_food_image(

        sample_bytes,

        top_k=3
    )

    assert (

        byte_result["predicted_class"]

        == result["predicted_class"]
    )

    assert math.isclose(

        byte_result["confidence"],

        result["confidence"],

        abs_tol=1e-6
    )

    print("\nImage Bytes Consistency: PASS")

    # 12. 손상된 이미지 입력 거부
    try:

        classify_food_image(
            b"invalid_image_data"
        )

    except (ValueError, OSError):

        print("Invalid Image Rejection: PASS")

    else:

        raise AssertionError(
            "Invalid image was accepted."
        )

    # 13. 잘못된 Top-K 입력 검증
    for invalid_top_k in [
        0, -1, 6, True, 2.5
    ]:

        try:

            classify_food_image(

                sample_bytes,

                top_k=invalid_top_k
            )

        except ValueError:

            pass

        else:

            raise AssertionError(
                "Invalid top_k accepted."
            )

    print("Top-K Validation: PASS")

    # 14. 최종 기능 테스트 결과
    print("\n" + "=" * 70)

    print("SMOKE TEST SUMMARY")

    print("=" * 70)

    print("Test Images:", len(results))

    print(

        "Top-1 Correct:",

        sum(
            item["top1_correct"]
            for item in results
        )
    )

    print(

        "Top-3 Correct:",

        sum(
            item["top3_correct"]
            for item in results
        )
    )

    print(

        "Accepted Predictions:",

        sum(
            item["accepted"]
            for item in results
        )
    )

    print("\nOriginal Class Mapping: PASS")

    print("Model Inference: PASS")

    print("Input Validation: PASS")

    print("Output Validation: PASS")

    print("CLASSIFICATION SERVICE VALIDATION: PASS")

    print("=" * 70)


if __name__ == "__main__":

    test_classification_service()
