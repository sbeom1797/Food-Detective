
import json
import math

from backend.core.config import (
    RAW_DATA_DIR
)

from backend.services.detection_service import (
    load_detection_model,
    detect_food_objects,
    FOOD_CLASSES,
    UTENSIL_CLASSES
)


FOOD101_DIR = RAW_DATA_DIR / "food-101"

IMAGE_DIR = FOOD101_DIR / "images"

TEST_LIST_PATH = (
    FOOD101_DIR / "meta" / "test.txt"
)


def test_detection_service():

    print("=" * 70)
    print("FOOD DETECTIVE - YOLO DETECTION SERVICE")
    print("=" * 70)

    model = load_detection_model()

    assert model is load_detection_model()

    assert len(model.names) == 80

    print("Model Loading: PASS")

    print("Model Cache: PASS")

    print("COCO Class Mapping: PASS")

    test_paths = (
        TEST_LIST_PATH.read_text(
            encoding="utf-8"
        ).splitlines()
    )

    selected_classes = [

        "pizza",

        "hot_dog",

        "donuts",

        "ramen",

        "sushi"
    ]

    all_results = []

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

        result = detect_food_objects(
            image_path
        )

        assert result["status"] == "success"

        assert result["total_count"] == len(
            result["detections"]
        )

        assert result["total_count"] == (

            result["food_count"]

            + result["utensil_count"]
        )

        assert result["food_count"] == sum(

            result["food_counts"].values()
        )

        assert result["utensil_count"] == sum(

            result["utensil_counts"].values()
        )

        for detection in result["detections"]:

            class_id = detection["class_id"]

            assert class_id in (

                set(FOOD_CLASSES)

                | set(UTENSIL_CLASSES)
            )

            assert (

                math.isfinite(
                    detection["confidence"]
                )

                and 0 <= detection["confidence"] <= 1
            )

            bbox = detection["bbox"]

            assert (

                0 <= bbox["x1"]
                < bbox["x2"]
                <= result["image_width"]
            )

            assert (

                0 <= bbox["y1"]
                < bbox["y2"]
                <= result["image_height"]
            )

        # JSON 직렬화 가능 여부 검증
        json.dumps(

            result,

            ensure_ascii=False,

            allow_nan=False
        )

        print("\n" + "-" * 60)

        print("Food Class:", class_name)

        print("Image:", image_path.name)

        print("Food Count:", result["food_count"])

        print(
            "Utensil Count:",
            result["utensil_count"]
        )

        print("Detected:", result["food_counts"])

        for detection in result["detections"]:

            print(

                detection["class_name"],

                round(
                    detection["confidence"],
                    4
                ),

                detection["bbox"]
            )

        print(
            "Inference Latency:",
            round(
                result["inference_latency_ms"],
                3
            ),
            "ms"
        )

        print("Bounding Box Validation: PASS")

        print("Object Count Validation: PASS")

        print("JSON Serialization: PASS")

        all_results.append(result)

    # 식기 탐지 제외 테스트
    food_only = detect_food_objects(

        image_path,

        include_utensils=False
    )

    assert food_only["utensil_count"] == 0

    assert all(

        detection["category"] == "food"

        for detection in food_only["detections"]
    )

    print("\nFood-only Filtering: PASS")

    # Bytes 이미지 입력
    byte_result = detect_food_objects(
        image_path.read_bytes()
    )

    assert byte_result["status"] == "success"

    assert (
        byte_result["food_counts"]
        == result["food_counts"]
    )

    print("Image Bytes Input: PASS")

    # 잘못된 Confidence 입력
    for threshold in [

        -0.1,

        0,

        1.5,

        float("nan"),

        float("inf")
    ]:

        try:

            detect_food_objects(

                image_path,

                confidence=threshold
            )

        except ValueError:

            pass

        else:

            raise AssertionError(
                "Invalid threshold accepted."
            )

    print("Threshold Validation: PASS")

    print("\n" + "=" * 70)

    print("Test Images:", len(all_results))

    print(
        "Images With Food Detection:",

        sum(
            item["food_detected"]

            for item in all_results
        )
    )

    print("YOLO DETECTION SERVICE VALIDATION: PASS")

    print("=" * 70)


if __name__ == "__main__":

    test_detection_service()
