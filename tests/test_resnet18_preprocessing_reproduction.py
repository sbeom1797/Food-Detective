
import json
import hashlib

from pathlib import Path

import torch

from PIL import Image, ImageOps

from torchvision import transforms

from backend.services.classification_service import (
    get_inference_transform,
    load_calibration_config,
    load_classification_model,
    load_class_names,
    classify_food_image
)

from backend.services.image_utils import (
    load_rgb_image
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models/food101"

FOOD101_DIR = (
    PROJECT_ROOT / "data/raw/food-101"
)

MODEL_PATH = (
    MODEL_DIR / "resnet18_food101.pth"
)

METADATA_PATH = (
    MODEL_DIR / "resnet18_food101_metadata.json"
)

CALIBRATION_PATH = (
    MODEL_DIR / "calibration_config.json"
)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def calculate_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def test_resnet18_preprocessing_reproduction():

    print("=" * 75)

    print(
        "FOOD DETECTIVE - RESNET18 "
        "PREPROCESSING REPRODUCTION"
    )

    print("=" * 75)

    metadata = read_json(
        METADATA_PATH
    )

    calibration = read_json(
        CALIBRATION_PATH
    )


    # ==========================================
    # 1. Model Weight Integrity
    # ==========================================

    actual_hash = calculate_sha256(
        MODEL_PATH
    )

    assert actual_hash == metadata["model_sha256"]

    assert actual_hash == calibration["model_sha256"]

    print("Model Weight SHA-256: PASS")


    # ==========================================
    # 2. Class Mapping
    # ==========================================

    class_names = load_class_names()

    assert len(class_names) == 101

    assert list(class_names) == metadata["class_names"]

    expected_mapping = {

        name: index

        for index, name in enumerate(class_names)
    }

    assert expected_mapping == metadata["class_to_idx"]

    print("Class Mapping: PASS")


    # ==========================================
    # 3. Calibration Configuration
    # ==========================================

    deployment_calibration = (
        load_calibration_config()
    )

    temperature = calibration["temperature"]

    threshold = calibration["deployment_threshold"]

    assert (
        deployment_calibration["temperature"]
        == temperature
    )

    assert (
        deployment_calibration["threshold"]
        == threshold
    )

    assert (
        metadata["calibration"]["temperature"]
        == temperature
    )

    assert (
        metadata["deployment_policy"]["confidence_threshold"]
        == threshold
    )

    print("Temperature:", temperature)

    print("Threshold:", threshold)

    print("Calibration Configuration: PASS")


    # ==========================================
    # 4. Original Notebook Transform
    # ==========================================

    reference_transform = transforms.Compose([

        transforms.Resize(256),

        transforms.CenterCrop(224),

        transforms.ToTensor(),

        transforms.Normalize(

            mean=[0.485, 0.456, 0.406],

            std=[0.229, 0.224, 0.225]
        )
    ])

    deployment_transform = (
        get_inference_transform()
    )

    print("\n[Reference Transform]")

    print(reference_transform)

    print("\n[Deployment Transform]")

    print(deployment_transform)


    # ==========================================
    # 5. Test Image Selection
    # ==========================================

    test_list_path = (
        FOOD101_DIR / "meta/test.txt"
    )

    test_entries = (
        test_list_path
        .read_text(encoding="utf-8-sig")
        .splitlines()
    )

    target_classes = [

        "pizza",

        "hamburger",

        "sushi",

        "ramen",

        "ice_cream",

        "cheesecake",

        "cheese_plate"
    ]

    samples = []

    for class_name in target_classes:

        candidates = [

            entry

            for entry in test_entries

            if entry.startswith(
                class_name + "/"
            )
        ]

        assert len(candidates) >= 3

        for entry in candidates[:3]:

            path = (

                FOOD101_DIR

                / "images"

                / (entry + ".jpg")
            )

            assert path.is_file()

            samples.append(path)

    print("\nTest Images:", len(samples))


    # ==========================================
    # 6. Load Model
    # ==========================================

    model = load_classification_model()

    model.eval()

    tensor_matches = 0

    prediction_matches = 0

    confidence_matches = 0

    acceptance_matches = 0

    maximum_tensor_difference = 0.0

    maximum_confidence_difference = 0.0


    # ==========================================
    # 7. End-to-End Reproduction
    # ==========================================

    for index, path in enumerate(samples, 1):

        with Image.open(path) as image:

            reference_image = (
                ImageOps.exif_transpose(image)
                .convert("RGB")
            )

        deployment_image = load_rgb_image(
            path.read_bytes()
        )

        reference_tensor = reference_transform(
            reference_image
        )

        deployment_tensor = deployment_transform(
            deployment_image
        )

        assert reference_tensor.shape == (
            3, 224, 224
        )

        assert deployment_tensor.shape == (
            3, 224, 224
        )

        tensor_difference = (

            reference_tensor

            - deployment_tensor

        ).abs().max().item()

        maximum_tensor_difference = max(
            maximum_tensor_difference,
            tensor_difference
        )

        assert torch.equal(
            reference_tensor,
            deployment_tensor
        ), f"Tensor mismatch: {path.name}"

        tensor_matches += 1


        # ======================================
        # Notebook-Equivalent Prediction
        # ======================================

        with torch.inference_mode():

            logits = model(
                reference_tensor.unsqueeze(0)
            )

            probabilities = torch.softmax(
                logits / temperature,
                dim=1
            )

            scores, ids = probabilities.topk(
                3,
                dim=1
            )

        expected_ids = ids[0].tolist()

        expected_scores = scores[0].tolist()

        expected_confidence = expected_scores[0]

        expected_accepted = (
            expected_confidence >= threshold
        )


        # ======================================
        # Deployment Service Prediction
        # ======================================

        result = classify_food_image(

            path.read_bytes(),

            top_k=3
        )

        actual_ids = [

            item["class_id"]

            for item in result["top_predictions"]
        ]

        assert actual_ids == expected_ids

        prediction_matches += 1

        actual_scores = [

            float(item["probability"])

            for item in result["top_predictions"]
        ]

        difference = max(

            abs(actual - expected)

            for actual, expected in zip(
                actual_scores,
                expected_scores
            )
        )

        maximum_confidence_difference = max(
            maximum_confidence_difference,
            difference
        )

        assert difference <= 1e-6

        confidence_matches += 1

        assert result["accepted"] == expected_accepted

        acceptance_matches += 1

        print(

            f"[{index:02d}/{len(samples)}] "

            f"{path.parent.name:15s} | "

            f"{result['predicted_class']:20s} | "

            "PASS"
        )


    # ==========================================
    # 8. Final Summary
    # ==========================================

    print("\n" + "=" * 75)

    print("Total Samples:", len(samples))

    print(
        "Tensor Matches:",
        f"{tensor_matches}/{len(samples)}"
    )

    print(
        "Top-3 Prediction Matches:",
        f"{prediction_matches}/{len(samples)}"
    )

    print(
        "Probability Matches:",
        f"{confidence_matches}/{len(samples)}"
    )

    print(
        "Acceptance Matches:",
        f"{acceptance_matches}/{len(samples)}"
    )

    print(
        "Maximum Tensor Difference:",
        maximum_tensor_difference
    )

    print(
        "Maximum Probability Difference:",
        maximum_confidence_difference
    )

    print("Additional Gemini API Requests: 0")

    print(
        "\nRESNET18 PREPROCESSING REPRODUCTION: PASS"
    )

    print("=" * 75)


if __name__ == "__main__":

    test_resnet18_preprocessing_reproduction()
