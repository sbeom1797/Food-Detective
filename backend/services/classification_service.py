
import json
import time
import math

import torch

from functools import lru_cache

from torch import nn
from torchvision import models, transforms

from backend.core.config import (
    MODEL_DIR,
    RAW_DATA_DIR,
    RESNET18_MODEL_PATH,
    RESNET18_METADATA_PATH,
    RESNET18_CALIBRATION_PATH,
    INFERENCE_DEVICE
)

from backend.services.image_utils import (
    load_rgb_image
)


NUM_CLASSES = 101

IMAGE_SIZE = 224

NORMALIZE_MEAN = [
    0.485, 0.456, 0.406
]

NORMALIZE_STD = [
    0.229, 0.224, 0.225
]

CLASS_NAMES_PATH = (
    MODEL_DIR / "food101" / "class_names.json"
)


def load_json(path):

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        return json.load(file)


@lru_cache(maxsize=1)
def load_classification_metadata():

    return load_json(
        RESNET18_METADATA_PATH
    )



@lru_cache(maxsize=1)
def load_calibration_config():

    config = load_json(
        RESNET18_CALIBRATION_PATH
    )

    temperature = float(
        config["temperature"]
    )

    threshold = float(
        config["deployment_threshold"]
    )

    if not (0.0 < temperature < float("inf")):

        raise ValueError(
            "Invalid calibration temperature."
        )

    if not 0.0 <= threshold <= 1.0:

        raise ValueError(
            "Invalid confidence threshold."
        )

    return {

        "temperature": temperature,

        "threshold": threshold,

        "original_config": config
    }



@lru_cache(maxsize=1)
def load_class_names():

    if CLASS_NAMES_PATH.is_file():

        class_names = load_json(
            CLASS_NAMES_PATH
        )

    else:

        metadata = load_classification_metadata()

        class_names = metadata.get(
            "class_names"
        )

        if class_names is None:

            class_file = (
                RAW_DATA_DIR
                / "food-101"
                / "meta"
                / "classes.txt"
            )

            class_names = (
                class_file.read_text(
                    encoding="utf-8"
                ).splitlines()
            )

    if isinstance(class_names, dict):

        class_names = [
            class_names[str(index)]
            for index in range(NUM_CLASSES)
        ]

    if not isinstance(class_names, list):

        raise ValueError(
            "Invalid class mapping."
        )

    class_names = [
        str(name).strip()
        for name in class_names
    ]

    if len(class_names) != NUM_CLASSES:

        raise ValueError(
            "Unexpected number of classes."
        )

    if len(set(class_names)) != NUM_CLASSES:

        raise ValueError(
            "Duplicate class names."
        )

    return class_names


@lru_cache(maxsize=1)
def load_classification_model():

    if not RESNET18_MODEL_PATH.is_file():

        raise FileNotFoundError(
            RESNET18_MODEL_PATH.name
        )

    # 인터넷에서 pretrained weight를 다시 다운로드하지 않음
    model = models.resnet18(
        weights=None
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        NUM_CLASSES
    )

    checkpoint = torch.load(
        RESNET18_MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    if not isinstance(checkpoint, dict):

        raise TypeError(
            "Unsupported checkpoint format."
        )

    state_dict = checkpoint

    for key in [
        "model_state_dict",
        "state_dict",
        "model"
    ]:

        if (
            key in checkpoint
            and isinstance(checkpoint[key], dict)
        ):

            state_dict = checkpoint[key]
            break

    state_dict = {

        key.removeprefix("module."): value

        for key, value in state_dict.items()
    }

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.to(INFERENCE_DEVICE)

    model.eval()

    return model



@lru_cache(maxsize=1)
def get_inference_transform():

    metadata = load_classification_metadata()

    resize_size = int(
        metadata["resize_size"]
    )

    center_crop = int(
        metadata["center_crop"]
    )

    normalization = metadata["normalization"]

    return transforms.Compose([

        transforms.Resize(
            resize_size,
            interpolation=transforms.InterpolationMode.BILINEAR,
            antialias=True
        ),

        transforms.CenterCrop(
            center_crop
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=normalization["mean"],
            std=normalization["std"]
        )
    ])



def classify_food_image(
    image_input,
    top_k=3
):

    started = time.perf_counter()

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or not 1 <= top_k <= 5
    ):

        raise ValueError(
            "top_k must be between 1 and 5."
        )

    image = load_rgb_image(
        image_input
    )

    original_width, original_height = image.size

    model = load_classification_model()

    class_names = load_class_names()

    calibration = load_calibration_config()

    temperature = calibration["temperature"]

    threshold = calibration["threshold"]

    transform = get_inference_transform()

    tensor = (

        transform(image)

        .unsqueeze(0)

        .to(INFERENCE_DEVICE)
    )

    inference_started = time.perf_counter()

    with torch.inference_mode():

        logits = model(tensor)

        probabilities = torch.softmax(
            logits / temperature,
            dim=1
        )

        scores, indices = torch.topk(
            probabilities,
            k=top_k,
            dim=1
        )

    inference_latency_ms = (
        time.perf_counter() - inference_started
    ) * 1000

    if not torch.isfinite(probabilities).all():

        raise ValueError(
            "Non-finite prediction probabilities."
        )

    predictions = []

    for rank, (score, index) in enumerate(

        zip(
            scores[0].tolist(),
            indices[0].tolist()
        ),

        start=1
    ):

        predictions.append({

            "rank": rank,

            "class_id": index,

            "class_name": class_names[index],

            "display_name": (
                class_names[index].replace("_", " ")
            ),

            "probability": float(score)
        })

    best_prediction = predictions[0]

    confidence = best_prediction["probability"]

    accepted = confidence >= threshold

    return {

        "status": "success",

        "model": "ResNet-18",

        "dataset": "Food-101",

        "device": INFERENCE_DEVICE,

        "num_classes": NUM_CLASSES,

        "image_width": original_width,

        "image_height": original_height,

        "predicted_class": (
            best_prediction["class_name"]
        ),

        "accepted_class": (
            best_prediction["class_name"]
            if accepted
            else None
        ),

        "confidence": confidence,

        "confidence_threshold": threshold,

        "accepted": accepted,

        "uncertain": not accepted,

        "temperature": temperature,

        "probability_calibrated": True,

        "top_predictions": predictions,

        "inference_latency_ms":
            inference_latency_ms,

        "total_latency_ms": (
            time.perf_counter() - started
        ) * 1000,

        "limitations": [

            "Food-101의 101개 음식 클래스만 분류합니다.",

            "신뢰도가 높아도 실제 음식과 다를 수 있습니다.",

            "Temperature Scaling은 미등록 음식의 탐지를 보장하지 않습니다.",

            "이미지로 원재료, 알레르기 성분, 식품 안전성을 확정할 수 없습니다."
        ]
    }


def clear_classification_cache():

    load_classification_model.cache_clear()

    load_classification_metadata.cache_clear()

    load_class_names.cache_clear()

    load_calibration_config.cache_clear()

    get_inference_transform.cache_clear()
