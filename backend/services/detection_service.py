
import math
import time

from collections import Counter
from functools import lru_cache
from threading import Lock

from ultralytics import YOLO

from backend.core.config import (
    YOLO_MODEL_PATH,
    INFERENCE_DEVICE
)

from backend.services.image_utils import (
    load_rgb_image
)


FOOD_CLASSES = {

    46: "banana",
    47: "apple",
    48: "sandwich",
    49: "orange",
    50: "broccoli",
    51: "carrot",
    52: "hot dog",
    53: "pizza",
    54: "donut",
    55: "cake"
}


UTENSIL_CLASSES = {

    39: "bottle",
    40: "wine glass",
    41: "cup",
    42: "fork",
    43: "knife",
    44: "spoon",
    45: "bowl"
}


CLASS_NAMES_KO = {

    "banana": "바나나",
    "apple": "사과",
    "sandwich": "샌드위치",
    "orange": "오렌지",
    "broccoli": "브로콜리",
    "carrot": "당근",
    "hot dog": "핫도그",
    "pizza": "피자",
    "donut": "도넛",
    "cake": "케이크",
    "bottle": "병",
    "wine glass": "와인잔",
    "cup": "컵",
    "fork": "포크",
    "knife": "나이프",
    "spoon": "숟가락",
    "bowl": "그릇"
}


IMAGE_SIZE = 640

DEFAULT_CONFIDENCE = 0.25

DEFAULT_IOU = 0.45

MAX_DETECTIONS = 300

INFERENCE_LOCK = Lock()


@lru_cache(maxsize=1)
def load_detection_model():

    if not YOLO_MODEL_PATH.is_file():

        raise FileNotFoundError(
            YOLO_MODEL_PATH.name
        )

    model = YOLO(
        str(YOLO_MODEL_PATH)
    )

    expected_names = {

        **FOOD_CLASSES,

        **UTENSIL_CLASSES
    }

    for class_id, class_name in (
        expected_names.items()
    ):

        if model.names[class_id] != class_name:

            raise ValueError(
                "YOLO class mapping mismatch."
            )

    return model


def validate_threshold(value, name):

    if isinstance(value, bool):

        raise ValueError(
            f"Invalid {name}."
        )

    value = float(value)

    if (
        not math.isfinite(value)
        or not 0 < value <= 1
    ):

        raise ValueError(
            f"{name} must be in (0, 1]."
        )

    return value


def detect_food_objects(
    image_input,
    confidence=DEFAULT_CONFIDENCE,
    iou=DEFAULT_IOU,
    include_utensils=True
):

    started = time.perf_counter()

    confidence = validate_threshold(
        confidence,
        "confidence"
    )

    iou = validate_threshold(
        iou,
        "iou"
    )

    if not isinstance(include_utensils, bool):

        raise ValueError(
            "include_utensils must be boolean."
        )

    image = load_rgb_image(
        image_input
    )

    width, height = image.size

    model = load_detection_model()

    selected_classes = list(
        FOOD_CLASSES.keys()
    )

    if include_utensils:

        selected_classes += list(
            UTENSIL_CLASSES.keys()
        )

    inference_started = time.perf_counter()

    with INFERENCE_LOCK:

        results = model.predict(

            source=image,

            imgsz=IMAGE_SIZE,

            conf=confidence,

            iou=iou,

            max_det=MAX_DETECTIONS,

            classes=selected_classes,

            device=INFERENCE_DEVICE,

            verbose=False
        )

    inference_latency_ms = (
        time.perf_counter() - inference_started
    ) * 1000

    result = results[0]

    detections = []

    food_counter = Counter()

    utensil_counter = Counter()

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(
                box.cls.item()
            )

            score = float(
                box.conf.item()
            )

            coordinates = (
                box.xyxy[0].cpu().tolist()
            )

            x1, y1, x2, y2 = coordinates

            class_name = model.names[
                class_id
            ]

            if class_id in FOOD_CLASSES:

                category = "food"

                food_counter[class_name] += 1

            elif class_id in UTENSIL_CLASSES:

                category = "utensil"

                utensil_counter[class_name] += 1

            else:

                continue

            detections.append({

                "class_id": class_id,

                "class_name": class_name,

                "class_name_ko":
                    CLASS_NAMES_KO[class_name],

                "category": category,

                "confidence": score,

                "bbox": {

                    "x1": max(
                        0.0, min(float(width), x1)
                    ),

                    "y1": max(
                        0.0, min(float(height), y1)
                    ),

                    "x2": max(
                        0.0, min(float(width), x2)
                    ),

                    "y2": max(
                        0.0, min(float(height), y2)
                    )
                }
            })

    detections.sort(

        key=lambda item: item["confidence"],

        reverse=True
    )

    food_count = sum(
        food_counter.values()
    )

    utensil_count = sum(
        utensil_counter.values()
    )

    return {

        "status": "success",

        "model": "YOLOv8n",

        "device": INFERENCE_DEVICE,

        "image_width": width,

        "image_height": height,

        "image_size": IMAGE_SIZE,

        "confidence_threshold": confidence,

        "nms_iou_threshold": iou,

        "food_count": food_count,

        "utensil_count": utensil_count,

        "total_count": len(detections),

        "food_counts": dict(food_counter),

        "utensil_counts": dict(
            utensil_counter
        ),

        "food_detected": food_count > 0,

        "detections": detections,

        "inference_latency_ms":
            inference_latency_ms,

        "total_latency_ms": (
            time.perf_counter() - started
        ) * 1000,

        "limitations": [

            "COCO의 음식 10개 클래스만 탐지합니다.",

            "탐지 개수는 실제 물체 개수와 다를 수 있습니다.",

            "가려진 물체나 흐릿한 이미지에서는 탐지 성능이 저하될 수 있습니다.",

            "탐지 결과가 없다고 음식이 존재하지 않는 것은 아닙니다.",

            "식품의 안전성과 원재료를 판단할 수 없습니다."
        ]
    }


def clear_detection_cache():

    with INFERENCE_LOCK:

        load_detection_model.cache_clear()
