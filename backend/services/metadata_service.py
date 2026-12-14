
import json

from copy import deepcopy
from functools import lru_cache

from backend.core.config import (
    ML_METADATA_PATH,
    RESNET18_METADATA_PATH,
    RESNET18_CALIBRATION_PATH,
    YOLO_METADATA_PATH,
    YOLO_CONFIG_PATH,
    RAG_METADATA_PATH,
    RAG_CONFIG_PATH
)


METADATA_PATHS = {
    "ml": ML_METADATA_PATH,

    "resnet18": RESNET18_METADATA_PATH,

    "resnet18_calibration":
        RESNET18_CALIBRATION_PATH,

    "yolov8n": YOLO_METADATA_PATH,

    "yolov8n_config": YOLO_CONFIG_PATH,

    "rag": RAG_METADATA_PATH,

    "rag_config": RAG_CONFIG_PATH
}


MODEL_ALIASES = {
    "machine_learning": "ml",
    "machine learning": "ml",
    "usda": "ml",
    "resnet-18": "resnet18",
    "resnet_18": "resnet18",
    "cnn": "resnet18",
    "calibration": "resnet18_calibration",
    "yolo": "yolov8n",
    "yolov8": "yolov8n",
    "yolo_config": "yolov8n_config",
    "bm25": "rag",
    "langchain": "rag"
}


def normalize_model_name(model_name):

    if not isinstance(model_name, str):

        raise TypeError(
            "Model name must be a string."
        )

    normalized = model_name.strip().lower()

    normalized = MODEL_ALIASES.get(
        normalized,
        normalized
    )

    if normalized not in METADATA_PATHS:

        raise ValueError(
            f"Unsupported model: {model_name}. "
            f"Available models: "
            f"{list(METADATA_PATHS)}"
        )

    return normalized


@lru_cache(maxsize=16)
def load_metadata(model_name):

    normalized = normalize_model_name(
        model_name
    )

    path = METADATA_PATHS[normalized]

    if not path.is_file():

        raise FileNotFoundError(
            f"Metadata file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        metadata = json.load(file)

    if not isinstance(metadata, dict):

        raise ValueError(
            f"Invalid metadata format: {path}"
        )

    return metadata


def get_model_metadata(model_name):

    normalized = normalize_model_name(
        model_name
    )

    metadata = load_metadata(normalized)

    return {
        "status": "success",

        "model": normalized,

        "source": "project_metadata",

        "filename":
            METADATA_PATHS[normalized].name,

        "metadata": deepcopy(metadata)
    }


def get_metadata_field(
    model_name,
    field_path
):

    normalized = normalize_model_name(
        model_name
    )

    if (
        not isinstance(field_path, str)
        or not field_path.strip()
    ):

        raise ValueError(
            "Invalid metadata field path."
        )

    metadata = load_metadata(normalized)

    current = metadata

    for key in field_path.split("."):

        if (
            not isinstance(current, dict)
            or key not in current
        ):

            return {
                "status": "not_found",

                "model": normalized,

                "field": field_path,

                "value": None
            }

        current = current[key]

    return {
        "status": "success",

        "model": normalized,

        "field": field_path,

        "value": deepcopy(current)
    }


def list_metadata_fields(model_name):

    normalized = normalize_model_name(
        model_name
    )

    metadata = load_metadata(normalized)

    return list(metadata.keys())


def clear_metadata_cache():

    load_metadata.cache_clear()
