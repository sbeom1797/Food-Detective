import os

from pathlib import Path
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]

BACKEND_DIR = PROJECT_ROOT / "backend"

MODEL_DIR = PROJECT_ROOT / "models"

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"

PROCESSED_DATA_DIR = DATA_DIR / "processed"

DOCUMENT_DIR = PROJECT_ROOT / "documents"

VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"


load_dotenv(
    PROJECT_ROOT / ".env",
    override=False
)


GEMINI_API_KEY = os.getenv(
    "GEMINI_API_KEY", ""
).strip()

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
).strip()

FOOD_SAFETY_API_KEY = os.getenv(
    "FOOD_SAFETY_API_KEY", ""
).strip()


MAX_QUESTION_CHARACTERS = 2000

API_TIMEOUT_SECONDS = 60

MAX_API_RETRIES = 0

INFERENCE_DEVICE = "cpu"


ML_FULL_MODEL_PATH = (
    MODEL_DIR / "best_full_model.joblib"
)

ML_BASIC_MODEL_PATH = (
    MODEL_DIR / "best_basic_model.joblib"
)

ML_METADATA_PATH = (
    MODEL_DIR / "model_metadata.json"
)


RESNET18_MODEL_PATH = (
    MODEL_DIR
    / "food101"
    / "resnet18_food101.pth"
)

RESNET18_METADATA_PATH = (
    MODEL_DIR
    / "food101"
    / "resnet18_food101_metadata.json"
)

RESNET18_CALIBRATION_PATH = (
    MODEL_DIR
    / "food101"
    / "calibration_config.json"
)


YOLO_MODEL_PATH = (
    MODEL_DIR / "yolo" / "yolov8n.pt"
)

YOLO_METADATA_PATH = (
    MODEL_DIR / "yolo" / "yolo_metadata.json"
)

YOLO_CONFIG_PATH = (
    MODEL_DIR / "yolo" / "yolo_config.json"
)


RAG_MODEL_DIR = MODEL_DIR / "rag"

RAG_METADATA_PATH = (
    RAG_MODEL_DIR / "rag_metadata.json"
)

RAG_CONFIG_PATH = (
    RAG_MODEL_DIR / "rag_deployment_config.json"
)

RAG_MANIFEST_PATH = (
    RAG_MODEL_DIR / "rag_artifact_manifest.json"
)

RAG_PROMPT_PATH = (
    RAG_MODEL_DIR / "system_prompt.txt"
)


FOOD_INFO_PATH = (
    PROCESSED_DATA_DIR / "food_info.csv"
)

NUTRIENTS_PATH = (
    PROCESSED_DATA_DIR / "nutrients.csv"
)

FOOD_RECALL_PATH = (
    PROCESSED_DATA_DIR / "food_recall_clean.parquet"
)


def validate_project_structure():

    required_paths = {

        "ml_full_model": ML_FULL_MODEL_PATH,

        "ml_basic_model": ML_BASIC_MODEL_PATH,

        "ml_metadata": ML_METADATA_PATH,

        "resnet18_model": RESNET18_MODEL_PATH,

        "resnet18_metadata": RESNET18_METADATA_PATH,

        "resnet18_calibration":
            RESNET18_CALIBRATION_PATH,

        "yolo_model": YOLO_MODEL_PATH,

        "yolo_metadata": YOLO_METADATA_PATH,

        "yolo_config": YOLO_CONFIG_PATH,

        "rag_metadata": RAG_METADATA_PATH,

        "rag_config": RAG_CONFIG_PATH,

        "rag_manifest": RAG_MANIFEST_PATH,

        "rag_prompt": RAG_PROMPT_PATH,

        "food_info": FOOD_INFO_PATH,

        "nutrients": NUTRIENTS_PATH,

        "food_recall": FOOD_RECALL_PATH
    }

    return {

        name: {

            "path": str(path),

            "exists": path.is_file()
        }

        for name, path in required_paths.items()
    }