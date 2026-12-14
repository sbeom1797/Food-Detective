
from pathlib import Path

from dotenv import dotenv_values


PROJECT_ROOT = Path(__file__).resolve().parents[1]


REQUIRED_FILES = {
    "Backend": [
        "backend/main.py",
        "backend/core/config.py",
        "backend/agents/food_agent.py",
        "backend/services/rag_service.py",
        "backend/services/webhook_service.py"
    ],

    "Frontend": [
        "frontend/app.py",
        "frontend/api_client.py",
        "frontend/components/layout.py",
        "frontend/components/image_visualization.py",
        ".streamlit/config.toml"
    ],

    "ML Models": [
        "models/best_basic_model.joblib",
        "models/best_full_model.joblib",
        "models/model_metadata.json",
        "models/selection_config.json"
    ],

    "ResNet-18": [
        "models/food101/resnet18_food101.pth",
        "models/food101/resnet18_food101_metadata.json",
        "models/food101/calibration_config.json",
        "models/food101/class_names.json"
    ],

    "YOLOv8n": [
        "models/yolo/yolov8n.pt",
        "models/yolo/yolo_metadata.json",
        "models/yolo/yolo_config.json"
    ],

    "RAG": [
        "models/rag/rag_deployment_config.json",
        "models/rag/rag_metadata.json",
        "models/rag/rag_artifact_manifest.json",
        "models/rag/rag_runtime_settings.json",
        "models/rag/system_prompt.txt",
        "documents/food_knowledge/original_documents.jsonl",
        "documents/food_knowledge/knowledge_documents.jsonl"
    ],

    "Data": [
        "data/processed/food_info.csv",
        "data/processed/nutrients.csv",
        "data/processed/food_recall_clean.parquet"
    ],

    "Configuration": [
        ".env",
        ".env.example",
        ".gitignore",
        "requirements.txt"
    ]
}


def test_deployment_readiness():

    print("=" * 75)
    print("FOOD DETECTIVE - DEPLOYMENT READINESS")
    print("=" * 75)

    missing = []
    total_files = 0
    available_files = 0
    total_size = 0

    # ==========================================
    # 1. Required Files
    # ==========================================

    for category, files in REQUIRED_FILES.items():

        print(f"\n[{category}]")

        for relative_path in files:

            total_files += 1

            path = PROJECT_ROOT / relative_path

            if path.is_file() and path.stat().st_size > 0:

                size = path.stat().st_size

                available_files += 1
                total_size += size

                print(
                    f"PASS | {relative_path} "
                    f"| {size / 1024**2:.3f} MiB"
                )

            else:

                missing.append(relative_path)

                print(f"FAIL | {relative_path}")

    # ==========================================
    # 2. Streamlit Pages
    # ==========================================

    print("\n[Streamlit Pages]")

    pages = sorted(
        (PROJECT_ROOT / "frontend/pages").glob("*.py")
    )

    pages = [
        page for page in pages
        if page.name != "__init__.py"
    ]

    for page in pages:

        print(page.name)

    frontend_pass = len(pages) == 8

    print("Feature Pages:", len(pages))
    print("Total Pages:", len(pages) + 1)

    # ==========================================
    # 3. Environment Variables
    # ==========================================

    print("\n[Environment Variables]")

    config = dotenv_values(
        PROJECT_ROOT / ".env"
    )

    required_env = [
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "WEBHOOK_SECRET"
    ]

    env_pass = True

    for key in required_env:

        configured = bool(
            (config.get(key) or "").strip()
        )

        env_pass = env_pass and configured

        print(
            f"{key}: "
            f"{'Configured' if configured else 'Missing'}"
        )

    webhook_token = (
        config.get("WEBHOOK_SECRET") or ""
    ).strip()

    print(
        "Webhook Token Length:",
        len(webhook_token)
    )

    # ==========================================
    # 4. Directory Status
    # ==========================================

    print("\n[Optional / Evaluation Directories]")

    directories = [
        "notebooks",
        "training",
        "vectorstore",
        "models/embedding",
        "data/processed/rag/evaluation",
        "data/processed/rag/generation",
        "data/raw/food-101"
    ]

    for relative_path in directories:

        path = PROJECT_ROOT / relative_path

        print(
            f"{relative_path}: "
            f"{'Available' if path.is_dir() else 'Missing'}"
        )

    # ==========================================
    # 5. Summary
    # ==========================================

    print("\n" + "=" * 75)

    print("Required Files:", total_files)

    print("Available Files:", available_files)

    print("Missing Files:", len(missing))

    print(
        "Required File Size:",
        f"{total_size / 1024**2:.2f} MiB"
    )

    print(
        "Frontend Pages:",
        "PASS" if frontend_pass else "FAIL"
    )

    print(
        "Environment Configuration:",
        "PASS" if env_pass else "FAIL"
    )

    print("Additional Gemini API Requests: 0")

    if missing:

        print("\nMissing file list:")

        for item in missing:

            print("-", item)

    passed = (
        not missing
        and frontend_pass
        and env_pass
    )

    print(
        "\nDEPLOYMENT READINESS:",
        "PASS" if passed else "FAIL"
    )

    print("=" * 75)

    assert passed, "Deployment readiness check failed."


if __name__ == "__main__":

    test_deployment_readiness()
