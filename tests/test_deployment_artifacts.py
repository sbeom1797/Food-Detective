
import json

from pathlib import Path

from dotenv import dotenv_values


# ==================================================
# 1. Project Configuration
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validation"
)

RESULT_PATH = (
    RESULT_DIR
    / "deployment_artifacts_report.json"
)


# ==================================================
# 2. Required Deployment Files
# ==================================================

REQUIRED_FILES = {

    "Docker Configuration": [

        ".dockerignore",

        "Dockerfile",

        "docker-compose.yml",

        "requirements-docker.txt"
    ],

    "Application": [

        "backend/main.py",

        "frontend/app.py",

        "frontend/api_client.py",

        ".streamlit/config.toml"
    ],

    "Machine Learning": [

        "models/best_full_model.joblib",

        "models/best_basic_model.joblib",

        "models/model_metadata.json",

        "models/selection_config.json",

        "models/basic_model_metrics.csv",

        "models/full_model_metrics.csv",

        "models/test_metrics.csv"
    ],

    "ResNet-18": [

        "models/food101/resnet18_food101.pth",

        "models/food101/resnet18_food101_metadata.json",

        "models/food101/class_names.json",

        "models/food101/calibration_config.json"
    ],

    "YOLOv8n": [

        "models/yolo/yolov8n.pt",

        "models/yolo/yolo_config.json",

        "models/yolo/yolo_metadata.json"
    ],

    "RAG": [

        "models/rag/rag_deployment_config.json",

        "models/rag/rag_metadata.json",

        "models/rag/rag_artifact_manifest.json",

        "models/rag/system_prompt.txt",

        "models/rag/rag_runtime_settings.json",

        "models/rag/vector_retrieval_config.json",

        "documents/food_knowledge/knowledge_documents.jsonl",

        "documents/food_knowledge/original_documents.jsonl"
    ],

    "Embedding": [

        "models/embedding/local_embedding_metadata.json",

        "models/embedding/multilingual-e5-small/model.safetensors",

        "models/embedding/multilingual-e5-small/tokenizer.json",

        "models/embedding/multilingual-e5-small/config.json"
    ],

    "Vector Database": [

        "vectorstore/food_knowledge_local/chroma.sqlite3"
    ],

    "Processed Data": [

        "data/processed/food_data.parquet",

        "data/processed/food_info.csv",

        "data/processed/nutrients.csv",

        "data/processed/food_recall_clean.parquet"
    ],

    "Security": [

        "backend/core/rate_limiter.py",

        "backend/core/security.py",

        "backend/storage/database.py",

        "backend/storage/comment_repository.py",

        "backend/storage/settings_repository.py"
    ]
}


# ==================================================
# 3. Required Docker Exclusions
# ==================================================

REQUIRED_EXCLUSIONS = [

    ".env",

    ".venv/",

    ".git/",

    "data/raw/",

    "data/runtime/",

    "notebooks/",

    "training/",

    "tests/",

    "models/food101/checkpoints/",

    "models/candidates/"
]


# ==================================================
# 4. File Validation
# ==================================================

def inspect_required_files():

    results = []

    for category, filenames in REQUIRED_FILES.items():

        print(f"\n[{category}]")

        for filename in filenames:

            path = PROJECT_ROOT / filename

            exists = path.is_file()

            size_bytes = (
                path.stat().st_size
                if exists
                else 0
            )

            passed = exists and size_bytes > 0

            results.append({

                "category": category,

                "path": filename,

                "exists": exists,

                "size_bytes": size_bytes,

                "passed": passed
            })

            status = "PASS" if passed else "FAIL"

            print(
                f"{status:5s} | "
                f"{size_bytes / 1024**2:10.3f} MiB | "
                f"{filename}"
            )

    return results


# ==================================================
# 5. Docker Ignore Validation
# ==================================================

def inspect_dockerignore():

    path = PROJECT_ROOT / ".dockerignore"

    lines = {

        line.strip()

        for line in path.read_text(
            encoding="utf-8-sig"
        ).splitlines()

        if line.strip()

        and not line.strip().startswith("#")
    }

    results = []

    for pattern in REQUIRED_EXCLUSIONS:

        passed = pattern in lines

        results.append({

            "pattern": pattern,

            "passed": passed
        })

        print(
            f"{'PASS' if passed else 'FAIL':5s} | "
            f"{pattern}"
        )

    return results


# ==================================================
# 6. Secret Validation
# ==================================================

def inspect_embedded_secrets():

    config = dotenv_values(
        PROJECT_ROOT / ".env"
    )

    secret_names = [

        "GEMINI_API_KEY",

        "FOOD_SAFETY_API_KEY",

        "WEBHOOK_SECRET"
    ]

    filenames = [

        "Dockerfile",

        "docker-compose.yml",

        "requirements-docker.txt",

        ".dockerignore"
    ]

    findings = []

    for filename in filenames:

        text = (
            PROJECT_ROOT / filename
        ).read_text(
            encoding="utf-8-sig"
        )

        for name in secret_names:

            value = (
                config.get(name) or ""
            ).strip()

            if value and value in text:

                findings.append({

                    "file": filename,

                    "secret_name": name
                })

    print("Embedded Secret Findings:", len(findings))

    print("Actual Secret Values Printed: False")

    return findings


# ==================================================
# 7. Docker Configuration Validation
# ==================================================

def inspect_docker_configuration():

    dockerfile = (
        PROJECT_ROOT / "Dockerfile"
    ).read_text(
        encoding="utf-8-sig"
    )

    compose = (
        PROJECT_ROOT / "docker-compose.yml"
    ).read_text(
        encoding="utf-8-sig"
    )

    checks = {

        "Non-root User":
            "USER appuser" in dockerfile,

        "CPU PyTorch Index":
            "https://download.pytorch.org/whl/cpu"
            in dockerfile,

        "Dependency Validation":
            "python -m pip check"
            in dockerfile,

        "Single FastAPI Worker":
            '"--workers", "1"'
            in dockerfile,

        "Persistent SQLite Volume":
            "food_detective_runtime:/app/data/runtime"
            in compose,

        "Internal API Connection":
            "http://backend:8000"
            in compose,

        "Backend Health Check":
            "127.0.0.1:8000/health"
            in compose,

        "Frontend Health Check":
            "127.0.0.1:8501/_stcore/health"
            in compose,

        "Legacy Webhook Disabled":
            'FOOD_DETECTIVE_LEGACY_WEBHOOK_ENABLED: "false"'
            in compose,

        "Rate Limiter Enabled":
            'FOOD_DETECTIVE_RATE_LIMIT_ENABLED: "true"'
            in compose,

        "Proxy Header Protection":
            "--no-proxy-headers"
            in compose,

        "Local Port Binding":
           '"127.0.0.1:8001:8000"' in compose
           and '"127.0.0.1:8502:8501"' in compose
    }

    for name, passed in checks.items():

        print(
            f"{name:35s} | "
            f"{'PASS' if passed else 'FAIL'}"
        )

    return checks


# ==================================================
# 8. Vector Index Validation
# ==================================================

def inspect_vector_index():

    directory = (
        PROJECT_ROOT
        / "vectorstore"
        / "food_knowledge_local"
    )

    files = [

        path

        for path in directory.rglob("*.bin")

        if path.is_file()

        and path.stat().st_size > 0
    ]

    passed = len(files) > 0

    print("Vector Index Files:", len(files))

    print(
        "Vector Index Presence:",
        "PASS" if passed else "FAIL"
    )

    return {

        "file_count": len(files),

        "passed": passed
    }


# ==================================================
# 9. Main Test
# ==================================================

def test_deployment_artifacts():

    print("=" * 85)

    print(
        "FOOD DETECTIVE - "
        "DEPLOYMENT ARTIFACT VALIDATION"
    )

    print("=" * 85)

    print("\n[1. Required Files]")

    file_results = inspect_required_files()

    print("\n[2. Docker Exclusions]")

    exclusion_results = inspect_dockerignore()

    print("\n[3. Embedded Secrets]")

    secret_findings = inspect_embedded_secrets()

    print("\n[4. Docker Configuration]")

    docker_checks = inspect_docker_configuration()

    print("\n[5. Vector Index]")

    vector_result = inspect_vector_index()


    # ==============================================
    # Summary
    # ==============================================

    file_passed = sum(

        result["passed"]

        for result in file_results
    )

    exclusion_passed = sum(

        result["passed"]

        for result in exclusion_results
    )

    docker_passed = sum(
        docker_checks.values()
    )

    passed = (

        file_passed == len(file_results)

        and exclusion_passed
        == len(exclusion_results)

        and not secret_findings

        and all(docker_checks.values())

        and vector_result["passed"]
    )

    required_bytes = sum(

        result["size_bytes"]

        for result in file_results
    )

    report = {

        "project": "FOOD DETECTIVE",

        "validation_type":
            "local_deployment_static_validation",

        "required_files_total":
            len(file_results),

        "required_files_passed":
            file_passed,

        "required_files_size_mib":
            round(required_bytes / 1024**2, 3),

        "exclusions_total":
            len(exclusion_results),

        "exclusions_passed":
            exclusion_passed,

        "embedded_secret_findings":
            secret_findings,

        "docker_checks_total":
            len(docker_checks),

        "docker_checks_passed":
            docker_passed,

        "vector_index":
            vector_result,

        "files":
            file_results,

        "exclusions":
            exclusion_results,

        "docker_checks":
            docker_checks,

        "container_runtime_verified":
            False,

        "additional_gemini_calls":
            0,

        "status":
            "PASS" if passed else "FAIL"
    }

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_PATH.write_text(

        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),

        encoding="utf-8"
    )

    print("\n" + "=" * 85)

    print("DEPLOYMENT VALIDATION SUMMARY")

    print("=" * 85)

    print(
        "Required Files:",
        f"{file_passed}/{len(file_results)}"
    )

    print(
        "Docker Exclusions:",
        f"{exclusion_passed}/{len(exclusion_results)}"
    )

    print(
        "Docker Configuration:",
        f"{docker_passed}/{len(docker_checks)}"
    )

    print(
        "Embedded Secret Findings:",
        len(secret_findings)
    )

    print(
        "Required File Size:",
        round(required_bytes / 1024**2, 3),
        "MiB"
    )

    print("Additional Gemini API Calls: 0")

    print("Container Runtime Verified: False")

    print("Report:", RESULT_PATH)

    print(
        "DEPLOYMENT ARTIFACT VALIDATION:",
        "PASS" if passed else "FAIL"
    )

    print("=" * 85)

    assert passed, (
        "Deployment artifact validation failed."
    )


if __name__ == "__main__":

    test_deployment_artifacts()
