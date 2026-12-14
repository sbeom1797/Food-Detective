
import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validation"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# 1. Required Deployment Artifacts
# ==================================================

ARTIFACT_GROUPS = {

    "Machine Learning": [

        "models/best_basic_model.joblib",

        "models/best_full_model.joblib",

        "models/selection_config.json",

        "models/model_metadata.json",

        "models/basic_model_metrics.csv",

        "models/full_model_metrics.csv",

        "models/tuning_metrics.csv",

        "models/test_metrics.csv"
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

        "models/rag/vector_retrieval_config.json",

        "documents/food_knowledge/original_documents.jsonl",

        "documents/food_knowledge/knowledge_documents.jsonl"
    ],

    "Nutrition and Recall Data": [

        "data/processed/food_info.csv",

        "data/processed/nutrients.csv",

        "data/processed/food_recall_clean.parquet"
    ],

    "Vector Retrieval": [

        "models/embedding/local_embedding_metadata.json",

        "models/embedding/multilingual-e5-small/modules.json",

        "vectorstore/food_knowledge_local/chroma.sqlite3"
    ]
}


# ==================================================
# 2. Previously Verified Hashes
# ==================================================

EXPECTED_HASHES = {

    "models/food101/resnet18_food101.pth":
        "1411f50437b4b57810f35b5d29d202d565d411bee3213add6f1f25c6106d933c",

    "documents/food_knowledge/knowledge_documents.jsonl":
        "94097a99448d02aacc94f9ec41b7e6459e43e754d38e5996e1983ec41ba993c0"
}


# ==================================================
# 3. SHA-256 Calculation
# ==================================================

def calculate_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        while True:

            chunk = file.read(
                1024 * 1024
            )

            if not chunk:

                break

            digest.update(chunk)

    return digest.hexdigest()


def size_mib(size_bytes):

    return round(
        size_bytes / (1024 ** 2),
        4
    )


# ==================================================
# 4. Artifact Inspection
# ==================================================

def inspect_artifact(relative_path, group):

    path = PROJECT_ROOT / relative_path

    if not path.is_file():

        return {

            "group": group,

            "path": relative_path,

            "status": "MISSING",

            "size_bytes": 0,

            "size_mib": 0,

            "sha256": None
        }

    size_bytes = path.stat().st_size

    sha256 = calculate_sha256(path)

    expected_hash = EXPECTED_HASHES.get(
        relative_path
    )

    if size_bytes == 0:

        status = "EMPTY"

    elif expected_hash is not None:

        status = (

            "PASS"

            if sha256 == expected_hash

            else "HASH_MISMATCH"
        )

    else:

        status = "RECORDED"

    return {

        "group": group,

        "path": relative_path,

        "status": status,

        "size_bytes": size_bytes,

        "size_mib": size_mib(size_bytes),

        "sha256": sha256,

        "expected_sha256": expected_hash,

        "reference_hash_available":
            expected_hash is not None
    }


# ==================================================
# 5. Directory Size Inspection
# ==================================================

def inspect_directory(relative_path):

    path = PROJECT_ROOT / relative_path

    if not path.is_dir():

        return {

            "path": relative_path,

            "exists": False,

            "files": 0,

            "size_bytes": 0,

            "size_mib": 0
        }

    files = [

        file

        for file in path.rglob("*")

        if file.is_file()
    ]

    total_size = sum(

        file.stat().st_size

        for file in files
    )

    return {

        "path": relative_path,

        "exists": True,

        "files": len(files),

        "size_bytes": total_size,

        "size_mib": size_mib(total_size)
    }


# ==================================================
# 6. Main Artifact Validation
# ==================================================

def test_artifact_integrity():

    print("=" * 75)

    print(
        "FOOD DETECTIVE - "
        "DEPLOYMENT ARTIFACT INTEGRITY"
    )

    print("=" * 75)

    results = []

    for group, paths in ARTIFACT_GROUPS.items():

        print("\n[" + group + "]")

        for relative_path in paths:

            result = inspect_artifact(

                relative_path,

                group
            )

            results.append(result)

            print(

                f"{result['status']:14s} | "

                f"{result['size_mib']:10.4f} MiB | "

                f"{relative_path}"
            )


    # ==============================================
    # Directory Size Report
    # ==============================================

    directory_paths = [

        "backend",

        "frontend",

        "models",

        "models/food101",

        "models/yolo",

        "models/embedding/multilingual-e5-small",

        "models/rag",

        "documents/food_knowledge",

        "vectorstore/food_knowledge_local",

        "data/processed",

        "data/raw",

        ".venv"
    ]

    directories = [

        inspect_directory(relative_path)

        for relative_path in directory_paths
    ]

    print("\n" + "=" * 75)

    print("DIRECTORY SIZE REPORT")

    print("=" * 75)

    for directory in directories:

        print(

            f"{directory['size_mib']:12.4f} MiB | "

            f"{directory['files']:8d} files | "

            f"{directory['path']}"
        )


    # ==============================================
    # Summary
    # ==============================================

    failed = [

        result

        for result in results

        if result["status"] in {

            "MISSING",

            "EMPTY",

            "HASH_MISMATCH"
        }
    ]

    verified_hashes = sum(

        result["status"] == "PASS"

        for result in results
    )

    recorded_hashes = sum(

        result["status"] == "RECORDED"

        for result in results
    )

    total_bytes = sum(

        result["size_bytes"]

        for result in results
    )

    summary = {

        "project": "FOOD DETECTIVE",

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "total_artifacts": len(results),

        "verified_reference_hashes":
            verified_hashes,

        "recorded_new_hashes":
            recorded_hashes,

        "failed_artifacts": len(failed),

        "total_size_bytes": total_bytes,

        "total_size_mib": size_mib(
            total_bytes
        ),

        "status": (

            "PASS"

            if not failed

            else "FAIL"
        )
    }

    manifest = {

        "summary": summary,

        "artifacts": results,

        "directories": directories
    }

    output_path = (

        RESULT_DIR

        / "deployment_artifact_manifest.json"
    )

    output_path.write_text(

        json.dumps(

            manifest,

            ensure_ascii=False,

            indent=2
        ),

        encoding="utf-8"
    )

    print("\n" + "=" * 75)

    print("ARTIFACT INTEGRITY SUMMARY")

    print("=" * 75)

    print("Total Artifacts:", len(results))

    print(
        "Verified Reference Hashes:",
        verified_hashes
    )

    print(
        "New Hashes Recorded:",
        recorded_hashes
    )

    print("Failed Artifacts:", len(failed))

    print(
        "Selected Artifact Size:",
        size_mib(total_bytes),
        "MiB"
    )

    print("Manifest:", output_path)

    print(

        "DEPLOYMENT ARTIFACT INTEGRITY:",

        summary["status"]
    )

    if failed:

        print("\n[FAILED ARTIFACTS]")

        for result in failed:

            print(

                result["status"],

                result["path"]
            )

        raise AssertionError(
            "Artifact integrity validation failed."
        )


if __name__ == "__main__":

    test_artifact_integrity()
