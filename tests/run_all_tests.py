
import os
import sys
import json
import time
import subprocess

from pathlib import Path
from datetime import datetime, timezone


# ==================================================
# 1. Project Configuration
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEST_DIR = PROJECT_ROOT / "tests"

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
# 2. Test Configuration
# ==================================================

EXCLUDED_TESTS = {
    "test_food_agent_live.py"
}

TEST_TIMEOUT_SECONDS = 600


TEST_GROUPS = {

    "Project Structure": [

        "test_project_structure",

        "test_deployment_readiness",

        "test_artifact_integrity",
        "test_deployment_artifacts"
    ],

    "Data and ML": [

        "test_nutrition_service",

        "test_nutrition_lookup_service",

        "test_nutrient_normalization",

        "test_nutrition_reproduction",

        "test_recall_service",

        "test_ml_report"
    ],

    "CNN and YOLO": [

        "test_classification_service",

        "test_resnet18_preprocessing_reproduction",

        "test_detection_service",

        "test_image_visualization"
    ],

    "RAG and Vector Retrieval": [

        "test_bm25_signature",

        "test_rag_artifacts",

        "test_rag_determinism",

        "test_rag_service",

        "test_vector_retrieval"
    ],

    "Agent and Tools": [

        "test_food_tools",

        "test_food_agent"
    ],

    "FastAPI and Webhook": [

        "test_fastapi_app",

        "test_data_api",

        "test_ai_api",

        "test_webhook_api",

        "test_comment_management"
    ],

    "Frontend": [

        "test_comment_api_client"
    ],

    "Security": [

        "test_rate_limiter",

        "test_security",
        
        "test_legacy_webhook_security"
    ]
}

# ==================================================
# 3. Offline Test Bootstrap
# ==================================================

OFFLINE_BOOTSTRAP = """
import sys
import socket
import runpy

original_connect = socket.socket.connect
original_connect_ex = socket.socket.connect_ex


def is_local_address(address):

    if not isinstance(address, tuple):
        return True

    host = str(address[0]).lower()

    return host in {
        "localhost",
        "127.0.0.1",
        "::1"
    } or host.startswith("127.")


def guarded_connect(self, address):

    if not is_local_address(address):
        raise OSError(
            "External network blocked during offline test."
        )

    return original_connect(self, address)


def guarded_connect_ex(self, address):

    if not is_local_address(address):
        raise OSError(
            "External network blocked during offline test."
        )

    return original_connect_ex(self, address)


socket.socket.connect = guarded_connect
socket.socket.connect_ex = guarded_connect_ex

module = sys.argv[1]

sys.argv = [module]

runpy.run_module(
    module,
    run_name="__main__"
)
"""


# ==================================================
# 4. Validate Test Inventory
# ==================================================

def validate_test_inventory():

    discovered = {

        path.stem

        for path in TEST_DIR.glob("test_*.py")

        if path.name not in EXCLUDED_TESTS
    }

    configured_list = [

        name

        for names in TEST_GROUPS.values()

        for name in names
    ]

    configured = set(configured_list)

    if len(configured_list) != len(configured):

        raise RuntimeError(
            "Duplicate test configuration."
        )

    missing = configured - discovered

    unregistered = discovered - configured

    if missing:

        raise FileNotFoundError(
            f"Missing test files: {sorted(missing)}"
        )

    if unregistered:

        raise RuntimeError(
            f"Unregistered tests: "
            f"{sorted(unregistered)}"
        )

    return len(configured)


# ==================================================
# 5. Execute Single Test Module
# ==================================================

def run_test_module(
    module_name,
    group_name
):

    started = time.perf_counter()

    environment = os.environ.copy()

    environment.update({

        "PYTHONUTF8": "1",

        "PYTHONIOENCODING": "utf-8",

        "HF_HUB_OFFLINE": "1",

        "TRANSFORMERS_OFFLINE": "1",

        "HF_HUB_DISABLE_TELEMETRY": "1",

        "ANONYMIZED_TELEMETRY": "False",

        "FOOD_DETECTIVE_RATE_LIMIT_ENABLED":
            "false",
        
        "FOOD_DETECTIVE_LEGACY_WEBHOOK_ENABLED":
            "true",    

        "GEMINI_API_KEY":
            "offline-test-placeholder",

        "GOOGLE_API_KEY":
            "offline-test-placeholder",

        "FOOD_SAFETY_API_KEY":
            "offline-test-placeholder"
    })

    command = [

        sys.executable,

        "-u",

        "-X",

        "utf8",

        "-c",

        OFFLINE_BOOTSTRAP,

        f"tests.{module_name}"
    ]

    try:

        completed = subprocess.run(

            command,

            cwd=str(PROJECT_ROOT),

            env=environment,

            capture_output=True,

            text=True,

            encoding="utf-8",

            errors="replace",

            timeout=TEST_TIMEOUT_SECONDS
        )

        status = (

            "PASS"

            if completed.returncode == 0

            else "FAIL"
        )

        stdout = completed.stdout

        stderr = completed.stderr

        return_code = completed.returncode

    except subprocess.TimeoutExpired as error:

        status = "TIMEOUT"

        stdout = (
            error.stdout or ""
        )

        stderr = (
            error.stderr or ""
        )

        if isinstance(stdout, bytes):

            stdout = stdout.decode(
                "utf-8",
                errors="replace"
            )

        if isinstance(stderr, bytes):

            stderr = stderr.decode(
                "utf-8",
                errors="replace"
            )

        return_code = None

    elapsed = (

        time.perf_counter()

        - started
    )

    return {

        "group": group_name,

        "module": module_name,

        "status": status,

        "return_code": return_code,

        "elapsed_seconds": round(
            elapsed,
            4
        ),

        "stdout": stdout,

        "stderr": stderr
    }


# ==================================================
# 6. Save Validation Results
# ==================================================

def save_results(results, summary):

    timestamp = datetime.now(
        timezone.utc
    ).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = (

        RESULT_DIR

        / f"final_test_report_{timestamp}.json"
    )

    summary_path = (

        RESULT_DIR

        / "final_test_summary.json"
    )

    log_path = (

        RESULT_DIR

        / f"final_test_log_{timestamp}.txt"
    )

    report = {

        "summary": summary,

        "results": results
    }

    report_path.write_text(

        json.dumps(

            report,

            ensure_ascii=False,

            indent=2
        ),

        encoding="utf-8"
    )

    summary_path.write_text(

        json.dumps(

            summary,

            ensure_ascii=False,

            indent=2
        ),

        encoding="utf-8"
    )

    with log_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for result in results:

            file.write(
                "=" * 75 + "\n"
            )

            file.write(
                result["module"] + "\n"
            )

            file.write(
                result["status"] + "\n"
            )

            file.write(
                "=" * 75 + "\n"
            )

            file.write(
                result["stdout"] + "\n"
            )

            file.write(
                result["stderr"] + "\n"
            )

    return {

        "report": str(report_path),

        "summary": str(summary_path),

        "log": str(log_path)
    }


# ==================================================
# 7. Main Test Runner
# ==================================================

def main():

    print("=" * 75)

    print(
        "FOOD DETECTIVE - "
        "FINAL OFFLINE TEST SUITE"
    )

    print("=" * 75)

    total_tests = validate_test_inventory()

    print("Configured Test Modules:", total_tests)

    print("Excluded Live Tests:", sorted(EXCLUDED_TESTS))

    print("External Network: Blocked in test process")

    print("Gemini Credentials: Test placeholders")

    print("=" * 75)

    started = time.perf_counter()

    results = []

    current = 0

    for group, modules in TEST_GROUPS.items():

        print("\n" + "-" * 75)

        print("GROUP:", group)

        print("-" * 75)

        for module_name in modules:

            current += 1

            print(

                f"[{current:02d}/{total_tests:02d}] "

                f"{module_name}",

                end=" ... ",

                flush=True
            )

            result = run_test_module(

                module_name,

                group
            )

            results.append(result)

            print(

                f"{result['status']} "

                f"({result['elapsed_seconds']:.2f}s)"
            )

            if result["status"] != "PASS":

                print("\n[FAILURE DETAILS]")

                print(
                    result["stdout"][-3000:]
                )

                print(
                    result["stderr"][-3000:]
                )


    # ==============================================
    # Final Statistics
    # ==============================================

    passed = sum(

        result["status"] == "PASS"

        for result in results
    )

    failed = sum(

        result["status"] == "FAIL"

        for result in results
    )

    timed_out = sum(

        result["status"] == "TIMEOUT"

        for result in results
    )

    elapsed = (

        time.perf_counter()

        - started
    )

    summary = {

        "project": "FOOD DETECTIVE",

        "executed_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "python_version": sys.version,

        "total_test_modules": total_tests,

        "passed": passed,

        "failed": failed,

        "timed_out": timed_out,

        "excluded_live_tests": sorted(
            EXCLUDED_TESTS
        ),

        "pass_rate": passed / total_tests,

        "total_elapsed_seconds": round(
            elapsed,
            4
        ),

        "external_network_guard": True,

        "status": (

            "PASS"

            if passed == total_tests

            else "FAIL"
        )
    }

    output_paths = save_results(

        results,

        summary
    )

    print("\n" + "=" * 75)

    print("FINAL TEST SUMMARY")

    print("=" * 75)

    print("Total Test Modules:", total_tests)

    print("Passed:", passed)

    print("Failed:", failed)

    print("Timeout:", timed_out)

    print(

        "Pass Rate:",

        f"{passed / total_tests * 100:.2f}%"
    )

    print(

        "Total Elapsed:",

        f"{elapsed:.2f}s"
    )

    print("\nSaved Reports:")

    for name, path in output_paths.items():

        print(f"{name}: {path}")

    print(

        "\nFINAL OFFLINE TEST SUITE:",

        summary["status"]
    )

    print("=" * 75)

    return (

        0

        if passed == total_tests

        else 1
    )


if __name__ == "__main__":

    raise SystemExit(main())
