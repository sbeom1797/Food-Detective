
import json
import time
import uuid

from pathlib import Path
from datetime import datetime, timezone

import requests

from dotenv import dotenv_values


# ==================================================
# 1. Configuration
# ==================================================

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

API_BASE_URL = "http://127.0.0.1:8000"

POLL_INTERVAL_SECONDS = 0.25

MAX_WAIT_SECONDS = 300

ENV = dotenv_values(
    PROJECT_ROOT / ".env"
)

WEBHOOK_TOKEN = (
    ENV.get("WEBHOOK_SECRET") or ""
).strip()


# ==================================================
# 2. HTTP Client
# ==================================================

def api_request(method, path, payload=None):

    response = requests.request(

        method,

        API_BASE_URL + path,

        headers={
            "X-Webhook-Token": WEBHOOK_TOKEN
        },

        json=payload,

        timeout=(5, 30)
    )

    response.raise_for_status()

    return (
        response.status_code,
        response.json()
    )


# ==================================================
# 3. Live Benchmark
# ==================================================

def benchmark_async_webhook():

    print("=" * 75)

    print(
        "FOOD DETECTIVE - "
        "ASYNC WEBHOOK LIVE BENCHMARK"
    )

    print("=" * 75)

    if not WEBHOOK_TOKEN:

        raise RuntimeError(
            "WEBHOOK_SECRET is not configured."
        )


    # ==============================================
    # Server Health
    # ==============================================

    status_code, health = api_request(

        "GET",

        "/health"
    )

    assert status_code == 200

    assert health["status"] == "healthy"

    print("01. Server Health: PASS")


    # ==============================================
    # Settings Check
    # ==============================================

    _, settings = api_request(

        "GET",

        "/api/settings"
    )

    assert settings["auto_reply_enabled"] is True, (
        "Enable automatic replies before benchmarking."
    )

    print("02. System Settings: PASS")


    # ==============================================
    # Comment Payload
    # ==============================================

    comment_id = (

        "BENCHMARK-"

        + uuid.uuid4().hex
    )

    payload = {

        "comment_id": comment_id,

        "platform": "local",

        "author": "benchmark_user",

        "comment": (
            "생바나나 100g의 "
            "단백질과 칼륨 함량을 알려줘."
        )
    }

    print("\nComment ID:", comment_id)

    print("Comment:", payload["comment"])


    # ==============================================
    # HTTP Reception Latency
    # ==============================================

    started = time.perf_counter()

    status_code, receipt = api_request(

        "POST",

        "/webhook/comment",

        payload
    )

    reception_ms = (

        time.perf_counter()

        - started

    ) * 1000

    assert status_code == 202

    assert receipt["status"] == "pending"

    assert receipt["duplicate"] is False

    print("\n03. HTTP 202 Reception: PASS")

    print(

        "Reception Latency:",

        round(reception_ms, 3),

        "ms"
    )


    # ==============================================
    # Poll Comment Status
    # ==============================================

    timeline = []

    previous_status = None

    detail = None

    print("\n[STATUS TRANSITIONS]")

    while True:

        elapsed = (
            time.perf_counter() - started
        )

        if elapsed > MAX_WAIT_SECONDS:

            raise TimeoutError(
                "Comment processing timed out."
            )

        _, detail = api_request(

            "GET",

            f"/api/comments/{comment_id}"
        )

        current_status = detail["status"]

        elapsed_ms = (

            time.perf_counter()

            - started

        ) * 1000

        if current_status != previous_status:

            timeline.append({

                "status": current_status,

                "elapsed_ms": round(
                    elapsed_ms,
                    3
                )
            })

            print(

                current_status,

                "|",

                round(elapsed_ms, 3),

                "ms"
            )

            previous_status = current_status

        if current_status in {

            "completed",

            "failed",

            "skipped"
        }:

            break

        time.sleep(
            POLL_INTERVAL_SECONDS
        )


    total_ms = (

        time.perf_counter()

        - started

    ) * 1000

    assert detail["status"] == "completed", (
        detail.get("error_message")
    )

    assert detail.get("reply")

    processing_ms = detail.get(
        "latency_ms"
    )

    assert processing_ms is not None

    assert processing_ms >= 0

    print("\n04. Background Processing: PASS")

    print(

        "Agent Processing Time:",

        round(processing_ms, 3),

        "ms"
    )

    print(

        "End-to-End Time:",

        round(total_ms, 3),

        "ms"
    )


    # ==============================================
    # Reply Verification
    # ==============================================

    reply = detail["reply"]

    protein_reference_found = (
        "1.09" in reply
    )

    potassium_reference_found = (
        "358" in reply
    )

    print("\n[GENERATED REPLY]")

    print(reply)

    print("\nProtein Reference Found:",

          protein_reference_found)

    print("Potassium Reference Found:",

          potassium_reference_found)


    # ==============================================
    # Duplicate Reception
    # ==============================================

    duplicate_started = time.perf_counter()

    duplicate_code, duplicate = api_request(

        "POST",

        "/webhook/comment",

        payload
    )

    duplicate_ms = (

        time.perf_counter()

        - duplicate_started

    ) * 1000

    assert duplicate_code == 202

    assert duplicate["duplicate"] is True

    assert duplicate["status"] == "completed"

    _, duplicated_detail = api_request(

        "GET",

        f"/api/comments/{comment_id}"
    )

    assert duplicated_detail["reply"] == reply

    assert duplicated_detail["completed_at"] == (
        detail["completed_at"]
    )

    assert duplicated_detail["latency_ms"] == (
        detail["latency_ms"]
    )

    print("\n05. Duplicate Prevention: PASS")

    print(

        "Duplicate Reception Latency:",

        round(duplicate_ms, 3),

        "ms"
    )


    # ==============================================
    # Async Timing Evaluation
    # ==============================================

    reception_faster_than_processing = (

        reception_ms < processing_ms
    )

    observed_processing = any(

        item["status"] == "processing"

        for item in timeline
    )

    print("\n[ASYNC TIMING EVALUATION]")

    print(

        "Reception Faster Than Processing:",

        reception_faster_than_processing
    )

    print(

        "Processing State Observed:",

        observed_processing
    )


    # ==============================================
    # Save Benchmark Result
    # ==============================================

    result = {

        "project": "FOOD DETECTIVE",

        "executed_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "comment_id": comment_id,

        "sample_count": 1,

        "http_status": status_code,

        "final_status": detail["status"],

        "reception_latency_ms": round(
            reception_ms,
            3
        ),

        "processing_latency_ms": round(
            processing_ms,
            3
        ),

        "end_to_end_latency_ms": round(
            total_ms,
            3
        ),

        "duplicate_latency_ms": round(
            duplicate_ms,
            3
        ),

        "reception_faster_than_processing":
            reception_faster_than_processing,

        "processing_state_observed":
            observed_processing,

        "status_timeline": timeline,

        "protein_reference_found":
            protein_reference_found,

        "potassium_reference_found":
            potassium_reference_found,

        "duplicate_detected": True,

        "reply_preserved": True,

        "reply": reply,

        "intent": detail.get("intent"),

        "execution_type": detail.get(
            "execution_type"
        ),

        "poll_interval_seconds":
            POLL_INTERVAL_SECONDS,

        "human_accuracy_review": "pending",

        "status": "PASS"
    }

    output_path = (

        RESULT_DIR

        / "async_webhook_benchmark.json"
    )

    output_path.write_text(

        json.dumps(

            result,

            ensure_ascii=False,

            indent=2
        ),

        encoding="utf-8"
    )

    print("\n" + "=" * 75)

    print("ASYNC WEBHOOK BENCHMARK SUMMARY")

    print("=" * 75)

    print("HTTP Status:", status_code)

    print("Final Status:", detail["status"])

    print(

        "Reception Latency:",

        round(reception_ms, 3),

        "ms"
    )

    print(

        "Agent Processing Time:",

        round(processing_ms, 3),

        "ms"
    )

    print(

        "End-to-End Time:",

        round(total_ms, 3),

        "ms"
    )

    print(

        "Duplicate Latency:",

        round(duplicate_ms, 3),

        "ms"
    )

    print("Duplicate Detected: True")

    print("Benchmark Samples: 1")

    print("Saved Report:", output_path)

    print("ASYNC WEBHOOK LIVE BENCHMARK: PASS")

    print("=" * 75)


if __name__ == "__main__":

    benchmark_async_webhook()
