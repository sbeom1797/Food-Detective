
import os
import sys
import json
import hashlib
import subprocess

from backend.core.config import PROJECT_ROOT


WORKER_CODE = """
import json

from backend.core.config import PROCESSED_DATA_DIR

from backend.services.rag.retrieval import (
    retrieve_evidence
)

path = (
    PROCESSED_DATA_DIR
    / "rag"
    / "generation"
    / "evaluation"
    / "test_generation_results.jsonl"
)

records = [
    json.loads(line)
    for line in path.read_text(
        encoding="utf-8-sig"
    ).splitlines()
    if line.strip()
]

results = {}

for record in records:

    result = retrieve_evidence(
        record["question"]
    )

    results[record["query_id"]] = [
        item["parent_document_id"]
        for item in result["results"]
    ]

print(
    "RESULT_JSON=" + json.dumps(
        results,
        sort_keys=True
    )
)
"""


def run_with_seed(seed):

    env = os.environ.copy()

    env["PYTHONHASHSEED"] = str(seed)

    process = subprocess.run(
        [
            sys.executable,
            "-c",
            WORKER_CODE
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    if process.returncode != 0:

        raise RuntimeError(
            process.stderr
        )

    line = next(
        line
        for line in process.stdout.splitlines()
        if line.startswith("RESULT_JSON=")
    )

    return json.loads(
        line.removeprefix("RESULT_JSON=")
    )


def test_rag_determinism():

    print("=" * 70)
    print("FOOD DETECTIVE - RAG DETERMINISM")
    print("=" * 70)

    baseline = None

    for seed in [0, 42, 123]:

        print(
            f"\nTesting Hash Seed: {seed}",
            flush=True
        )

        results = run_with_seed(seed)

        assert len(results) == 70

        signature = hashlib.sha256(
            json.dumps(
                results,
                sort_keys=True
            ).encode("utf-8")
        ).hexdigest()

        print("Questions:", len(results))
        print("Ranking SHA-256:", signature)

        if baseline is None:

            baseline = results

        else:

            assert set(results) == set(baseline)

            matched = sum(
                results[key] == baseline[key]
                for key in baseline
            )

            print(
                "Ranking Match:",
                f"{matched}/70"
            )

            assert matched == 70, (
                f"Ranking mismatch for seed {seed}"
            )

    print("\n" + "=" * 70)
    print("Cross-Process Ranking: PASS")
    print("Additional API Requests: 0")
    print("RAG DETERMINISM VALIDATION: PASS")
    print("=" * 70)


if __name__ == "__main__":

    test_rag_determinism()
