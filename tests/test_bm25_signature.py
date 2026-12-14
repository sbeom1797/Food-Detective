
import hashlib
import json
import time

print("[1/6] Python Script Started", flush=True)

import numpy as np

print("[2/6] NumPy Import: PASS", flush=True)

from backend.core.config import PROJECT_ROOT
from backend.services.rag import retrieval

print("[3/6] Backend Import: PASS", flush=True)


def calculate_array_signature(array):

    array = np.ascontiguousarray(array)

    return hashlib.sha256(
        array.tobytes()
    ).hexdigest()


def calculate_bm25_signature(model):

    matrix = model.term_frequency

    return {
        "k1": float(model.k1),

        "b": float(model.b),

        "average_length": float(
            model.average_length
        ),

        "document_lengths":
            calculate_array_signature(
                model.document_lengths
            ),

        "vocabulary": hashlib.sha256(
            json.dumps(
                model.vocabulary,
                sort_keys=True
            ).encode("utf-8")
        ).hexdigest(),

        "matrix_data":
            calculate_array_signature(
                matrix.data
            ),

        "matrix_indices":
            calculate_array_signature(
                matrix.indices
            ),

        "matrix_indptr":
            calculate_array_signature(
                matrix.indptr
            ),

        "idf":
            calculate_array_signature(
                model.idf
            ),

        "length_normalization":
            calculate_array_signature(
                model.length_normalization
            )
    }


def test_bm25_signature():

    started = time.perf_counter()

    print("=" * 70)
    print("BM25 INTERNAL SIGNATURE COMPARISON")
    print("=" * 70)

    signature_path = (
        PROJECT_ROOT
        / "models"
        / "rag"
        / "notebook_bm25_signature.json"
    )

    print("Signature Path:", signature_path)

    if not signature_path.is_file():

        raise FileNotFoundError(
            f"Cell 101 output not found: {signature_path}"
        )

    expected = json.loads(
        signature_path.read_text(
            encoding="utf-8-sig"
        )
    )

    print(
        "[4/6] Notebook Signature Loaded: PASS",
        flush=True
    )

    print(
        "[5/6] Initializing BM25 Index...",
        flush=True
    )

    init_started = time.perf_counter()

    retrieval.initialize_retrieval()

    print(
        "BM25 Initialization: PASS",
        flush=True
    )

    print(
        "Initialization Time:",
        round(time.perf_counter() - init_started, 3),
        "seconds"
    )

    print(
        "[6/6] Calculating BM25 Signatures...",
        flush=True
    )

    actual = calculate_bm25_signature(
        retrieval.bm25
    )

    mismatches = []

    print("\n" + "=" * 70)
    print("SIGNATURE COMPARISON RESULTS")
    print("=" * 70)

    for key in expected:

        matched = (
            key in actual
            and expected[key] == actual[key]
        )

        print(
            f"{key:30}",
            "PASS" if matched else "FAIL",
            flush=True
        )

        if not matched:

            mismatches.append(key)

            print("  Notebook:", expected[key])
            print("  Backend: ", actual.get(key))

    print("=" * 70)

    print("Total Checks:", len(expected))

    print(
        "Passed Checks:",
        len(expected) - len(mismatches)
    )

    print("Failed Checks:", len(mismatches))

    print("Mismatch Fields:", mismatches)

    print(
        "Total Execution Time:",
        round(time.perf_counter() - started, 3),
        "seconds"
    )

    if mismatches:

        print("BM25 SIGNATURE COMPARISON: MISMATCH")

    else:

        print("BM25 SIGNATURE COMPARISON: PASS")

    print("=" * 70)


if __name__ == "__main__":

    test_bm25_signature()
