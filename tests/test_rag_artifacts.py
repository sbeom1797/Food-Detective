
import json
import hashlib

from backend.core.config import (
    PROJECT_ROOT,
    RAG_CONFIG_PATH,
    RAG_METADATA_PATH,
    RAG_MANIFEST_PATH,
    RAG_PROMPT_PATH
)


def load_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def test_rag_artifacts():

    print("=" * 70)
    print("FOOD DETECTIVE - RAG ARTIFACT VALIDATION")
    print("=" * 70)

    config = load_json(RAG_CONFIG_PATH)

    metadata = load_json(RAG_METADATA_PATH)

    manifest = load_json(RAG_MANIFEST_PATH)

    print("\n[DEPLOYMENT CONFIGURATION]")

    print(
        json.dumps(
            config,
            ensure_ascii=False,
            indent=4
        )
    )

    assert config["retrieval"]["method"] == (
        "BM25 Expanded"
    )

    assert config["retrieval"]["top_k"] == 5

    assert config["retrieval"]["candidate_depth"] == 40

    assert config["knowledge"]["parent_documents"] == 7153

    assert config["knowledge"]["child_chunks"] == 22006

    assert config["response"]["validator"] == (
        "citation_validator_v3"
    )

    print("\nDeployment Configuration: PASS")

    print("\n[ARTIFACT INTEGRITY]")

    for relative_path, expected in manifest.items():

        path = PROJECT_ROOT / relative_path

        assert path.is_file(), (
            f"Missing artifact: {relative_path}"
        )

        actual_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        assert actual_hash == expected["sha256"], (
            f"SHA-256 mismatch: {relative_path}"
        )

        assert path.stat().st_size == (
            expected["size_bytes"]
        )

        print(f"{path.name}: PASS")

    print("\nArtifact Integrity: PASS")

    prompt = RAG_PROMPT_PATH.read_text(
        encoding="utf-8-sig"
    )

    assert prompt.strip()

    print("Prompt Characters:", len(prompt))

    print("Prompt Loading: PASS")

    print("\n[EVALUATION STATUS]")

    print(
        "Evaluation Mode:",
        metadata["evaluation_mode"]
    )

    print(
        "Automatic Evaluation:",
        metadata["automatic_evaluation_completed"]
    )

    print(
        "Independent V3 Evaluation:",
        metadata[
            "independent_live_validation_v3_completed"
        ]
    )

    print("=" * 70)

    print("RAG ARTIFACT VALIDATION: PASS")

    print("=" * 70)


if __name__ == "__main__":

    test_rag_artifacts()
