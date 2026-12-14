
import json
import os
import sys

import numpy as np
import pandas as pd

from backend.core.config import (
    PROCESSED_DATA_DIR
)

from backend.services.rag import retrieval
from backend.services.rag.context import build_context


def debug_rag_ranking():

    print("=" * 70)
    print("FOOD DETECTIVE - RAG RANKING DIAGNOSTICS")
    print("=" * 70)

    evaluation_dir = (
        PROCESSED_DATA_DIR
        / "rag"
        / "generation"
        / "evaluation"
    )

    result_path = (
        evaluation_dir
        / "test_generation_results.jsonl"
    )

    records = [
        json.loads(line)
        for line in result_path.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]

    assert len(records) == 70

    # 1. BM25 인덱스 초기화
    retrieval.initialize_retrieval()

    print("\n[RUNTIME ENVIRONMENT]")

    print("Python Version:", sys.version)

    print("NumPy Version:", np.__version__)

    print(
        "PYTHONHASHSEED:",
        os.getenv("PYTHONHASHSEED")
    )

    print(
        "BM25 Vocabulary:",
        len(retrieval.bm25.vocabulary)
    )

    print(
        "BM25 NNZ:",
        retrieval.bm25.term_frequency.nnz
    )

    print(
        "Child Documents:",
        len(retrieval.retrieval_documents)
    )

    print(
        "Parent Documents:",
        len(retrieval.parent_document_map)
    )

    # 2. 전체 70개 검색 결과 비교
    comparison_records = []

    for record in records:

        result = retrieval.retrieve_evidence(
            record["question"]
        )

        actual_ids = [
            item["parent_document_id"]
            for item in result["results"]
        ]

        expected_ids = record[
            "retrieved_parent_ids"
        ]

        actual_set = set(actual_ids)

        expected_set = set(expected_ids)

        exact_match = (
            actual_ids == expected_ids
        )

        same_document_set = (
            actual_set == expected_set
        )

        union = actual_set | expected_set

        jaccard = (
            len(actual_set & expected_set)
            / len(union)
            if union else 1.0
        )

        if exact_match:

            mismatch_type = "exact_match"

        elif same_document_set:

            mismatch_type = "order_only"

        else:

            mismatch_type = "document_difference"

        comparison_records.append({

            "query_id": record["query_id"],

            "category": record["category"],

            "question": record["question"],

            "exact_match": exact_match,

            "same_document_set":
                same_document_set,

            "jaccard_similarity": jaccard,

            "mismatch_type": mismatch_type,

            "expected_ids": expected_ids,

            "actual_ids": actual_ids
        })

        if not exact_match:

            print("\n" + "-" * 70)

            print("Query ID:", record["query_id"])

            print("Question:", record["question"])

            print("Mismatch Type:", mismatch_type)

            print(
                "Expected IDs:",
                expected_ids
            )

            print(
                "Actual IDs:",
                actual_ids
            )

            print(
                "Same Document Set:",
                same_document_set
            )

            print(
                "Jaccard Similarity:",
                round(jaccard, 6)
            )

    comparison_df = pd.DataFrame(
        comparison_records
    )

    # 3. 전체 불일치 유형 집계
    print("\n" + "=" * 70)

    print("RANKING COMPARISON SUMMARY")

    print("=" * 70)

    print("Total Questions:", len(comparison_df))

    print(
        "Exact Ranking Matches:",
        comparison_df["exact_match"].sum()
    )

    print(
        "Same Document Sets:",
        comparison_df["same_document_set"].sum()
    )

    print(
        "Order-only Mismatches:",
        comparison_df["mismatch_type"]
        .eq("order_only")
        .sum()
    )

    print(
        "Document Differences:",
        comparison_df["mismatch_type"]
        .eq("document_difference")
        .sum()
    )

    print(
        "Mean Jaccard Similarity:",
        round(
            comparison_df[
                "jaccard_similarity"
            ].mean(),
            6
        )
    )

    print("\nMismatch Distribution:")

    print(
        comparison_df[
            "mismatch_type"
        ].value_counts()
    )

    # 4. Q007 상세 진단
    target = next(
        record
        for record in records
        if record["query_id"] == "Q007"
    )

    question = target["question"]

    result = retrieval.retrieve_evidence(
        question
    )

    print("\n" + "=" * 70)

    print("Q007 DETAILED ANALYSIS")

    print("=" * 70)

    print("Question:", question)

    print(
        "Expanded Query:",
        result["expanded_query"]
    )

    print(
        "Routed Source:",
        result["routed_source"]
    )

    print("\n[ORIGINAL NOTEBOOK RANKING]")

    original_ids = target[
        "retrieved_parent_ids"
    ]

    original_scores = {}

    for source in target[
        "source_registry"
    ].values():

        original_scores[
            source["parent_document_id"]
        ] = source.get("bm25_score")

    for rank, parent_id in enumerate(
        original_ids,
        start=1
    ):

        document = retrieval.parent_document_map[
            parent_id
        ]

        print({

            "rank": rank,

            "parent_id": parent_id,

            "food_name": document.metadata.get(
                "food_name", ""
            ),

            "score": original_scores.get(
                parent_id
            )
        })

    print("\n[BACKEND SERVICE RANKING]")

    for item in result["results"]:

        print({

            "rank": item["rank"],

            "parent_id":
                item["parent_document_id"],

            "food_name":
                item["document"].metadata.get(
                    "food_name", ""
                ),

            "score": item["bm25_score"],

            "score_difference": (

                item["bm25_score"]
                - original_scores[
                    item["parent_document_id"]
                ]

                if original_scores.get(
                    item["parent_document_id"]
                ) is not None

                else None
            )
        })

    # 5. BM25 후보 문서 상세 비교
    print("\n[TOP 15 BM25 CHUNK CANDIDATES]")

    candidates = retrieval.sparse_search(

        result["expanded_query"],

        k=40,

        source=result["routed_source"]
    )

    for rank, (document, score) in enumerate(
        candidates[:15],
        start=1
    ):

        print({

            "rank": rank,

            "chunk_id":
                document.metadata["chunk_id"],

            "parent_id":
                document.metadata[
                    "parent_document_id"
                ],

            "food_name":
                document.metadata.get(
                    "food_name", ""
                ),

            "score":
                f"{score:.15f}"
        })

    # 6. 진단 결과 저장
    output_dir = (
        PROCESSED_DATA_DIR
        / "rag"
        / "service_migration"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir
        / "ranking_diagnostics.csv"
    )

    comparison_df.to_csv(

        output_path,

        index=False,

        encoding="utf-8-sig"
    )

    print("\nSaved:", output_path)

    print("Additional API Requests: 0")

    print("=" * 70)

    print("RAG RANKING DIAGNOSTICS: COMPLETED")

    print("=" * 70)


if __name__ == "__main__":

    debug_rag_ranking()
