
import json
import math

import numpy as np

from unittest.mock import patch, Mock

from langchain_core.messages import AIMessage

from fastapi.testclient import TestClient

from backend.main import app

from backend.services.rag.vector_retrieval import (

    load_vector_config,

    load_embedding_model,

    LocalE5Embeddings,

    load_chroma_collection,

    dense_search,

    retrieve_vector_evidence
)

from backend.services.rag.retrieval import (
    retrieve_evidence
)

from backend.services.rag.context import (
    build_context
)

from backend.services.rag_service import (
    run_rag
)


def test_vector_retrieval():

    print("=" * 75)

    print(
        "FOOD DETECTIVE - "
        "VECTOR RETRIEVAL INTEGRATION"
    )

    print("=" * 75)

    config = load_vector_config()

    assert config["embedding_dimension"] == 384

    assert config["distance_metric"] == "cosine"

    print("Vector Configuration: PASS")


    # ==========================================
    # 1. Existing Chroma Collection
    # ==========================================

    client, collection = (
        load_chroma_collection()
    )

    assert collection.count() == 22006

    assert collection.name == (
        "food_knowledge_e5_v1"
    )

    print("Collection:", collection.name)

    print("Stored Vectors:", collection.count())

    print("Chroma Collection Integrity: PASS")


    # ==========================================
    # 2. Stored Vector Dimension
    # ==========================================

    sample = collection.get(

        limit=3,

        include=["embeddings"]
    )

    stored_vectors = np.asarray(

        sample["embeddings"],

        dtype=np.float32
    )

    assert stored_vectors.shape == (3, 384)

    assert np.isfinite(stored_vectors).all()

    assert np.allclose(

        np.linalg.norm(
            stored_vectors,
            axis=1
        ),

        1.0,

        atol=1e-4
    )

    print("Stored Vector Validation: PASS")


    # ==========================================
    # 3. Local E5 Query Embedding
    # ==========================================

    model = load_embedding_model()

    embeddings = LocalE5Embeddings(
        model
    )

    vector = np.asarray(

        embeddings.embed_query(
            "바나나의 칼륨 함량은?"
        )
    )

    assert vector.shape == (384,)

    assert np.isfinite(vector).all()

    assert np.isclose(

        np.linalg.norm(vector),

        1.0,

        atol=1e-4
    )

    print("Local E5 Query Embedding: PASS")


    # ==========================================
    # 4. Dense Search
    # ==========================================

    hits = dense_search(

        "바나나의 칼륨 함량은?",

        k=10
    )

    assert len(hits) == 10

    for doc, distance in hits:

        assert "chunk_id" in doc.metadata

        assert (
            "parent_document_id"
            in doc.metadata
        )

        assert math.isfinite(distance)

        assert -1e-5 <= distance <= 2.00001

    distances = [

        distance

        for _, distance in hits
    ]

    assert all(

        left <= right + 1e-6

        for left, right in zip(
            distances,
            distances[1:]
        )
    )

    print("Dense Search: PASS")


    # ==========================================
    # 5. Parent Document Retrieval
    # ==========================================

    questions = [

        "생바나나 100g의 칼륨 함량은?",

        "청양 구기자의 회수 사유는?",

        "ResNet-18 모델의 테스트 정확도는?",

        "YOLOv8n에서 지원하는 음식 클래스는?"
    ]

    for question in questions:

        result = retrieve_vector_evidence(
            question
        )

        records = result["results"]

        assert 1 <= len(records) <= 5

        parent_ids = [

            item["parent_document_id"]

            for item in records
        ]

        assert len(parent_ids) == len(
            set(parent_ids)
        )

        assert [
            item["rank"]
            for item in records
        ] == list(
            range(1, len(records) + 1)
        )

        for item in records:

            assert "vector_similarity" in item

            assert "vector_distance" in item

            assert "bm25_score" not in item

            assert item["document"].page_content

        print("\nQuestion:", question)

        print("Parent Documents:", len(records))

        for item in records:

            print(

                item["rank"],

                item["source"],

                item["parent_document_id"],

                round(
                    item["vector_similarity"],
                    4
                )
            )

    print("\nDense Parent Retrieval: PASS")


    # ==========================================
    # 6. Shared Context Builder
    # ==========================================

    dense_result = retrieve_vector_evidence(

        questions[0]
    )

    dense_context = build_context(
        dense_result
    )

    dense_registry = (
        dense_context["source_registry"]
    )

    assert dense_registry

    for item in dense_registry.values():

        assert "vector_distance" in item

        assert "vector_similarity" in item

        assert "bm25_score" not in item

    bm25_result = retrieve_evidence(

        questions[0]
    )

    bm25_context = build_context(
        bm25_result
    )

    assert bm25_context["source_registry"]

    for item in (
        bm25_context["source_registry"].values()
    ):

        assert "bm25_score" in item

        assert "vector_distance" not in item

    print("Shared Context Builder: PASS")


    # ==========================================
    # 7. Mock RAG Generation
    # ==========================================

    generator = Mock()

    generator.invoke.return_value = AIMessage(

        content=json.dumps({

            "status": "answered",

            "answer": "구조 검증용 테스트 답변입니다. [S1]",

            "citations": ["S1"],

            "limitations": []
        }, ensure_ascii=False)
    )

    result = run_rag(

        questions[0],

        retriever="dense",

        generator=generator
    )

    assert result["status"] == "answered", result

    assert result["retriever"] == "Dense Vector"

    assert result["validation_passed"] is True

    assert result["api_called"] is False

    assert result["citations"] == ["S1"]

    assert result["sources"]

    assert "vector_similarity" in (
        result["sources"][0]
    )

    assert generator.invoke.call_count == 1

    print("Dense RAG Pipeline: PASS")


    # ==========================================
    # 8. FastAPI Retriever Selection
    # ==========================================

    with TestClient(app) as client:

        with patch(

            "backend.routers.rag.run_rag",

            return_value=result

        ) as mocked:

            response = client.post(

                "/api/v1/rag/query",

                json={

                    "question": questions[0],

                    "retriever": "dense"
                }
            )

            assert response.status_code == 200

            assert (
                response.json()["retriever"]
                == "Dense Vector"
            )

            mocked.assert_called_once_with(

                questions[0],

                retriever="dense"
            )

        with patch(

            "backend.routers.rag.run_rag",

            return_value={

                "status": "answered",

                "retriever": "BM25 Expanded"
            }

        ) as mocked:

            response = client.post(

                "/api/v1/rag/query",

                json={
                    "question": questions[0]
                }
            )

            assert response.status_code == 200

            mocked.assert_called_once_with(
                questions[0]
            )

        response = client.post(

            "/api/v1/rag/query",

            json={

                "question": questions[0],

                "retriever": "invalid"
            }
        )

        assert response.status_code == 422

        print("Invalid Retriever Rejection: PASS")

        response = client.get(
            "/openapi.json"
        )

        assert len(
            response.json()["paths"]
        ) == 21

    print("FastAPI Retriever Selection: PASS")


    # ==========================================
    # 9. Final Summary
    # ==========================================

    print("\n" + "=" * 75)

    print("Embedding Dimension: 384")

    print("Existing Vectors: 22006")

    print("Default Retriever: BM25 Expanded")

    print("Optional Retriever: Dense Vector")

    print("Additional Gemini API Requests: 0")

    print(
        "\nVECTOR RETRIEVAL INTEGRATION: PASS"
    )

    print("=" * 75)


if __name__ == "__main__":

    test_vector_retrieval()
