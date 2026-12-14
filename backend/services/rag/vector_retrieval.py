
import time
import json
import math

from functools import lru_cache
from threading import RLock

import numpy as np
import torch
import chromadb

from sentence_transformers import SentenceTransformer

from langchain_core.embeddings import Embeddings

from langchain_chroma import Chroma

from backend.core.config import PROJECT_ROOT

from backend.services.rag.settings import load_config

from backend.services.rag import retrieval


CONFIG_PATH = (
    PROJECT_ROOT
    / "models"
    / "rag"
    / "vector_retrieval_config.json"
)

_VECTOR_LOCK = RLock()


# ==================================================
# 1. Vector Retrieval Configuration
# ==================================================

@lru_cache(maxsize=1)
def load_vector_config():

    config = json.loads(
        CONFIG_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    if config["distance_metric"] != "cosine":

        raise ValueError(
            "Unexpected vector distance metric."
        )

    if config["embedding_dimension"] != 384:

        raise ValueError(
            "Unexpected embedding dimension."
        )

    if config["normalize_embeddings"] is not True:

        raise ValueError(
            "Embedding normalization is required."
        )

    if (
        config["knowledge_sha256"]
        != load_config()["knowledge"]["knowledge_sha256"]
    ):

        raise ValueError(
            "Vector knowledge SHA-256 mismatch."
        )

    return config


# ==================================================
# 2. Local E5 Embedding Model
# ==================================================

@lru_cache(maxsize=1)
def load_embedding_model():

    config = load_vector_config()

    model_path = (
        PROJECT_ROOT
        / config["local_model_path"]
    )

    if not (model_path / "modules.json").is_file():

        raise FileNotFoundError(
            "Local E5 model not found."
        )

    model = SentenceTransformer(

        str(model_path),

        device="cpu",

        local_files_only=True,

        trust_remote_code=False
    )

    model.float()

    model.eval()

    model.max_seq_length = (
        config["max_sequence_length"]
    )

    if (
        model.get_sentence_embedding_dimension()
        != config["embedding_dimension"]
    ):

        raise ValueError(
            "Embedding model dimension mismatch."
        )

    return model


# ==================================================
# 3. LangChain E5 Embeddings Adapter
# ==================================================

class LocalE5Embeddings(Embeddings):

    def __init__(
        self,
        model,
        batch_size=16
    ):

        self.model = model

        self.batch_size = batch_size

        self.config = load_vector_config()

    def embed_documents(self, texts):

        if not texts:
            return []

        prefixed_texts = [

            self.config["document_prefix"] + text

            for text in texts
        ]

        with _VECTOR_LOCK, torch.inference_mode():

            vectors = self.model.encode(

                prefixed_texts,

                batch_size=self.batch_size,

                normalize_embeddings=True,

                convert_to_numpy=True,

                show_progress_bar=False
            )

        return vectors.astype(
            np.float32
        ).tolist()

    def embed_query(self, text):

        prefixed_text = (
            self.config["query_prefix"] + text
        )

        with _VECTOR_LOCK, torch.inference_mode():

            vector = self.model.encode(

                prefixed_text,

                normalize_embeddings=True,

                convert_to_numpy=True,

                show_progress_bar=False
            )

        vector = np.asarray(
            vector,
            dtype=np.float32
        )

        if vector.shape != (
            self.config["embedding_dimension"],
        ):

            raise ValueError(
                "Invalid query embedding shape."
            )

        if not np.isfinite(vector).all():

            raise ValueError(
                "Non-finite embedding values."
            )

        if not np.isclose(

            np.linalg.norm(vector),

            1.0,

            atol=1e-4
        ):

            raise ValueError(
                "Query embedding normalization failed."
            )

        return vector.tolist()


# ==================================================
# 4. Existing Chroma Collection
# ==================================================

@lru_cache(maxsize=1)
def load_chroma_collection():

    config = load_vector_config()

    vectorstore_path = (
        PROJECT_ROOT
        / config["vectorstore_path"]
    )

    if not (
        vectorstore_path / "chroma.sqlite3"
    ).is_file():

        raise FileNotFoundError(
            "Existing Chroma database not found."
        )

    client = chromadb.PersistentClient(

        path=str(vectorstore_path),

        settings=chromadb.Settings(
            anonymized_telemetry=False
        )
    )

    collection = client.get_collection(

        name=config["collection_name"],

        embedding_function=None
    )

    metadata = collection.metadata or {}

    expected_metadata = {

        "embedding_model":
            config["embedding_model"],

        "embedding_dimension":
            config["embedding_dimension"],

        "model_signature":
            config["model_signature"],

        "knowledge_sha256":
            config["knowledge_sha256"]
    }

    for key, expected in expected_metadata.items():

        if metadata.get(key) != expected:

            raise ValueError(
                f"Chroma metadata mismatch: {key}"
            )

    actual_metric = (

        collection.configuration

        .get("hnsw", {})

        .get("space")
    )

    if actual_metric != config["distance_metric"]:

        raise ValueError(
            "Chroma distance metric mismatch."
        )

    expected_count = (
        load_config()["knowledge"]["child_chunks"]
    )

    if collection.count() != expected_count:

        raise ValueError(
            "Chroma document count mismatch."
        )

    return client, collection


# ==================================================
# 5. LangChain Chroma Connection
# ==================================================

@lru_cache(maxsize=1)
def load_vectorstore():

    with _VECTOR_LOCK:

        config = load_vector_config()

        client, collection = (
            load_chroma_collection()
        )

        embedding_model = (
            load_embedding_model()
        )

        local_embeddings = LocalE5Embeddings(

            model=embedding_model,

            batch_size=16
        )

        vectorstore = Chroma(

            client=client,

            collection_name=config["collection_name"],

            embedding_function=local_embeddings,

            create_collection_if_not_exists=False
        )

        return vectorstore


# ==================================================
# 6. Dense Vector Search
# ==================================================

def dense_search(
    query,
    k=5,
    source=None
):

    if not isinstance(query, str) or not query.strip():

        raise ValueError(
            "Invalid dense search query."
        )

    if (
        isinstance(k, bool)
        or not isinstance(k, int)
        or not 1 <= k <= 40
    ):

        raise ValueError(
            "Invalid dense search depth."
        )

    search_kwargs = {
        "k": k
    }

    if source is not None:

        search_kwargs["filter"] = {
            "source": source
        }

    with _VECTOR_LOCK:

        vectorstore = load_vectorstore()

        results = (
            vectorstore.similarity_search_with_score(

                query.strip(),

                **search_kwargs
            )
        )

    return [

        (
            doc,

            float(distance)
        )

        for doc, distance in results
    ]


# ==================================================
# 7. Dense Parent Document Retrieval
# ==================================================

def retrieve_vector_evidence(
    question,
    top_k=5
):

    max_question_length = (
        load_config()["context"]
        ["max_question_characters"]
    )

    if (

        not isinstance(question, str)

        or not question.strip()

        or len(question.strip()) > max_question_length
    ):

        raise ValueError(
            "Invalid question."
        )

    config = load_vector_config()

    candidate_depth = (
        config["candidate_depth"]
    )

    if (

        isinstance(top_k, bool)

        or not isinstance(top_k, int)

        or not 1 <= top_k <= candidate_depth
    ):

        raise ValueError(
            "Invalid top_k."
        )

    started = time.perf_counter()

    question = question.strip()

    # Reuse the verified parent document mapping.
    retrieval.initialize_retrieval()

    # Dense baseline: original query, no source filter.
    candidates = dense_search(

        question,

        k=candidate_depth,

        source=None
    )

    results = []

    seen_parents = set()

    for child, distance in candidates:

        if not math.isfinite(distance):

            raise ValueError(
                "Invalid vector distance."
            )

        parent_id = child.metadata[
            "parent_document_id"
        ]

        if parent_id in seen_parents:

            continue

        if parent_id not in retrieval.parent_document_map:

            raise ValueError(
                "Vector parent document not found."
            )

        parent = retrieval.parent_document_map[
            parent_id
        ]

        seen_parents.add(parent_id)

        results.append({

            "rank": len(results) + 1,

            "parent_document_id": parent_id,

            "matched_chunk_id":
                child.metadata["chunk_id"],

            "source":
                parent.metadata["source"],

            "vector_distance":
                float(distance),

            "vector_similarity":
                1.0 - float(distance),

            "document": parent
        })

        if len(results) >= top_k:

            break

    return {

        "question": question,

        "expanded_query": question,

        "routed_source": None,

        "retriever": "Dense Vector",

        "results": results,

        "retrieval_latency_ms": (

            time.perf_counter() - started

        ) * 1000
    }
