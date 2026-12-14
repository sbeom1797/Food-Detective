import json
import re
import time
import hashlib
from collections import Counter
from threading import Lock
import numpy as np
from scipy.sparse import csr_matrix
from langchain_core.documents import Document
from backend.core.config import PROJECT_ROOT
from .settings import load_config, load_runtime_settings

TOP_K = 5
CANDIDATE_DEPTH = 40
_lock = Lock()
_ready = False

def load_jsonl_documents(path):

    with open(path, encoding="utf-8") as file:

        return [
            Document(
                page_content=record["page_content"],
                metadata=record["metadata"]
            )

            for line in file
            if line.strip()

            for record in [json.loads(line)]
        ]

def expand_query(query):

    query = str(query).strip()

    matched_terms = []

    sorted_mapping = sorted(
        QUERY_TRANSLATION_MAPPING.items(),
        key=lambda item: len(item[0]),
        reverse=True
    )

    for korean, english in sorted_mapping:

        if korean in query:

            matched_terms.extend(
                english.split()
            )

    unique_terms = list(
        dict.fromkeys(matched_terms)
    )

    expanded_query = " ".join(
        [query] + unique_terms
    )

    return expanded_query

def route_query(query):

    normalized = query.lower()

    matched_sources = []

    for source, keywords in (
        QUERY_ROUTING_RULES.items()
    ):

        if any(
            keyword in normalized
            for keyword in keywords
        ):

            matched_sources.append(source)

    # 명확한 단일 출처 질문만 필터링
    if len(matched_sources) == 1:

        return matched_sources[0]

    # 모호하거나 복합적인 질문은 전체 검색
    return None

def lexical_tokenize(text):

    text = str(text).lower()

    base_tokens = re.findall(

        r"[a-z0-9]+|[가-힣]+",

        text
    )

    tokens = []

    for token in base_tokens:

        tokens.append(token)

        # 한국어 조사 및 복합어 대응용 bigram
        if re.fullmatch(r"[가-힣]+", token):

            if len(token) >= 2:

                tokens.extend([

                    token[i:i + 2]

                    for i in range(len(token) - 1)
                ])

    return tokens

class LocalBM25:

    def __init__(self, corpus, k1=1.5, b=0.75):

        self.k1 = k1
        self.b = b

        self.n_documents = len(corpus)

        self.document_lengths = np.asarray(

            [len(tokens) for tokens in corpus],

            dtype=np.float32
        )

        self.average_length = (
            self.document_lengths.mean()
        )

        self.vocabulary = {}

        rows = []
        columns = []
        values = []

        for doc_index, tokens in enumerate(corpus):

            counts = Counter(tokens)

            for term, frequency in counts.items():

                if term not in self.vocabulary:

                    self.vocabulary[term] = len(
                        self.vocabulary
                    )

                rows.append(doc_index)

                columns.append(
                    self.vocabulary[term]
                )

                values.append(frequency)

        self.term_frequency = csr_matrix(

            (values, (rows, columns)),

            shape=(
                self.n_documents,
                len(self.vocabulary)
            ),

            dtype=np.float32
        ).tocsc()

        document_frequency = np.diff(
            self.term_frequency.indptr
        )

        self.idf = np.log1p(

            (
                self.n_documents

                - document_frequency

                + 0.5
            )

            / (document_frequency + 0.5)
        )

        self.length_normalization = (

            self.k1

            * (

                1 - self.b

                + self.b

                * self.document_lengths

                / self.average_length
            )
        )

    def get_scores(self, query_tokens):

        scores = np.zeros(

            self.n_documents,

            dtype=np.float64
        )

        for term in sorted(set(query_tokens)):

            term_index = self.vocabulary.get(term)

            if term_index is None:

                continue

            start = self.term_frequency.indptr[
                term_index
            ]

            end = self.term_frequency.indptr[
                term_index + 1
            ]

            doc_indices = self.term_frequency.indices[
                start:end
            ]

            frequencies = self.term_frequency.data[
                start:end
            ]

            term_scores = (

                self.idf[term_index]

                * frequencies

                * (self.k1 + 1)

                / (

                    frequencies

                    + self.length_normalization[
                        doc_indices
                    ]
                )
            )

            scores[doc_indices] += term_scores

        return scores

def sparse_search(query, k=5, source=None):

    query_tokens = lexical_tokenize(query)

    scores = bm25.get_scores(
        query_tokens
    )

    eligible = scores > 0

    if source is not None:

        eligible &= document_sources == source

    candidate_indices = np.flatnonzero(
        eligible
    )

    ranked_indices = candidate_indices[

        np.argsort(

            -scores[candidate_indices],

            kind="stable"
        )
    ][:k]

    return [

        (
            retrieval_documents[index],

            float(scores[index])
        )

        for index in ranked_indices
    ]

# Original evaluated function body, with initialization in public wrapper.
def _retrieve_evidence(question, top_k=TOP_K):

    question = str(question).strip()

    if not question:
        raise ValueError("질문이 비어 있습니다.")

    if not 1 <= top_k <= CANDIDATE_DEPTH:
        raise ValueError("Invalid top_k")

    started = time.perf_counter()

    expanded_query = expand_query(question)

    source = route_query(question)

    candidates = sparse_search(
        expanded_query,
        k=CANDIDATE_DEPTH,
        source=source
    )

    results = []
    seen_parents = set()

    for child, score in candidates:

        parent_id = child.metadata[
            "parent_document_id"
        ]

        if parent_id in seen_parents:
            continue

        seen_parents.add(parent_id)

        parent = parent_document_map[parent_id]

        results.append({
            "rank": len(results) + 1,
            "parent_document_id": parent_id,
            "matched_chunk_id":
                child.metadata["chunk_id"],
            "source": parent.metadata["source"],
            "bm25_score": float(score),
            "document": parent
        })

        if len(results) >= top_k:
            break

    return {
        "question": question,
        "expanded_query": expanded_query,
        "routed_source": source,
        "results": results,
        "retrieval_latency_ms": (
            time.perf_counter() - started
        ) * 1000
    }

def initialize_retrieval():
    global _ready, bm25, retrieval_documents, document_sources
    global parent_document_map, QUERY_TRANSLATION_MAPPING, QUERY_ROUTING_RULES
    with _lock:
        if _ready:
            return
        config = load_config()
        settings = load_runtime_settings()
        r = config['retrieval']
        if r['method'] != 'BM25 Expanded' or r['top_k'] != TOP_K or r['candidate_depth'] != CANDIDATE_DEPTH:
            raise ValueError('Unexpected retrieval configuration')
        k = config['knowledge']
        child_path = PROJECT_ROOT / k['knowledge_documents_path']
        if hashlib.sha256(child_path.read_bytes()).hexdigest() != k['knowledge_sha256']:
            raise ValueError('Knowledge SHA-256 mismatch')
        parents = load_jsonl_documents(PROJECT_ROOT / k['original_documents_path'])
        retrieval_documents = load_jsonl_documents(child_path)
        parent_document_map = {d.metadata['document_id']: d for d in parents}
        if len(parent_document_map) != len(parents) or len(parents) != k['parent_documents'] or len(retrieval_documents) != k['child_chunks']:
            raise ValueError('Knowledge count mismatch')
        if len({d.metadata['chunk_id'] for d in retrieval_documents}) != len(retrieval_documents):
            raise ValueError('Duplicate chunks')
        if not all(d.metadata['parent_document_id'] in parent_document_map for d in retrieval_documents):
            raise ValueError('Missing parent')
        QUERY_TRANSLATION_MAPPING = settings['query_translation_mapping']
        QUERY_ROUTING_RULES = settings['query_routing_rules']
        document_sources = np.asarray([d.metadata['source'] for d in retrieval_documents])
        # Restore the exact corpus preparation from notebook 13, cell 60.
        lexical_corpus = []
        for doc in retrieval_documents:
            metadata = doc.metadata
            fields = [
                metadata.get("food_name", ""),
                metadata.get("product_name", ""),
                metadata.get("title", ""),
                metadata.get("section", "")
            ]
            identity_text = " ".join(str(field) for field in fields if field)
            lexical_text = identity_text + "\n" + doc.page_content
            lexical_corpus.append(lexical_tokenize(lexical_text))
        if len(lexical_corpus) != len(retrieval_documents) or not all(lexical_corpus):
            raise ValueError("Invalid BM25 corpus")
        bm25 = LocalBM25(lexical_corpus, k1=r['bm25_k1'], b=r['bm25_b'])
        if len(bm25.vocabulary) != settings['bm25_vocabulary_size'] or bm25.term_frequency.nnz != settings['bm25_nnz']:
            raise ValueError('BM25 index mismatch')
        _ready = True

def retrieve_evidence(question, top_k=TOP_K):
    if not isinstance(question, str) or not question.strip() or len(question.strip()) > load_config()['context']['max_question_characters']:
        raise ValueError('Invalid question')
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= CANDIDATE_DEPTH:
        raise ValueError('Invalid top_k')
    initialize_retrieval()
    return _retrieve_evidence(question, top_k)
