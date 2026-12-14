from backend.services.rag import retrieval

from backend.services.rag.settings import (
    load_config
)


def main():

    retrieval.initialize_retrieval()

    config = load_config()

    bm25 = retrieval.bm25

    print("=" * 70)
    print("BACKEND BM25 CONFIGURATION")
    print("=" * 70)

    print(
        "Configured K1:",
        config["retrieval"]["bm25_k1"]
    )

    print(
        "Configured B:",
        config["retrieval"]["bm25_b"]
    )

    print("Actual BM25 K1:", bm25.k1)
    print("Actual BM25 B:", bm25.b)

    print("Number of Documents:", bm25.n_documents)

    print(
        "Average Document Length:",
        bm25.average_length
    )

    print(
        "Document Length Mean:",
        bm25.document_lengths.mean()
    )

    print(
        "Document Length Min:",
        bm25.document_lengths.min()
    )

    print(
        "Document Length Max:",
        bm25.document_lengths.max()
    )

    print(
        "Vocabulary Size:",
        len(bm25.vocabulary)
    )

    print(
        "Matrix Shape:",
        bm25.term_frequency.shape
    )

    print(
        "Matrix NNZ:",
        bm25.term_frequency.nnz
    )

    print(
        "Matrix Sum:",
        bm25.term_frequency.sum()
    )

    print("IDF Mean:", bm25.idf.mean())
    print("IDF Min:", bm25.idf.min())
    print("IDF Max:", bm25.idf.max())

    print(
        "Length Normalization Mean:",
        bm25.length_normalization.mean()
    )

    print("=" * 70)


if __name__ == "__main__":

    main()