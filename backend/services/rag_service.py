
import time

from backend.core.config import GEMINI_MODEL

from backend.services.rag.retrieval import (
    retrieve_evidence
)

from backend.services.rag.context import (
    build_context
)

from backend.services.rag.generation import (
    get_generation_chain
)

from backend.services.rag.validators import (

    parse_saved_gemini_response,

    validate_rag_response_v3,

    render_rag_response_v2,

    extract_token_usage
)


# ==================================================
# 1. Retriever Selection
# ==================================================

def select_retrieval(
    question,
    retriever="bm25"
):

    if retriever == "bm25":

        return (
            retrieve_evidence(question),
            "BM25 Expanded"
        )

    if retriever == "dense":

        # Lazy import to keep BM25 independent
        # from vector-specific dependencies.

        from backend.services.rag.vector_retrieval import (
            retrieve_vector_evidence
        )

        return (
            retrieve_vector_evidence(question),
            "Dense Vector"
        )

    raise ValueError(
        "Unsupported retriever."
    )


# ==================================================
# 2. RAG Pipeline
# ==================================================

def run_rag(

    question,

    *,

    generator=None,

    retriever="bm25"
):

    started = time.perf_counter()

    retrieval, retriever_name = select_retrieval(

        question,

        retriever=retriever
    )

    ctx = build_context(retrieval)

    registry = ctx["source_registry"]

    result = dict(

        question=retrieval["question"],

        retriever=retriever_name,

        model=GEMINI_MODEL,

        retrieval_latency_ms=(
            retrieval["retrieval_latency_ms"]
        ),

        retrieved_documents=len(
            retrieval["results"]
        ),

        included_documents=ctx["included_documents"],

        omitted_documents=ctx["omitted_documents"],

        context_characters=ctx["context_characters"],

        generation_latency_ms=0.0,

        api_called=False,

        validation_passed=False,

        error_type=None,

        sources=[],

        citations=[],

        limitations=[],

        input_tokens=None,

        output_tokens=None,

        total_tokens=None,

        usage_available=False
    )

    if not registry:

        result.update(

            status="insufficient_evidence",

            answer=(
                "현재 자료에서 활용 가능한 "
                "근거를 찾지 못했습니다."
            ),

            limitations=["검색 근거 부족"],

            validation_passed=True
        )

    else:

        generation_started = time.perf_counter()

        try:

            chain = (

                generator

                if generator is not None

                else get_generation_chain()
            )

            result["api_called"] = (
                generator is None
            )

            message = chain.invoke({

                "question":
                    retrieval["question"],

                "context":
                    ctx["context"],

                "included_documents":
                    ctx["included_documents"],

                "omitted_documents":
                    ctx["omitted_documents"]
            })

            result.update(
                extract_token_usage(message)
            )

            parsed = parse_saved_gemini_response(
                message.content
            )

            checked = validate_rag_response_v3(

                parsed,

                registry
            )

            if checked["validation_passed"]:

                result.update(
                    render_rag_response_v2(checked)
                )

                result["validation_passed"] = True

                result["sources"] = [

                    {

                        key: value

                        for key, value
                        in registry[source_id].items()

                        if key != "content"
                    }

                    for source_id in result["citations"]
                ]

            else:

                result.update(

                    status="validation_error",

                    answer=(
                        "생성된 답변의 출처를 "
                        "검증하지 못했습니다."
                    ),

                    limitations=checked[
                        "validation_errors"
                    ]
                )

        except Exception as error:

            result.update(

                status="generation_error",

                answer=(
                    "답변 생성 과정에서 "
                    "오류가 발생했습니다."
                ),

                limitations=[
                    "API 또는 응답 형식 오류"
                ],

                error_type=type(error).__name__
            )

        finally:

            result["generation_latency_ms"] = (

                time.perf_counter()

                - generation_started

            ) * 1000

    result["total_latency_ms"] = (

        time.perf_counter() - started

    ) * 1000

    return result


# Intent Router-compatible alias.
rag_search = run_rag
