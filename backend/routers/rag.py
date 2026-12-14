
from fastapi import (
    APIRouter,
    HTTPException
)

from backend.schemas.agent import (
    RAGQueryRequest
)

from backend.services.rag_service import (
    run_rag
)


router = APIRouter(

    prefix="/api/v1/rag",

    tags=["Knowledge RAG"]
)


@router.post("/query")
def rag_query(
    request: RAGQueryRequest
):

    try:

        if request.retriever == "bm25":

            # Preserve the existing default API call.
            result = run_rag(
                request.question
            )

        else:

            result = run_rag(

                request.question,

                retriever=request.retriever
            )

    except FileNotFoundError as error:

        raise HTTPException(

            status_code=503,

            detail=(
                "Required retrieval artifacts "
                "are unavailable."
            )

        ) from error

    except ImportError as error:

        raise HTTPException(

            status_code=503,

            detail=(
                "Retrieval dependencies "
                "are unavailable."
            )

        ) from error

    except ValueError as error:

        raise HTTPException(

            status_code=503,

            detail=(
                "Retrieval configuration or "
                "integrity validation failed."
            )

        ) from error

    except TypeError as error:

        raise HTTPException(

            status_code=422,

            detail="Invalid RAG input."

        ) from error

    except Exception as error:

        raise HTTPException(

            status_code=503,

            detail="Retrieval service unavailable."

        ) from error

    if result.get("status") in {

        "error",

        "generation_error",

        "validation_error"
    }:

        raise HTTPException(

            status_code=502,

            detail={

                "status": result.get("status"),

                "message": (
                    "RAG generation or "
                    "validation failed."
                )
            }
        )

    return result
