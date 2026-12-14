import re
import copy
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.output_parsers import JsonOutputParser

class RAGResponse(BaseModel):

    status: Literal[
        "answered",
        "partial",
        "insufficient_evidence"
    ]

    answer: str = Field(
        min_length=1,
        description="질문에 대한 근거 기반 답변"
    )

    citations: list[str] = Field(
        description="답변에 사용한 출처 ID 목록"
    )

    limitations: list[str] = Field(
        description="답변의 한계 및 주의사항"
    )

def normalize_citation_id(value):

    value = str(value).strip().upper()

    if re.fullmatch(r"\[S\d+\]", value):
        value = value[1:-1]

    return value

def extract_inline_citations(answer):

    citation_ids = []

    citation_groups = re.findall(
        r"\[([^\[\]]+)\]",
        answer
    )

    for group in citation_groups:

        if re.fullmatch(
            r"\s*S\d+(?:\s*[,;]\s*S\d+)*\s*",
            group,
            flags=re.IGNORECASE
        ):

            citation_ids.extend(
                re.findall(
                    r"S\d+",
                    group.upper()
                )
            )

    return set(citation_ids)

def extract_gemini_text(raw_content):

    if isinstance(raw_content, str):

        return raw_content

    if isinstance(raw_content, list):

        text_parts = []

        for block in raw_content:

            if isinstance(block, str):

                text_parts.append(block)

            elif isinstance(block, dict):

                if (
                    block.get("type") == "text"
                    and isinstance(
                        block.get("text"), str
                    )
                ):

                    text_parts.append(
                        block["text"]
                    )

        if not text_parts:

            raise ValueError(
                "No text content found."
            )

        return "\n".join(text_parts)

    raise TypeError(
        f"Unsupported content type: "
        f"{type(raw_content).__name__}"
    )

output_parser = JsonOutputParser(pydantic_object=RAGResponse)

def parse_saved_gemini_response(raw_content):

    text = extract_gemini_text(
        raw_content
    )

    parsed = output_parser.invoke(text)

    return RAGResponse.model_validate(
        parsed
    )

def validate_rag_response_v3(
    raw_response,
    source_registry
):

    response = RAGResponse.model_validate(
        raw_response
    )

    available_ids = set(source_registry)

    declared_ids = list(dict.fromkeys(

        normalize_citation_id(value)

        for value in response.citations
    ))

    declared_set = set(declared_ids)

    inline_ids = extract_inline_citations(
        response.answer
    )

    errors = []

    malformed_ids = [

        value

        for value in declared_ids

        if not re.fullmatch(r"S\d+", value)
    ]

    unknown_ids = (
        declared_set | inline_ids
    ) - available_ids

    if malformed_ids:

        errors.append(
            f"Malformed citations: {malformed_ids}"
        )

    if unknown_ids:

        errors.append(
            f"Unknown citations: {sorted(unknown_ids)}"
        )

    if inline_ids and inline_ids != declared_set:

        errors.append(
            "Conflicting inline citations."
        )

    if (
        response.status in {"answered", "partial"}
        and not declared_ids
    ):

        errors.append(
            "Missing evidence citations."
        )

    if not response.answer.strip():

        errors.append("Empty answer.")

    normalized = response.model_dump()

    normalized["citations"] = declared_ids

    return {

        "response": normalized,

        "validation_passed": not errors,

        "validation_errors": errors,

        "unknown_citations": sorted(unknown_ids),

        "citation_count": len(declared_ids),

        "inline_citation_missing": bool(
            declared_ids and not inline_ids
        )
    }

def render_rag_response_v2(validated_result):

    if not validated_result["validation_passed"]:

        raise ValueError(
            "Cannot render unvalidated response."
        )

    response = copy.deepcopy(
        validated_result["response"]
    )

    answer = response["answer"].strip()

    citation_ids = response["citations"]

    if citation_ids:

        citation_footer = " ".join(

            f"[{source_id}]"

            for source_id in citation_ids
        )

        answer += (
            "\n\n참고 근거: "
            + citation_footer
        )

    response["answer"] = answer

    return response

def extract_token_usage(message):

    usage = getattr(
        message,
        "usage_metadata",
        None
    ) or {}

    return {
        "input_tokens": usage.get(
            "input_tokens"
        ),

        "output_tokens": usage.get(
            "output_tokens"
        ),

        "total_tokens": usage.get(
            "total_tokens"
        ),

        "usage_available": bool(usage)
    }
