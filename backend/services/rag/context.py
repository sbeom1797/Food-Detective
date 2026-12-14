from .settings import load_config

def build_context(retrieval_result):

    MAX_CONTEXT_CHARACTERS = load_config()["context"]["max_context_characters"]
    context_blocks = []

    source_registry = {}

    used_characters = 0

    omitted_documents = 0

    for item in retrieval_result["results"]:

        doc = item["document"]

        source_id = f"S{len(source_registry) + 1}"

        block = (
            f"[{source_id}]\n"
            f"출처: {item['source']}\n"
            f"문서 ID: {item['parent_document_id']}\n"
            f"내용:\n{doc.page_content}"
        )

        required_length = len(block) + 2

        if (
            used_characters + required_length
            > MAX_CONTEXT_CHARACTERS
        ):

            omitted_documents += 1
            continue

        context_blocks.append(block)

        used_characters += required_length

        source_registry[source_id] = {
            "source_id": source_id,

            "source": item["source"],

            "parent_document_id":
                item["parent_document_id"],

            "matched_chunk_id":
                item["matched_chunk_id"],

            "food_name":
                doc.metadata.get("food_name", ""),

            "product_name":
                doc.metadata.get("product_name", ""),

            "knowledge_name":
                doc.metadata.get("knowledge_name", ""),

            "section":
                doc.metadata.get("section", ""),

        **{
          key: item[key]

          for key in (
              "bm25_score",
              "vector_distance",
              "vector_similarity"
    )

          if key in item
},

            "content":
                doc.page_content
        }

    return {
        "context": "\n\n".join(context_blocks),

        "source_registry": source_registry,

        "context_characters":
            used_characters,

        "included_documents":
            len(source_registry),

        "omitted_documents":
            omitted_documents
    }
