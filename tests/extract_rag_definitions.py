
import ast
import json

from pathlib import Path

from backend.core.config import PROJECT_ROOT


NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "rag"
    / "service_migration"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


NOTEBOOK_NAMES = [
    "13_local_embedding_rag.ipynb",
    "14_rag_evaluation.ipynb",
    "15_gemini_rag_chain.ipynb"
]


TARGET_DEFINITIONS = {
    "LocalE5Embeddings",
    "LocalBM25",
    "expand_query",
    "route_query",
    "lexical_tokenize",
    "sparse_search",
    "dense_search",
    "reciprocal_rank_fusion",
    "retrieve_parent_documents",
    "retrieve_evidence",
    "build_context",
    "RAGResponse",
    "normalize_citation_id",
    "extract_inline_citations",
    "extract_gemini_text",
    "parse_saved_gemini_response",
    "validate_rag_response_v3",
    "render_rag_response_v2",
    "extract_token_usage",
    "run_rag",
    "run_rag_evaluation"
}


def extract_notebook_definitions(path):

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        notebook = json.load(file)

    definitions = {}

    skipped_cells = []

    for cell_index, cell in enumerate(
        notebook["cells"]
    ):

        if cell["cell_type"] != "code":
            continue

        source = cell.get("source", "")

        if isinstance(source, list):
            source = "".join(source)

        if not source.strip():
            continue

        try:

            tree = ast.parse(source)

        except SyntaxError:

            skipped_cells.append(cell_index)
            continue

        for node in tree.body:

            if not isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef
                )
            ):
                continue

            code = ast.get_source_segment(
                source,
                node
            )

            if node.decorator_list:

                first_line = min(
                    decorator.lineno

                    for decorator
                    in node.decorator_list
                )

                code = "\n".join(
                    source.splitlines()[
                        first_line - 1:
                        node.end_lineno
                    ]
                )

            definitions[node.name] = {
                "name": node.name,
                "type": type(node).__name__,
                "notebook": path.name,
                "cell_index": cell_index,
                "source": code
            }

    return definitions, skipped_cells


def main():

    print("=" * 70)
    print("FOOD DETECTIVE - RAG SERVICE MIGRATION")
    print("=" * 70)

    all_definitions = {}

    for notebook_name in NOTEBOOK_NAMES:

        path = NOTEBOOK_DIR / notebook_name

        assert path.is_file(), (
            f"Notebook not found: {path}"
        )

        definitions, skipped = (
            extract_notebook_definitions(path)
        )

        print("\nNotebook:", notebook_name)

        print(
            "Definitions:",
            len(definitions)
        )

        print(
            "Skipped Cells:",
            skipped
        )

        all_definitions.update(definitions)

    selected = {}

    missing = []

    print("\n" + "=" * 70)
    print("TARGET DEFINITIONS")
    print("=" * 70)

    for name in sorted(TARGET_DEFINITIONS):

        if name not in all_definitions:

            print(f"{name:35} MISSING")

            missing.append(name)

            continue

        selected[name] = all_definitions[name]

        print(f"{name:35} FOUND")

    all_output_path = (
        OUTPUT_DIR
        / "all_rag_definitions.json"
    )

    all_output_path.write_text(
        json.dumps(
            all_definitions,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    selected_output_path = (
        OUTPUT_DIR
        / "selected_rag_definitions.txt"
    )

    blocks = []

    for name, record in selected.items():

        blocks.append(
            "# " + "=" * 65
        )

        blocks.append(
            f"# Definition: {name}"
        )

        blocks.append(
            f"# Notebook: {record['notebook']}"
        )

        blocks.append(
            f"# Cell Index: {record['cell_index']}"
        )

        blocks.append(
            "# " + "=" * 65
        )

        blocks.append(record["source"])

        blocks.append("")

    selected_output_path.write_text(
        "\n".join(blocks),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print(
        "Total Definitions:",
        len(all_definitions)
    )

    print(
        "Target Definitions:",
        len(TARGET_DEFINITIONS)
    )

    print(
        "Extracted Definitions:",
        len(selected)
    )

    print(
        "Missing Definitions:",
        len(missing)
    )

    print("Missing Names:", missing)

    print("\nSaved:", all_output_path)

    print("Saved:", selected_output_path)

    print("RAG Definition Extraction: COMPLETED")

    print("=" * 70)


if __name__ == "__main__":

    main()
