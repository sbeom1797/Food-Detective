import json

from backend.core.config import (
    RAW_DATA_DIR,
    RESNET18_METADATA_PATH
)

from backend.services.classification_service import (
    load_class_names,
    CLASS_NAMES_PATH
)


def debug_class_mapping():

    image_dir = (
        RAW_DATA_DIR / "food-101" / "images"
    )

    class_names = load_class_names()

    folder_classes = sorted([
        path.name
        for path in image_dir.iterdir()
        if path.is_dir()
    ])

    print("=" * 70)
    print("CLASS MAPPING DIAGNOSTICS")
    print("=" * 70)

    print("Model Class Count:", len(class_names))
    print("Folder Class Count:", len(folder_classes))

    print("\n[CLASS MAPPING SOURCE]")

    print(
        "Class Names File Exists:",
        CLASS_NAMES_PATH.exists()
    )

    with RESNET18_METADATA_PATH.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        metadata = json.load(file)

    print("Metadata Keys:", list(metadata.keys()))

    for key in [
        "class_names",
        "classes",
        "class_to_idx",
        "idx_to_class"
    ]:

        if key in metadata:

            print(f"\nMetadata Field: {key}")
            print(metadata[key])

    print("\n[FIRST 10 CLASSES]")

    print("Model Classes:", class_names[:10])
    print("Folder Classes:", folder_classes[:10])

    print("\n[CLASS SET COMPARISON]")

    only_model = sorted(
        set(class_names) - set(folder_classes)
    )

    only_folder = sorted(
        set(folder_classes) - set(class_names)
    )

    print("Only in Model:", only_model)
    print("Only in Folder:", only_folder)

    print(
        "Same Class Set:",
        set(class_names) == set(folder_classes)
    )

    print("\n[CLASS ORDER MISMATCH]")

    mismatch_count = 0

    for index, (model_name, folder_name) in enumerate(
        zip(class_names, folder_classes)
    ):

        if model_name != folder_name:

            mismatch_count += 1

            print(
                f"Index {index:3d} | "
                f"Model: {model_name:30s} | "
                f"Folder: {folder_name}"
            )

    print("\nTotal Order Mismatches:", mismatch_count)

    print("=" * 70)

    if class_names == folder_classes:

        print("Diagnosis: EXACT MATCH")

    elif set(class_names) == set(folder_classes):

        print("Diagnosis: CLASS ORDER MISMATCH")

    else:

        print("Diagnosis: CLASS NAME OR SET MISMATCH")

    print("=" * 70)


if __name__ == "__main__":

    debug_class_mapping()