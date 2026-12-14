from backend.core.config import (
    validate_project_structure,
    GEMINI_API_KEY,
    FOOD_SAFETY_API_KEY,
    GEMINI_MODEL
)


def test_project_structure():

    results = validate_project_structure()

    missing = []

    print("=" * 70)

    print("FOOD DETECTIVE - BACKEND ENVIRONMENT")

    print("=" * 70)

    for name, result in results.items():

        exists = result["exists"]

        status = "PASS" if exists else "FAIL"

        print(f"{name:30} {status}")

        if not exists:

            missing.append(name)

            print("Missing Path:", result["path"])

    print("=" * 70)

    print("Total Required Files:", len(results))

    print("Missing Files:", len(missing))

    print("Gemini Model:", GEMINI_MODEL)

    print("Gemini Key Loaded:", bool(GEMINI_API_KEY))

    print(
        "Food Safety Key Loaded:",
        bool(FOOD_SAFETY_API_KEY)
    )

    assert not missing, (
        f"Missing files: {missing}"
    )

    print("Project Structure Validation: PASS")

    print("=" * 70)


if __name__ == "__main__":

    test_project_structure()