
from langchain_core.tools import tool

from backend.services.nutrition_service import (
    predict_food_origin as predict_origin_service
)

from backend.services.nutrition_lookup_service import (
    search_foods,
    get_food_nutrition
)

from backend.services.recall_service import (
    search_food_recalls as recall_service
)

from backend.services.metadata_service import (
    get_model_metadata as metadata_service
)

from backend.services.rag_service import (
    run_rag
)

from backend.services.classification_service import (
    classify_food_image as classification_service
)

from backend.services.detection_service import (
    detect_food_objects as detection_service
)


# ==================================================
# Tool 1. USDA 식품 검색
# ==================================================

@tool
def lookup_nutrition(
    query: str,
    limit: int = 5
) -> dict:
    """USDA 데이터베이스에서 식품 이름을 검색하고
    영양성분 조회에 필요한 food_id를 반환한다."""

    return search_foods(
        query=query,
        limit=limit
    )


# ==================================================
# Tool 2. USDA 상세 영양성분 조회
# ==================================================

@tool
def get_nutrition_details(
    food_id: str,
    nutrient_names: list[str] | None = None
) -> dict:
    """확인된 USDA food_id를 이용하여
    식품 100g당 영양성분을 조회한다."""

    return get_food_nutrition(
        food_id=food_id,
        nutrient_names=nutrient_names
    )


# ==================================================
# Tool 3. 식품 회수 정보 조회
# ==================================================

@tool
def search_food_recalls(
    query: str | None = None,
    product_name: str | None = None,
    manufacturer: str | None = None,
    barcode: str | None = None,
    recall_reason: str | None = None,
    limit: int = 10
) -> dict:
    """저장된 식품안전나라 회수 데이터에서
    제품명, 제조사, 바코드, 회수 사유를 검색한다.
    검색 결과가 없다고 식품의 안전성이 보증되는 것은 아니다."""

    return recall_service(
        query=query,
        product_name=product_name,
        manufacturer=manufacturer,
        barcode=barcode,
        recall_reason=recall_reason,
        limit=limit
    )


# ==================================================
# Tool 4. ML 식품 기원 분류
# ==================================================

@tool
def predict_food_origin(
    nutrition: dict[str, float],
    mode: str = "basic"
) -> dict:
    """100g당 영양성분을 이용해 식품의 동물성 또는
    식물성 그룹을 예측한다.

    basic 모드는 energy, protein, fat,
    carbohydrate, sodium이 필요하다.

    full 모드는 기존 모델의 15개 특징을 모두 요구한다.

    예측은 식품 그룹 기반 분류이며 실제 원재료,
    비건 인증 또는 알레르기 성분을 확정하지 않는다.
    누락된 영양성분을 임의로 생성하면 안 된다."""

    return predict_origin_service(
        nutrition=nutrition,
        mode=mode
    )


# ==================================================
# Tool 5. 모델 메타데이터 조회
# ==================================================

@tool
def get_model_metadata(
    model_name: str
) -> dict:
    """FOOD DETECTIVE에서 사용한 모델의
    학습 설정, 평가 지표, 성능 및 한계를 조회한다.

    지원 모델 이름:
    ml, resnet18, resnet18_calibration,
    yolov8n, yolov8n_config, rag, rag_config.
    """

    return metadata_service(
        model_name=model_name
    )


# ==================================================
# Tool 6. Knowledge Base RAG
# ==================================================

@tool
def rag_search(
    question: str
) -> dict:
    """FOOD DETECTIVE Knowledge Base에서 근거를 검색하고
    LangChain과 Gemini를 이용하여 출처 기반 답변을 생성한다.

    이 도구는 Gemini API를 호출할 수 있으며,
    근거가 부족하면 답변을 유보한다.
    """

    if not isinstance(question, str):

        raise ValueError(
            "Question must be a string."
        )

    question = question.strip()

    if not question:

        raise ValueError(
            "Question cannot be empty."
        )

    if len(question) > 2000:

        raise ValueError(
            "Question exceeds 2000 characters."
        )

    return run_rag(question)


# ==================================================
# Local Tool 7. ResNet-18 이미지 분류
# ==================================================

def classify_food_image(
    image_bytes: bytes,
    top_k: int = 3
) -> dict:

    if not isinstance(image_bytes, bytes):

        raise TypeError(
            "Image input must be bytes."
        )

    return classification_service(
        image_bytes,
        top_k=top_k
    )


# ==================================================
# Local Tool 8. YOLOv8n 객체 탐지
# ==================================================

def detect_food_objects(
    image_bytes: bytes,
    confidence: float = 0.25,
    iou: float = 0.45,
    include_utensils: bool = True
) -> dict:

    if not isinstance(image_bytes, bytes):

        raise TypeError(
            "Image input must be bytes."
        )

    return detection_service(
        image_bytes,
        confidence=confidence,
        iou=iou,
        include_utensils=include_utensils
    )


# ==================================================
# Gemini에서 사용할 Tool Registry
# ==================================================

GEMINI_TOOLS = [
    lookup_nutrition,
    get_nutrition_details,
    search_food_recalls,
    predict_food_origin,
    get_model_metadata,
    rag_search
]


# ==================================================
# 전체 Agent Tool Registry
# ==================================================

TOOL_REGISTRY = {
    tool_item.name: tool_item
    for tool_item in GEMINI_TOOLS
}


LOCAL_IMAGE_TOOLS = {
    "classify_food_image": classify_food_image,

    "detect_food_objects": detect_food_objects
}


def list_available_tools():

    tools = []

    for tool_item in GEMINI_TOOLS:

        tools.append({
            "name": tool_item.name,

            "type": "langchain_tool",

            "description":
                tool_item.description,

            "requires_image": False,

            "may_call_api":
                tool_item.name == "rag_search"
        })

    for name in LOCAL_IMAGE_TOOLS:

        tools.append({
            "name": name,

            "type": "local_image_tool",

            "requires_image": True,

            "may_call_api": False
        })

    return tools


def execute_tool(
    tool_name: str,
    arguments: dict
) -> dict:

    if not isinstance(arguments, dict):

        raise TypeError(
            "Tool arguments must be a dictionary."
        )

    if tool_name in TOOL_REGISTRY:

        return TOOL_REGISTRY[
            tool_name
        ].invoke(arguments)

    if tool_name in LOCAL_IMAGE_TOOLS:

        return LOCAL_IMAGE_TOOLS[
            tool_name
        ](**arguments)

    raise ValueError(
        f"Unknown tool: {tool_name}"
    )
