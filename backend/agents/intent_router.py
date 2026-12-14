
from enum import Enum
from dataclasses import dataclass


# ==================================================
# 1. 사용자 의도 정의
# ==================================================

class Intent(str, Enum):

    GENERAL_KNOWLEDGE = "general_knowledge"

    NUTRITION_LOOKUP = "nutrition_lookup"

    FOOD_RECALL = "food_recall"

    MODEL_METADATA = "model_metadata"

    FOOD_CLASSIFICATION = "food_classification"

    OBJECT_DETECTION = "object_detection"

    IMAGE_TASK_SELECTION = "image_task_selection"

    NUTRITION_PREDICTION = "nutrition_prediction"


# ==================================================
# 2. Routing 결과 구조
# ==================================================

@dataclass(frozen=True)
class RoutingResult:

    intent: Intent

    tool_name: str

    model_name: str | None = None

    reason: str = ""


# ==================================================
# 3. 이미지 분석 키워드
# ==================================================

DETECTION_KEYWORDS = (
    "탐지",
    "검출",
    "객체",
    "개수",
    "몇 개",
    "몇개",
    "몇 종류",
    "바운딩",
    "bounding box",
    "detect",
    "detection",
    "yolo",
    "yolov8n"
)


CLASSIFICATION_KEYWORDS = (
    "분류",
    "음식 종류",
    "음식의 종류",
    "무슨 음식",
    "어떤 음식",
    "음식 이름",
    "음식이름",
    "무슨 요리",
    "어떤 요리",
    "classify",
    "classification",
    "resnet"
)


# ==================================================
# 4. 모델 관련 키워드
# ==================================================

MODEL_KEYWORDS = {

    "ml": (
        "머신러닝",
        "machine learning",
        "machine_learning",
        "ml 모델",
        "ml model",
        "random forest",
        "random_forest",
        "랜덤포레스트",
        "랜덤 포레스트",
        "logistic regression",
        "로지스틱 회귀",
        "knn",
        "xgboost",
        "naive bayes",
        "decision tree",
        "basic 모델",
        "full 모델"
    ),

    "resnet18": (
        "resnet",
        "resnet18",
        "resnet-18",
        "resnet_18",
        "cnn",
        "food-101",
        "food101"
    ),

    "yolov8n": (
        "yolo",
        "yolov8",
        "yolov8n"
    ),

    "rag": (
        "rag",
        "bm25",
        "langchain",
        "retriever",
        "retrieval",
        "chroma",
        "임베딩",
        "embedding"
    )
}


METADATA_KEYWORDS = (
    "모델",
    "성능",
    "정확도",
    "평가",
    "학습",
    "테스트",
    "설정",
    "한계",
    "데이터셋",
    "파라미터",
    "클래스",
    "임계값",
    "입력 크기",
    "입력 이미지 크기",
    "신뢰도",
    "확률 보정",
    "온도 보정",
    "temperature",
    "calibration",
    "epoch",
    "stage",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "auroc",
    "prauc",
    "pr-auc",
    "ndcg",
    "mrr",
    "latency",
    "threshold",
    "metadata",
    "config",
    "benchmark"
)


# ==================================================
# 5. 회수 정보 키워드
# ==================================================

RECALL_KEYWORDS = (
    "회수",
    "리콜",
    "판매중지",
    "판매 중지",
    "식품안전나라",
    "회수 사유",
    "회수 기록",
    "회수 등급",
    "바코드",
    "부적합",
    "recall",
    "barcode"
)


# ==================================================
# 6. 영양성분 조회 키워드
# ==================================================

NUTRITION_KEYWORDS = (
    "영양",
    "영양성분",
    "영양소",
    "칼로리",
    "열량",
    "에너지",
    "단백질",
    "지방",
    "탄수화물",
    "나트륨",
    "칼륨",
    "칼슘",
    "철분",
    "비타민",
    "콜레스테롤",
    "식이섬유",
    "포화지방",
    "100g",
    "usda",
    "nutrition",
    "nutrient",
    "calories",
    "protein",
    "carbohydrate",
    "sodium",
    "potassium",
    "calcium",
    "cholesterol",
    "fiber"
)


# ==================================================
# 7. 공통 키워드 검색
# ==================================================

def contains_keyword(text, keywords):

    return any(
        keyword in text
        for keyword in keywords
    )


def find_mentioned_models(question):

    return [

        model_name

        for model_name, keywords
        in MODEL_KEYWORDS.items()

        if contains_keyword(
            question,
            keywords
        )
    ]


# ==================================================
# 8. Intent Routing
# ==================================================

def route_intent(
    question="",
    has_image=False,
    has_nutrition_input=False
):

    if not isinstance(question, str):

        raise TypeError(
            "Question must be a string."
        )

    normalized = question.strip().lower()

    # ----------------------------------------------
    # 구조화된 영양성분 입력 우선 처리
    # ----------------------------------------------

    if has_nutrition_input:

        return RoutingResult(
            intent=Intent.NUTRITION_PREDICTION,

            tool_name="predict_food_origin",

            model_name="ml",

            reason=(
                "Structured nutrition input detected."
            )
        )

    # ----------------------------------------------
    # 이미지 입력 처리
    # ----------------------------------------------

    if has_image:

        if contains_keyword(
            normalized,
            DETECTION_KEYWORDS
        ):

            return RoutingResult(
                intent=Intent.OBJECT_DETECTION,

                tool_name="detect_food_objects",

                model_name="yolov8n",

                reason=(
                    "Object detection request detected."
                )
            )

        if contains_keyword(
            normalized,
            CLASSIFICATION_KEYWORDS
        ):

            return RoutingResult(
                intent=Intent.FOOD_CLASSIFICATION,

                tool_name="classify_food_image",

                model_name="resnet18",

                reason=(
                    "Food classification request detected."
                )
            )

        return RoutingResult(
            intent=Intent.IMAGE_TASK_SELECTION,

            tool_name="select_image_task",

            reason=(
                "Image analysis task is unspecified."
            )
        )

    # ----------------------------------------------
    # 모델 메타데이터 질문
    # ----------------------------------------------

    mentioned_models = find_mentioned_models(
        normalized
    )

    is_metadata_question = contains_keyword(
        normalized,
        METADATA_KEYWORDS
    )

    if mentioned_models and is_metadata_question:

        # 여러 모델을 비교하는 질문
        if len(mentioned_models) > 1:

            return RoutingResult(
                intent=Intent.MODEL_METADATA,

                tool_name="rag_search",

                reason=(
                    "Multiple model metadata request."
                )
            )

        model_name = mentioned_models[0]

        # ResNet-18 확률 보정 정보
        if model_name == "resnet18":

            if contains_keyword(
                normalized,
                (
                    "확률 보정",
                    "온도 보정",
                    "temperature",
                    "calibration",
                    "ece"
                )
            ):

                model_name = (
                    "resnet18_calibration"
                )

        # YOLO 배포 설정
        elif model_name == "yolov8n":

            if contains_keyword(
                normalized,
                (
                    "설정",
                    "config",
                    "임계값",
                    "threshold",
                    "iou",
                    "nms",
                    "최대 탐지",
                    "입력 이미지 크기"
                )
            ):

                model_name = "yolov8n_config"

        return RoutingResult(
            intent=Intent.MODEL_METADATA,

            tool_name="get_model_metadata",

            model_name=model_name,

            reason=(
                "Single model metadata request."
            )
        )

    # ----------------------------------------------
    # 복합적인 영양성분 및 회수 질문
    # ----------------------------------------------

    is_recall_question = contains_keyword(
        normalized,
        RECALL_KEYWORDS
    )

    is_nutrition_question = contains_keyword(
        normalized,
        NUTRITION_KEYWORDS
    )

    if is_recall_question and is_nutrition_question:

        return RoutingResult(
            intent=Intent.GENERAL_KNOWLEDGE,

            tool_name="rag_search",

            reason=(
                "Combined nutrition and recall request."
            )
        )

    # ----------------------------------------------
    # 식품 회수 기록 조회
    # ----------------------------------------------

    if is_recall_question:

        return RoutingResult(
            intent=Intent.FOOD_RECALL,

            tool_name="search_food_recalls",

            reason=(
                "Food recall lookup requested."
            )
        )

    # ----------------------------------------------
    # USDA 영양성분 조회
    # ----------------------------------------------

    if is_nutrition_question:

        return RoutingResult(
            intent=Intent.NUTRITION_LOOKUP,

            tool_name="lookup_nutrition",

            reason=(
                "Nutrition information requested."
            )
        )

    # ----------------------------------------------
    # 일반적인 식품 지식 질문
    # ----------------------------------------------

    return RoutingResult(
        intent=Intent.GENERAL_KNOWLEDGE,

        tool_name="rag_search",

        reason=(
            "General knowledge retrieval requested."
        )
    )
