
from io import BytesIO
from pathlib import Path

from PIL import (
    Image,
    ImageDraw,
    ImageFont,
    ImageOps
)


MAX_IMAGE_BYTES = 10 * 1024 * 1024

MAX_IMAGE_PIXELS = 25_000_000

ALLOWED_FORMATS = {
    "JPEG",
    "PNG",
    "WEBP",
    "BMP"
}

FOOD_COLOR = "#14B8A6"
UTENSIL_COLOR = "#38BDF8"


# ==================================================
# 1. 이미지 미리보기
# ==================================================

def load_preview_image(uploaded_file):

    image_bytes = uploaded_file.getvalue()

    if not image_bytes:
        raise ValueError("빈 이미지 파일입니다.")

    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("이미지는 최대 10 MiB까지 가능합니다.")

    with Image.open(BytesIO(image_bytes)) as image:

        if image.format not in ALLOWED_FORMATS:

            raise ValueError(
                "지원하지 않는 이미지 형식입니다."
            )

        width, height = image.size

        if width * height > MAX_IMAGE_PIXELS:

            raise ValueError(
                "이미지는 최대 2,500만 픽셀까지 가능합니다."
            )

        image = ImageOps.exif_transpose(image)

        return image.convert("RGB")


# ==================================================
# 2. Bounding Box 글꼴
# ==================================================

def load_annotation_font(font_size):

    candidates = [

        "DejaVuSans.ttf",

        "Arial.ttf",

        "C:/Windows/Fonts/arial.ttf",

        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    ]

    for candidate in candidates:

        try:

            return ImageFont.truetype(
                candidate,
                font_size
            )

        except OSError:

            continue

    return ImageFont.load_default()


# ==================================================
# 3. YOLO Bounding Box 시각화
# ==================================================

def draw_detection_boxes(
    image,
    detections
):

    annotated = image.copy()

    draw = ImageDraw.Draw(annotated)

    width, height = annotated.size

    line_width = max(
        2,
        round(min(width, height) / 180)
    )

    font_size = max(
        12,
        round(min(width, height) / 32)
    )

    font = load_annotation_font(
        font_size
    )

    for detection in detections:

        bbox = detection.get("bbox", {})

        x1 = max(
            0,
            min(width - 1, round(bbox["x1"]))
        )

        y1 = max(
            0,
            min(height - 1, round(bbox["y1"]))
        )

        x2 = max(
            0,
            min(width - 1, round(bbox["x2"]))
        )

        y2 = max(
            0,
            min(height - 1, round(bbox["y2"]))
        )

        if x2 <= x1 or y2 <= y1:

            continue

        category = detection.get(
            "category", "food"
        )

        color = (

            FOOD_COLOR

            if category == "food"

            else UTENSIL_COLOR
        )

        class_name = detection.get(
            "class_name", "object"
        )

        confidence = float(
            detection.get("confidence", 0)
        )

        label = (
            f"{class_name} {confidence:.2f}"
        )

        draw.rectangle(

            (x1, y1, x2, y2),

            outline=color,

            width=line_width
        )

        text_box = draw.textbbox(

            (0, 0),

            label,

            font=font
        )

        text_width = text_box[2] - text_box[0]

        text_height = text_box[3] - text_box[1]

        padding = 4

        label_width = text_width + padding * 2

        label_height = text_height + padding * 2

        label_x = max(
            0,
            min(x1, width - label_width)
        )

        label_y = max(
            0,
            y1 - label_height
        )

        draw.rectangle(

            (
                label_x,
                label_y,
                label_x + label_width,
                label_y + label_height
            ),

            fill=color
        )

        draw.text(

            (
                label_x + padding - text_box[0],

                label_y + padding - text_box[1]
            ),

            label,

            fill="#07111F",

            font=font
        )

    return annotated


# ==================================================
# 4. 분석 이미지 다운로드
# ==================================================

def image_to_png_bytes(image):

    buffer = BytesIO()

    image.save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()
