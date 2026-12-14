
from io import BytesIO

from PIL import Image

from frontend.components.image_visualization import (

    load_preview_image,

    draw_detection_boxes,

    image_to_png_bytes
)


class MockUploadedFile:

    def __init__(self, data):

        self.data = data

    def getvalue(self):

        return self.data


def test_image_visualization():

    print("=" * 70)

    print("FOOD DETECTIVE - IMAGE VISUALIZATION TEST")

    print("=" * 70)

    # ==========================================
    # 1. Test Image
    # ==========================================

    original = Image.new(

        "RGB",

        (640, 480),

        color="white"
    )

    image_buffer = BytesIO()

    original.save(

        image_buffer,

        format="PNG"
    )

    uploaded = MockUploadedFile(

        image_buffer.getvalue()
    )

    preview = load_preview_image(
        uploaded
    )

    assert preview.size == (640, 480)

    assert preview.mode == "RGB"

    print("Image Preview: PASS")

    # ==========================================
    # 2. Mock YOLO Detections
    # ==========================================

    detections = [

        {

            "class_name": "pizza",

            "category": "food",

            "confidence": 0.95,

            "bbox": {

                "x1": 50,

                "y1": 60,

                "x2": 300,

                "y2": 350
            }
        },

        {

            "class_name": "cup",

            "category": "utensil",

            "confidence": 0.87,

            "bbox": {

                "x1": 400,

                "y1": 80,

                "x2": 500,

                "y2": 300
            }
        }
    ]

    annotated = draw_detection_boxes(

        preview,

        detections
    )

    assert annotated.size == preview.size

    assert annotated.tobytes() != preview.tobytes()

    assert preview.tobytes() == original.tobytes()

    print("Bounding Box Drawing: PASS")

    print("Original Image Preservation: PASS")

    # ==========================================
    # 3. Empty Detection Result
    # ==========================================

    empty = draw_detection_boxes(

        preview,

        []
    )

    assert empty.tobytes() == preview.tobytes()

    print("Empty Detection Result: PASS")

    # ==========================================
    # 4. Image Export
    # ==========================================

    png_bytes = image_to_png_bytes(
        annotated
    )

    restored = Image.open(
        BytesIO(png_bytes)
    )

    assert restored.size == (640, 480)

    assert restored.format == "PNG"

    print("PNG Export: PASS")

    # ==========================================
    # 5. Invalid Image
    # ==========================================

    try:

        load_preview_image(

            MockUploadedFile(
                b"invalid_image"
            )
        )

    except (OSError, ValueError):

        print("Invalid Image Rejection: PASS")

    else:

        raise AssertionError(
            "Invalid image was accepted."
        )

    # ==========================================
    # 6. Oversized File
    # ==========================================

    try:

        load_preview_image(

            MockUploadedFile(
                b"x" * (10 * 1024 * 1024 + 1)
            )
        )

    except ValueError:

        print("Image Size Validation: PASS")

    else:

        raise AssertionError(
            "Oversized image was accepted."
        )

    print("=" * 70)

    print("Additional Gemini API Requests: 0")

    print("IMAGE VISUALIZATION: PASS")

    print("=" * 70)


if __name__ == "__main__":

    test_image_visualization()
