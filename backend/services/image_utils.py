
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps


MAX_IMAGE_BYTES = 10 * 1024 * 1024

MAX_IMAGE_PIXELS = 25_000_000

ALLOWED_IMAGE_FORMATS = {
    "JPEG", "PNG", "WEBP", "BMP"
}


def load_rgb_image(image_input):

    if isinstance(image_input, Image.Image):

        image = image_input.copy()

    else:

        if isinstance(image_input, (str, Path)):

            path = Path(image_input)

            if not path.is_file():
                raise FileNotFoundError(path.name)

            if path.stat().st_size > MAX_IMAGE_BYTES:
                raise ValueError("Image file is too large.")

            image_input = path.read_bytes()

        if not isinstance(image_input, bytes):

            raise TypeError(
                "Expected image path, bytes or PIL Image."
            )

        if not image_input:

            raise ValueError("Empty image input.")

        if len(image_input) > MAX_IMAGE_BYTES:

            raise ValueError("Image file is too large.")

        with Image.open(BytesIO(image_input)) as source:

            if source.format not in ALLOWED_IMAGE_FORMATS:

                raise ValueError(
                    f"Unsupported image format: {source.format}"
                )

            if source.width * source.height > MAX_IMAGE_PIXELS:

                raise ValueError("Image resolution is too large.")

            source.load()

            image = source.copy()

    if image.width * image.height > MAX_IMAGE_PIXELS:

        raise ValueError("Image resolution is too large.")

    image = ImageOps.exif_transpose(image)

    return image.convert("RGB")
