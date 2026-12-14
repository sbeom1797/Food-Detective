
from fastapi import (
    UploadFile,
    HTTPException
)


MAX_IMAGE_BYTES = 10 * 1024 * 1024


ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/bmp",
    "image/x-ms-bmp"
}


def read_uploaded_image(
    file: UploadFile
) -> bytes:

    try:

        content_type = (
            file.content_type or ""
        ).lower()

        if content_type not in ALLOWED_CONTENT_TYPES:

            raise HTTPException(
                status_code=415,

                detail=(
                    "Supported image formats: "
                    "JPEG, PNG, WEBP, BMP."
                )
            )

        image_bytes = file.file.read(
            MAX_IMAGE_BYTES + 1
        )

        if not image_bytes:

            raise HTTPException(
                status_code=422,

                detail="Image file is empty."
            )

        if len(image_bytes) > MAX_IMAGE_BYTES:

            raise HTTPException(
                status_code=413,

                detail=(
                    "Image size exceeds "
                    "the 10 MiB limit."
                )
            )

        return image_bytes

    finally:

        file.file.close()
