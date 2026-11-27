"""Decode and export images independently of Streamlit and filter modules."""

from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


def validate_rgb(image):
    """Require a nonempty RGB ndarray with uint8 pixels."""
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) == 0
    ):
        raise ValueError("Expected a nonempty RGB uint8 array with shape (height, width, 3).")


def load_image(data):
    """Read JPEG or PNG bytes, orient the photo, and normalize it to RGB."""
    try:
        with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as source:
            oriented = ImageOps.exif_transpose(source)
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                rgba = oriented.convert("RGBA")
                background = Image.new("RGB", rgba.size, "white")
                background.paste(rgba, mask=rgba.getchannel("A"))
                return np.array(background, dtype=np.uint8)
            return np.array(oriented.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Could not read this image. Upload a valid JPG or PNG photo.") from exc


def fit_within(image, max_side):
    """Shrink an image so its longest side is at most ``max_side`` pixels.

    Area interpolation averages the pixels that merge into each output pixel, which avoids
    aliasing. Smaller images are returned unchanged (as a copy), so nothing is ever enlarged.
    """
    validate_rgb(image)
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image.copy()
    scale = max_side / longest
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def export_image(image, file_format):
    """Encode the current RGB pixels as PNG or JPEG."""
    validate_rgb(image)
    if file_format not in {"PNG", "JPEG"}:
        raise ValueError("Export format must be PNG or JPEG.")
    options = {"quality": 95, "subsampling": 0} if file_format == "JPEG" else {}
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format=file_format, **options)
    return buffer.getvalue()
