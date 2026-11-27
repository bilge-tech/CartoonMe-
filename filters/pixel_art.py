"""Reduce spatial and color detail to create pixel art."""

import cv2

from filters._quantization import quantize_colors

METADATA = {
    "id": "pixel_art",
    "name": "Pixel Art Effect",
    "description": "Reduce colors and turn fine details into visible pixel blocks.",
    "techniques": ["Area downsampling", "Color quantization", "Nearest-neighbor upsampling"],
    "parameters": {
        "pixel_size": {
            "label": "Pixel Size", "type": "int", "min": 1,
            "max": 64, "default": 12, "step": 1,
        },
        "color_levels": {
            "label": "Color Levels per Channel", "type": "int", "min": 2,
            "max": 32, "default": 8, "step": 1,
        },
    },
    "category": "Course Essentials",
    "status": "ready",
}


def apply(image, *, pixel_size=12, color_levels=8):
    """Return pixel art at the original width and height."""
    if pixel_size < 1:
        raise ValueError("Pixel size must be positive.")

    height, width = image.shape[:2]
    # Average neighboring pixels when shrinking, keeping at least one pixel per axis.
    small_size = (max(1, width // pixel_size), max(1, height // pixel_size))
    small = cv2.resize(image, small_size, interpolation=cv2.INTER_AREA)
    colors = quantize_colors(small, color_levels)

    # Nearest neighbor copies reduced pixels into blocks without blending their edges.
    return cv2.resize(colors, (width, height), interpolation=cv2.INTER_NEAREST)
