"""Create a grayscale pencil sketch with Gaussian blur and color dodge."""

import cv2
import numpy as np

METADATA = {
    "id": "sketch",
    "name": "Pencil Sketch Effect",
    "description": "Bring out pencil-like strokes against a light grayscale background.",
    "techniques": ["Grayscale conversion", "Gaussian smoothing", "Intensity transformation"],
    "parameters": {
        "blur_strength": {
            "label": "Blur Strength", "type": "int", "min": 3,
            "max": 41, "default": 15, "step": 2,
        },
        "intensity": {
            "label": "Sketch Intensity", "type": "float", "min": 0.0,
            "max": 1.0, "default": 1.0, "step": 0.05,
        },
    },
    "category": "Course Essentials",
    "status": "ready",
}


def apply(image, *, blur_strength=15, intensity=1.0):
    """Return the grayscale sketch in three RGB channels."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    inverted = 255 - gray
    blurred = cv2.GaussianBlur(inverted, (blur_strength, blur_strength), 0)

    # Dodge divides the gray value by the smoothed local brightness.
    # A small denominator brightens flat regions while local dark detail remains visible.
    denominator = 255 - blurred.astype(np.float32)
    dodge = np.full_like(denominator, 255)
    np.divide(gray.astype(np.float32) * 255, denominator, out=dodge, where=denominator > 0)
    np.clip(dodge, 0, 255, out=dodge)
    sketch = cv2.addWeighted(gray, 1 - intensity, np.rint(dodge).astype(np.uint8), intensity, 0)
    return cv2.cvtColor(sketch, cv2.COLOR_GRAY2RGB)
