"""Copy to a public module such as filters/my_filter.py to start a new filter."""

import numpy as np

METADATA = {
    "id": "example_negative",
    "name": "Example Negative",
    "description": "Invert the colors and blend them with the input image.",
    "techniques": ["Intensity transformation", "Linear blending"],
    "parameters": {
        "strength": {
            "label": "Strength", "type": "float", "min": 0.0,
            "max": 1.0, "default": 1.0, "step": 0.05,
        },
    },
    "category": "Creative Effects",
    "status": "ready",
}


def apply(image, *, strength=1.0):
    """Return a new RGB uint8 image. Replace this example with your algorithm."""
    inverted = 255 - image
    blended = (1 - strength) * image + strength * inverted
    return np.rint(blended).astype(np.uint8)
