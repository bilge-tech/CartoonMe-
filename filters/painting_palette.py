"""Recolour a photo with the palette of a famous painting (Reinhard colour transfer in LAB)."""

from functools import lru_cache

from filters._color_transfer import lab_statistics, transfer_colors
from utils.samples import available, load_sample, painting_key

_PAINTINGS = list(available("paintings").values())

METADATA = {
    "id": "painting_palette",
    "name": "Painting Palette",
    "description": "Borrow the colour mood of a famous painting by matching LAB colour statistics.",
    "techniques": ["RGB to LAB conversion", "Mean and standard deviation matching", "Linear blending"],
    "parameters": {
        "painting": {
            "label": "Painting", "type": "choice",
            "options": _PAINTINGS or ["No paintings found"],
            "default": (_PAINTINGS or ["No paintings found"])[0],
        },
        "strength": {
            "label": "Colour Strength", "type": "float", "min": 0.0,
            "max": 1.0, "default": 1.0, "step": 0.05,
        },
    },
    "category": "Creative Effects",
    # Without the bundled paintings there is nothing to borrow colours from.
    "status": "ready" if _PAINTINGS else "coming_soon",
}


@lru_cache(maxsize=16)
def painting_statistics(painting):
    """LAB mean and standard deviation of a bundled painting (computed once, then cached)."""
    return lab_statistics(load_sample("paintings", painting_key(painting), max_side=400))


def apply(image, *, painting=METADATA["parameters"]["painting"]["default"], strength=1.0):
    """Return the photo recoloured with the chosen painting's LAB statistics."""
    mean, std = painting_statistics(painting)
    return transfer_colors(image, mean, std, strength)
