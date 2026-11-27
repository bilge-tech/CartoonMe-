"""Spider-Verse comic style: halftone dots, hatching, bold ink and misaligned print colours.

Recipe:
1. Flat, vivid colours   - k-means regions with 60% more colour (LAB).
2. Halftone (Ben-Day)    - a 45-degree dot grid; each dot grows with the local darkness.
3. Hatching              - diagonal lines in the deepest shadows.
4. Ink lines (XDoG)      - thick outlines, thickened further by erosion of the paper map.
5. Print misregistration - the red plate is shifted right and the blue plate left, like a
                           comic printed slightly out of register.
"""

import cv2
import numpy as np

from filters._cartoon_tools import adjust_lab, flat_regions
from filters.cartoon import smooth, xdog_lines

METADATA = {
    "id": "spider_verse",
    "name": "Spider-Verse Comic",
    "description": "Comic-book halftone dots, hatching, bold ink and offset print colours.",
    "techniques": [
        "K-means colour clustering", "LAB saturation boost", "Halftone dot screen",
        "Hatching pattern", "XDoG ink lines", "Morphological erosion", "RGB channel shift",
    ],
    "parameters": {
        "colors": {
            "label": "Number of Colours", "type": "int", "min": 5,
            "max": 12, "default": 8, "step": 1,
        },
        "dot_size": {
            "label": "Halftone Dot Size", "type": "int", "min": 5,
            "max": 18, "default": 10, "step": 1,
        },
        "offset": {
            "label": "Print Offset", "type": "int", "min": 0,
            "max": 10, "default": 5, "step": 1,
        },
    },
    "category": "Cartoon Worlds",
    "status": "ready",
}


def halftone_dots(darkness, dot_size):
    """Step 2: True inside the dots of a 45-degree dot screen.

    Rotating the coordinates by 45 degrees and taking them modulo ``dot_size`` gives every
    pixel its position inside a grid cell. A pixel is inside the dot when its distance to the
    cell centre is smaller than the dot radius, and the radius grows with darkness (its area
    is proportional to darkness, so the square root is used).
    """
    height, width = darkness.shape
    y, x = np.mgrid[:height, :width].astype(np.float32)
    u = (x + y) / np.sqrt(2) % dot_size - dot_size / 2
    v = (x - y) / np.sqrt(2) % dot_size - dot_size / 2
    radius = dot_size / 2 * np.sqrt(np.clip((darkness - 0.2) / 0.6, 0, 1))
    return np.sqrt(u * u + v * v) < radius


def apply(image, *, colors=8, dot_size=10, offset=5):
    labels, centers = flat_regions(image, colors, work_side=600)
    centers = adjust_lab(centers[None].astype(np.float32), lift=6, chroma=1.6)[0]
    page = centers[labels]

    brightness = cv2.cvtColor(smooth(image, 2), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    darkness = cv2.GaussianBlur(1.0 - brightness, (0, 0), dot_size / 2)
    page[halftone_dots(darkness, dot_size)] *= 0.45

    # Step 3: diagonal stripes (x - y repeats every 7 pixels) only where it is very dark.
    height, width = darkness.shape
    y, x = np.mgrid[:height, :width]
    page[((x - y) % 7 < 2) & (darkness > 0.65)] *= 0.25

    # Step 4: erosion takes the minimum of each 2 x 2 window, so ink lines grow thicker.
    ink = cv2.erode(xdog_lines(cv2.cvtColor(smooth(image, 3), cv2.COLOR_RGB2GRAY), 2.0), np.ones((2, 2), np.uint8))
    result = np.clip(np.rint(page * ink[..., None]), 0, 255).astype(np.uint8)

    # Step 5: shift the red and blue channels in opposite directions.
    if offset:
        result[..., 0] = np.roll(result[..., 0], offset, axis=1)
        result[..., 2] = np.roll(result[..., 2], -offset, axis=1)
    return result
