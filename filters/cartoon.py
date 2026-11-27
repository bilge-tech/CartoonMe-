"""Cartoon Me Pro: flat k-means colours with XDoG ink lines.

Pipeline (4 steps):
1. Bilateral filter, repeated - removes texture (fur, skin pores) but keeps object edges.
2. K-means colour clustering   - repaints the photo with K colours taken from the photo itself.
3. XDoG lines                  - eXtended Difference of Gaussians draws clean ink outlines.
4. Multiply                    - the lines (0 = black ink, 1 = paper) darken the flat colours.

XDoG in three lines (Winnemoeller et al., 2012):
    D = G_sigma(gray) - G_(1.6 sigma)(gray)             two blurs subtracted
    line = 1                        where D >= epsilon   (flat areas stay white)
    line = 1 + tanh(phi * (D - eps)) elsewhere           (soft, smooth falloff to black)
Across an edge, the narrow blur follows the edge more closely than the wide blur, so D dips
below zero on the dark side: that dip becomes the ink line. In flat areas both blurs agree
and D = 0, which is above the small negative epsilon, so no line is drawn there - even in
very dark regions such as black hair.
"""

import cv2
import numpy as np

from filters._kmeans import kmeans_colors

K = 1.6  # Ratio between the two blur widths (classic Difference of Gaussians value).
EPSILON = -0.002  # Threshold: how negative D must be before ink appears.
PHI = 150.0  # Sharpness of the tanh falloff from paper to ink.

METADATA = {
    "id": "cartoon",
    "name": "Cartoon Me Pro",
    "description": "Flat colours from k-means clustering with clean XDoG ink outlines.",
    "techniques": [
        "Bilateral smoothing", "K-means colour clustering",
        "XDoG (Difference of Gaussians) edge detection", "Multiplicative blending",
    ],
    "parameters": {
        "smoothing": {
            "label": "Smoothing Passes", "type": "int", "min": 1,
            "max": 5, "default": 3, "step": 1,
        },
        "colors": {
            "label": "Number of Colours", "type": "int", "min": 4,
            "max": 20, "default": 10, "step": 1,
        },
        "line_thickness": {
            "label": "Line Thickness", "type": "float", "min": 0.8,
            "max": 3.0, "default": 1.4, "step": 0.2,
        },
        "line_strength": {
            "label": "Line Strength", "type": "float", "min": 0.0,
            "max": 1.0, "default": 1.0, "step": 0.05,
        },
    },
    "category": "Course Essentials",
    "status": "ready",
}


def smooth(image, passes):
    """Step 1: repeated bilateral filtering flattens texture while keeping edges sharp."""
    for _ in range(passes):
        image = cv2.bilateralFilter(image, 9, 50, 7)
    return image


def xdog_lines(gray, sigma):
    """Step 3: return a float map, 1.0 for paper and close to 0.0 for ink."""
    gray = gray.astype(np.float32) / 255.0
    narrow = cv2.GaussianBlur(gray, (0, 0), sigma)
    wide = cv2.GaussianBlur(gray, (0, 0), sigma * K)
    difference = narrow - wide
    lines = np.where(difference >= EPSILON, 1.0, 1.0 + np.tanh(PHI * (difference - EPSILON)))
    return np.clip(lines, 0.0, 1.0).astype(np.float32)


def apply(image, *, smoothing=3, colors=10, line_thickness=1.4, line_strength=1.0):
    """Return the cartoon with the same size as the input."""
    if not 0.0 <= line_strength <= 1.0:
        raise ValueError("Line strength must be between 0 and 1.")
    smoothed = smooth(image, smoothing)

    # Step 2: every pixel takes the colour of its k-means cluster.
    labels, centers = kmeans_colors(smoothed, colors)
    flat = centers[labels].astype(np.float32)

    # Step 3: lines come from the smoothed image, so texture does not turn into ink.
    lines = xdog_lines(cv2.cvtColor(smoothed, cv2.COLOR_RGB2GRAY), line_thickness)
    # Strength 0 removes the lines, 1 keeps them at full darkness.
    lines = 1.0 - line_strength * (1.0 - lines)

    # Step 4: multiply - paper (1) keeps the colour, ink (0) turns it black.
    return np.clip(np.rint(flat * lines[..., None]), 0, 255).astype(np.uint8)
