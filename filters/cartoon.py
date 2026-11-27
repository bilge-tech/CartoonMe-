"""Flatten colors while retaining outlines for a cartoon effect."""

import cv2

from filters._quantization import quantize_colors

METADATA = {
    "id": "cartoon",
    "name": "Cartoon Effect",
    "description": "Flatten colors and add dark outlines around strong edges.",
    "techniques": ["Bilateral smoothing", "Canny edge detection", "Morphological dilation", "Color quantization"],
    "parameters": {
        "smoothing": {
            "label": "Smoothing Strength", "type": "int", "min": 10,
            "max": 150, "default": 75, "step": 5,
        },
        "edge_threshold": {
            "label": "Edge Threshold", "type": "int", "min": 20,
            "max": 250, "default": 100, "step": 5,
        },
        "color_levels": {
            "label": "Color Levels per Channel", "type": "int", "min": 2,
            "max": 32, "default": 8, "step": 1,
        },
        "line_thickness": {
            "label": "Line Thickness", "type": "int", "min": 1,
            "max": 7, "default": 1, "step": 1,
        },
    },
    "status": "ready",
}


def apply(image, *, smoothing=75, edge_threshold=100, color_levels=8, line_thickness=1):
    """Return a cartoon-style RGB image with the original dimensions."""
    # The bilateral filter averages nearby, similar colors while preserving boundaries.
    smoothed = cv2.bilateralFilter(image, 9, smoothing, 7)
    colors = quantize_colors(smoothed, color_levels)

    # Canny starts edges at the high threshold and connects weaker nearby edges.
    gray = cv2.cvtColor(smoothed, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, edge_threshold / 2, edge_threshold)
    # Canny lines are 1 pixel wide, which disappears on large photos. Dilation grows each
    # edge pixel into a small disc, so thickness N gives lines about N pixels wide.
    if line_thickness > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (line_thickness, line_thickness))
        edges = cv2.dilate(edges, kernel)
    colors[edges != 0] = 0
    return colors
