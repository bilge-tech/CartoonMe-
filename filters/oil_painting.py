"""Vectorized Kuwahara oil-painting filter using OpenCV box filters."""

import cv2
import numpy as np

METADATA = {
    "id": "oil_painting",
    "name": "Oil Painting Effect",
    "description": "Smooth brushstrokes while preserving edges with a vectorized Kuwahara filter.",
    "techniques": [
        "Kuwahara nonlinear smoothing",
        "Local variance minimization",
        "HSV saturation enhancement",
    ],
    "parameters": {
        "radius": {
            "label": "Brush Radius", "type": "int", "min": 2,
            "max": 8, "default": 4, "step": 1,
        },
        "saturation": {
            "label": "Color Richness", "type": "float", "min": 0.8,
            "max": 1.8, "default": 1.2, "step": 0.1,
        },
    },
    "status": "ready",
}


def apply(image, *, radius=4, saturation=1.2):
    """Return an oil-painting RGB image using 4-quadrant Kuwahara smoothing."""
    if not 1 <= radius <= 12:
        raise ValueError("Brush radius must be between 1 and 12.")
    if not 0.5 <= saturation <= 2.5:
        raise ValueError("Color richness must be between 0.5 and 2.5.")

    height, width = image.shape[:2]
    window = radius + 1
    pad = radius

    # BORDER_REPLICATE safely handles even 1x1 edge-case images.
    rgb_f = cv2.copyMakeBorder(
        image.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_REPLICATE
    )
    lum = cv2.cvtColor(rgb_f.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Box filters compute the mean of every (radius+1)x(radius+1) sub-region in O(1) per pixel.
    mean_rgb = cv2.boxFilter(rgb_f, ddepth=-1, ksize=(window, window), normalize=True)
    mean_lum = cv2.boxFilter(lum, ddepth=-1, ksize=(window, window), normalize=True)
    mean_lum_sq = cv2.boxFilter(lum * lum, ddepth=-1, ksize=(window, window), normalize=True)
    variance = np.maximum(mean_lum_sq - mean_lum * mean_lum, 0.0)

    # For each pixel (y, x), sample the 4 quadrants sharing that corner.
    # Because boxFilter is centered at (window // 2), shifting by +/- radius // 2 aligns
    # the top-left, top-right, bottom-left, and bottom-right quadrants cleanly.
    shift = radius // 2
    offsets = (
        (pad - shift, pad - shift),
        (pad - shift, pad + radius - shift),
        (pad + radius - shift, pad - shift),
        (pad + radius - shift, pad + radius - shift),
    )

    quad_means = np.empty((4, height, width, 3), dtype=np.float32)
    quad_vars = np.empty((4, height, width), dtype=np.float32)
    for idx, (dy, dx) in enumerate(offsets):
        quad_means[idx] = mean_rgb[dy:dy + height, dx:dx + width]
        quad_vars[idx] = variance[dy:dy + height, dx:dx + width]

    best = np.argmin(quad_vars, axis=0)
    rows = np.arange(height)[:, None]
    cols = np.arange(width)[None, :]
    painted = np.rint(np.clip(quad_means[best, rows, cols], 0, 255)).astype(np.uint8)

    if saturation != 1.0:
        hsv = cv2.cvtColor(painted, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0, 255)
        painted = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    return painted
