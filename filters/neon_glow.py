"""Neon glow edge effect using Sobel gradients, dilation, and Gaussian halo."""

import cv2
import numpy as np

METADATA = {
    "id": "neon_glow",
    "name": "Neon Glow Effect",
    "description": "Highlight edges with vivid glowing outlines over a darkened scene.",
    "techniques": [
        "Sobel edge detection",
        "Morphological dilation",
        "Gaussian blur halo",
        "HSV color boosting",
        "Additive blending",
    ],
    "parameters": {
        "glow_radius": {
            "label": "Glow Spread", "type": "int", "min": 3,
            "max": 31, "default": 15, "step": 2,
        },
        "edge_gain": {
            "label": "Edge Brightness", "type": "float", "min": 1.0,
            "max": 4.0, "default": 2.2, "step": 0.2,
        },
        "background_dim": {
            "label": "Background Visibility", "type": "float", "min": 0.0,
            "max": 0.6, "default": 0.15, "step": 0.05,
        },
    },
    "category": "Creative Effects",
    "status": "ready",
}


def apply(image, *, glow_radius=15, edge_gain=2.2, background_dim=0.15):
    """Return a neon-glow RGB image with the original dimensions."""
    if glow_radius < 1:
        raise ValueError("Glow spread must be positive.")
    if not 0.0 <= background_dim <= 1.0:
        raise ValueError("Background visibility must be between 0.0 and 1.0.")

    kernel_size = int(glow_radius) | 1
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    edge_mask = np.clip(magnitude * (edge_gain / 255.0), 0.0, 1.0)

    # Boost hue saturation so glowing contours take vivid neon tones from the photo.
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.9 + 45.0, 0, 255)
    hsv[..., 2] = np.maximum(hsv[..., 2], 190.0)
    vivid = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

    neon_core = vivid * edge_mask[..., None]
    dilated = cv2.dilate(neon_core, np.ones((3, 3), dtype=np.uint8), iterations=1)
    halo = cv2.GaussianBlur(dilated, (kernel_size, kernel_size), 0)

    darkened = image.astype(np.float32) * background_dim
    combined = darkened + neon_core + halo * 0.85
    return np.rint(np.clip(combined, 0, 255)).astype(np.uint8)
