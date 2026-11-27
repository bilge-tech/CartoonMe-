"""Miniature (tilt-shift) effect using spatial blur masking and HSV boost."""

import cv2
import numpy as np

METADATA = {
    "id": "miniature",
    "name": "Miniature (Tilt-Shift) Effect",
    "description": "Simulate shallow depth of field and vivid toy-like colors.",
    "techniques": [
        "Gaussian smoothing",
        "Spatial gradient masking",
        "Alpha blending",
        "HSV saturation boost",
    ],
    "parameters": {
        "focus_position": {
            "label": "Focus Band Position", "type": "float", "min": 0.1,
            "max": 0.9, "default": 0.5, "step": 0.05,
        },
        "blur_strength": {
            "label": "Blur Strength", "type": "int", "min": 5,
            "max": 41, "default": 21, "step": 2,
        },
        "saturation": {
            "label": "Toy Color Boost", "type": "float", "min": 1.0,
            "max": 2.0, "default": 1.45, "step": 0.05,
        },
    },
    "status": "ready",
}


def apply(image, *, focus_position=0.5, blur_strength=21, saturation=1.45):
    """Return a tilt-shift miniature RGB image with the original dimensions."""
    if not 0.0 <= focus_position <= 1.0:
        raise ValueError("Focus band position must be between 0.0 and 1.0.")
    if blur_strength < 1:
        raise ValueError("Blur strength must be positive.")

    kernel_size = int(blur_strength) | 1

    # Boost saturation and slight contrast to give scenes a painted toy-model appearance.
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0, 255)
    vivid = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

    blurred = cv2.GaussianBlur(vivid, (kernel_size, kernel_size), 0)
    blurred = cv2.GaussianBlur(blurred, (kernel_size, kernel_size), 0)

    height = image.shape[0]
    y_norm = np.linspace(0.0, 1.0, height, dtype=np.float32) if height > 1 else np.array([0.5], dtype=np.float32)
    distance = np.abs(y_norm - focus_position)

    # Keep a sharp strip around focus_position, then ramp smoothly to full blur.
    band_half = 0.12
    ramp = 0.22
    t = np.clip((distance - band_half) / ramp, 0.0, 1.0)
    mask = (t * t * (3.0 - 2.0 * t))[:, None, None]

    blended = vivid * (1.0 - mask) + blurred * mask
    return np.rint(np.clip(blended, 0, 255)).astype(np.uint8)
