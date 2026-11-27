"""Shared uniform RGB quantization for the cartoon and pixel-art effects."""

import cv2
import numpy as np


def quantize_colors(image, levels):
    """Map each RGB channel to evenly spaced levels, including 0 and 255."""
    if not 2 <= levels <= 256:
        raise ValueError("Color levels must be between 2 and 256.")

    # Build the mapping once for the 256 possible input intensities.
    step = 255.0 / (levels - 1)
    palette = np.round(np.arange(256) / step) * step
    return cv2.LUT(image, np.round(palette).astype(np.uint8))
