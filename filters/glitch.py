"""Deterministic digital glitch effect via RGB shift, slice offsets, and scanlines."""

import numpy as np

METADATA = {
    "id": "glitch",
    "name": "Glitch Effect",
    "description": "Offset RGB channels, shift horizontal slices, and add CRT scanlines.",
    "techniques": [
        "RGB channel shift",
        "Spatial slice displacement",
        "Scanline intensity modulation",
    ],
    "parameters": {
        "rgb_shift": {
            "label": "RGB Channel Shift", "type": "int", "min": 0,
            "max": 30, "default": 10, "step": 1,
        },
        "slice_intensity": {
            "label": "Slice Distortion", "type": "float", "min": 0.0,
            "max": 1.0, "default": 0.45, "step": 0.05,
        },
        "scanlines": {
            "label": "Scanline Darkness", "type": "float", "min": 0.0,
            "max": 0.6, "default": 0.2, "step": 0.05,
        },
    },
    "status": "ready",
}


def apply(image, *, rgb_shift=10, slice_intensity=0.45, scanlines=0.2):
    """Return a deterministic glitched RGB image with the original dimensions."""
    if rgb_shift < 0:
        raise ValueError("RGB channel shift must be non-negative.")
    if not 0.0 <= slice_intensity <= 1.0:
        raise ValueError("Slice distortion must be between 0.0 and 1.0.")
    if not 0.0 <= scanlines <= 0.8:
        raise ValueError("Scanline darkness must be between 0.0 and 0.8.")

    height, width = image.shape[:2]
    result = image.copy()

    # Chromatic aberration: shift Red right and Blue left while keeping Green centered.
    if rgb_shift > 0 and width > 1:
        shift = min(int(rgb_shift), width - 1)
        result[..., 0] = np.roll(image[..., 0], shift, axis=1)
        result[..., 2] = np.roll(image[..., 2], -shift, axis=1)

    # Deterministic slice shifts so identical parameters always reproduce identical results.
    if slice_intensity > 0.0 and height >= 4 and width > 1:
        seed = (height * 31 + width * 17 + int(rgb_shift) * 13 + int(round(slice_intensity * 100))) % (2**31)
        rng = np.random.default_rng(seed)
        num_slices = max(2, int(round(slice_intensity * 14)))
        max_offset = max(1, int(round(width * 0.12 * slice_intensity)))
        max_band = max(2, height // 12)
        for _ in range(num_slices):
            y0 = int(rng.integers(0, height))
            band_h = int(rng.integers(1, max_band + 1))
            y1 = min(height, y0 + band_h)
            offset = int(rng.integers(-max_offset, max_offset + 1))
            if offset != 0:
                result[y0:y1] = np.roll(result[y0:y1], offset, axis=1)

    # Darken alternate rows to emulate CRT scanlines.
    if scanlines > 0.0 and height > 1:
        factor = 1.0 - scanlines
        result[1::2] = np.rint(result[1::2].astype(np.float32) * factor).astype(np.uint8)

    return result
