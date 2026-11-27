"""Sepia color transformation using the standard RGB coefficients."""

import numpy as np

METADATA = {
    "id": "sepia",
    "name": "Sepia Filter",
    "description": "Give your photo warm, brown tones with a classic sepia color transform.",
    "techniques": ["Color transformation", "Linear blending", "Intensity scaling"],
    "parameters": {
        "intensity": {
            "label": "Sepia Intensity", "type": "float", "min": 0.0,
            "max": 1.0, "default": 1.0, "step": 0.05,
        },
        "brightness": {
            "label": "Brightness", "type": "float", "min": 0.5,
            "max": 1.5, "default": 1.0, "step": 0.05,
        },
    },
    "status": "ready",
}

# Each row contains the weights of the original R, G and B channels
# for one output channel, ordered R, G, B.
SEPIA_MATRIX = np.array([
    [0.393, 0.769, 0.189],
    [0.349, 0.686, 0.168],
    [0.272, 0.534, 0.131],
])


def apply(image, *, intensity=1.0, brightness=1.0):
    """Return a new RGB uint8 image without changing the input."""
    if not 0.0 <= intensity <= 1.0 or not 0.5 <= brightness <= 1.5:
        raise ValueError("Sepia intensity or brightness is outside its valid range.")

    # Pixels are row vectors, so transpose the matrix to compute all RGB outputs.
    rgb = image.astype(np.float64)
    sepia = rgb @ SEPIA_MATRIX.T
    np.clip(sepia, 0, 255, out=sepia)

    # Mix with the original, then scale brightness. Clip before casting to uint8
    # so highlights saturate instead of wrapping around.
    rgb *= 1.0 - intensity
    sepia *= intensity
    rgb += sepia
    rgb *= brightness
    np.clip(rgb, 0, 255, out=rgb)
    return np.rint(rgb, out=rgb).astype(np.uint8)
