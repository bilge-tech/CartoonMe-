"""Studio Ghibli style: soft painted colours, airy pastel light, thin brown lines and paper.

Recipe:
1. Mean-shift painting   - two passes of mean-shift filtering on a small copy merge similar
                           neighbouring colours into soft painted patches.
2. Airy light (LAB)      - lift the shadows, add colour and a touch of warm golden light.
3. Blue sky boost (HSV)  - blue hues get extra saturation for the famous deep skies.
4. Brown ink (XDoG)      - thin lines, coloured dark brown instead of black.
5. Paper texture         - blurred Gaussian noise gently modulates the brightness.
"""

import cv2
import numpy as np

from filters._cartoon_tools import adjust_lab
from filters.cartoon import xdog_lines
from utils.image_utils import fit_within

INK = np.array([70, 45, 30], dtype=np.float32)  # Dark brown line colour.

METADATA = {
    "id": "ghibli",
    "name": "Studio Ghibli",
    "description": "Soft painted colours, airy pastel light, thin brown lines and paper texture.",
    "techniques": [
        "Mean-shift filtering", "Bilinear upsampling", "LAB tone lift", "HSV hue-range saturation",
        "XDoG ink lines", "Linear blending", "Gaussian noise texture",
    ],
    "parameters": {
        "softness": {
            "label": "Paint Softness", "type": "int", "min": 15,
            "max": 60, "default": 40, "step": 5,
        },
        "line_strength": {
            "label": "Line Strength", "type": "float", "min": 0.0,
            "max": 1.0, "default": 0.6, "step": 0.05,
        },
    },
    "category": "Cartoon Worlds",
    "status": "ready",
}


def mean_shift_paint(image, softness):
    """Step 1: every pixel moves to the average colour of nearby pixels with a similar colour.

    ``softness`` is the colour radius: colours closer than this merge into one patch.
    Working on a 520 px copy keeps it fast; the result is enlarged with bilinear interpolation,
    which also softens the patch edges like wet paint.
    """
    height, width = image.shape[:2]
    small = fit_within(image, 520)
    if min(small.shape[:2]) >= 8:
        small = cv2.pyrMeanShiftFiltering(small, 16, softness)
        small = cv2.pyrMeanShiftFiltering(small, 10, max(10, softness - 10))
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def apply(image, *, softness=40, line_strength=0.6):
    painted = mean_shift_paint(image, softness)
    # Step 2: L' = 26 + 0.8 L lifts the shadows; +25% colour; B + 4 is a warmer, golden light.
    light = adjust_lab(painted.astype(np.float32), lift=26, gain=0.8, chroma=1.25, b_shift=4)

    # Step 3: OpenCV hue runs 0-180; 90-130 covers cyan to blue.
    hsv = cv2.cvtColor(light.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    sky = (hsv[..., 0] > 90) & (hsv[..., 0] < 130)
    hsv[..., 1][sky] *= 1.35
    soft = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

    # Step 4: blend towards brown where the XDoG map has ink.
    ink = 1.0 - line_strength * (1.0 - xdog_lines(cv2.cvtColor(painted, cv2.COLOR_RGB2GRAY), 1.0))
    soft = soft * ink[..., None] + INK * (1.0 - ink[..., None])

    # Step 5: +-4% brightness variation from blurred noise (fixed seed, same result every time).
    height, width = image.shape[:2]
    noise = np.random.default_rng(0).normal(0.0, 1.0, (height, width)).astype(np.float32)
    soft *= (1.0 + 0.04 * cv2.GaussianBlur(noise, (0, 0), 1.2))[..., None]
    return np.clip(np.rint(soft), 0, 255).astype(np.uint8)
