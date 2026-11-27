"""Travel through photo history: each era is a short chain of classical DIP operations."""

import cv2
import numpy as np

from filters._quantization import quantize_colors

# The 4 shades of a classic handheld console screen, from darkest to lightest (RGB).
HANDHELD_PALETTE = np.array([[15, 56, 15], [48, 98, 48], [139, 172, 15], [155, 188, 15]], dtype=np.uint8)

# 4x4 Bayer matrix for ordered dithering, scaled to thresholds between 0 and 1.
BAYER_4X4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16


def _vignette(image, amount):
    """Darken the corners: multiply by a radial mask that is 1 at the centre."""
    height, width = image.shape[:2]
    y, x = np.ogrid[:height, :width]
    # Normalised distance from the centre: 0 in the middle, about 1 at the corners.
    distance = np.sqrt(((x - (width - 1) / 2) / max(width / 2, 1)) ** 2
                       + ((y - (height - 1) / 2) / max(height / 2, 1)) ** 2) / np.sqrt(2)
    mask = 1.0 - amount * distance ** 2
    return image.astype(np.float32) * mask[..., None]


def _film_grain(image, sigma):
    """Add Gaussian noise. A fixed seed keeps the result identical every time."""
    noise = np.random.default_rng(0).normal(0.0, sigma, image.shape[:2]).astype(np.float32)
    return image.astype(np.float32) + noise[..., None]


def newspaper_1920s(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Sepia colour matrix applied to a grey image = brown tint (R, G, B weights).
    sepia = gray[..., None] * np.array([1.07, 0.74, 0.43], dtype=np.float32)
    return _vignette(_film_grain(sepia, 18), 0.6)


def polaroid_1970s(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] *= 0.65  # Faded, less saturated colours.
    faded = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    # Tone curve: lift the blacks (never fully dark) and lower the whites a little.
    faded = 35 + faded * 0.80
    faded *= np.array([1.08, 1.0, 0.85], dtype=np.float32)  # Warm cast: more red, less blue.
    soft = cv2.GaussianBlur(faded, (0, 0), 1.0)
    return _vignette(soft, 0.45)


def handheld_1989(image):
    height, width = image.shape[:2]
    # Low-resolution screen: shrink so the longest side is about 160 pixels.
    scale = min(1.0, 160 / max(height, width))
    small_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = cv2.resize(image, small_size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Contrast stretch so the darkest pixel becomes 0 and the brightest 1.
    low, high = gray.min(), gray.max()
    gray = (gray - low) / (high - low) if high > low else np.full_like(gray, 0.5)
    # Ordered dithering: compare each pixel with a repeating threshold pattern before
    # rounding to 4 levels, so in-between greys become a checkerboard of two shades.
    rows, cols = gray.shape
    threshold = np.tile(BAYER_4X4, (rows // 4 + 1, cols // 4 + 1))[:rows, :cols]
    levels = np.clip(np.floor(gray * 3 + threshold), 0, 3).astype(np.int32)
    screen = HANDHELD_PALETTE[levels]
    return cv2.resize(screen, (width, height), interpolation=cv2.INTER_NEAREST)


def anime_2020s(image):
    smooth = cv2.bilateralFilter(image, 9, 75, 75)
    smooth = cv2.bilateralFilter(smooth, 9, 75, 75)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] *= 1.45  # Vivid colours.
    hsv[..., 2] = hsv[..., 2] * 0.9 + 25  # Brighter, flatter lighting.
    vivid = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
    flat = quantize_colors(vivid, 6)
    # Adaptive threshold compares each pixel with its neighbourhood: dark details become lines.
    gray = cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), 5)
    block = max(3, (min(image.shape[:2]) // 40) | 1)
    lines = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, 6)
    return flat.astype(np.float32) * (lines[..., None] / 255.0)


# Era name -> (processing function, recipe shown in the "Which Year?" game).
ERAS = {
    "1920s Newspaper": (newspaper_1920s, [
        "Grayscale conversion", "Sepia colour tint", "Gaussian noise (film grain)", "Radial vignette mask",
    ]),
    "1970s Polaroid": (polaroid_1970s, [
        "HSV desaturation", "Tone curve (lifted blacks)", "Warm channel scaling", "Gaussian blur", "Radial vignette mask",
    ]),
    "1989 Handheld Console": (handheld_1989, [
        "Area downsampling", "Contrast stretching", "Ordered (Bayer) dithering",
        "4-colour palette mapping", "Nearest-neighbour upsampling",
    ]),
    "2020s Anime": (anime_2020s, [
        "Bilateral smoothing (x2)", "HSV saturation boost", "Colour quantization", "Adaptive-threshold outlines",
    ]),
}

METADATA = {
    "id": "time_machine",
    "name": "Time Machine",
    "description": "Restyle the photo as if it were taken in another decade.",
    "techniques": [
        "Colour space conversion", "Tone curves", "Gaussian noise", "Vignette masking",
        "Ordered dithering", "Palette mapping", "Adaptive thresholding",
    ],
    "parameters": {
        "era": {
            "label": "Era", "type": "choice", "options": list(ERAS), "default": "1920s Newspaper",
        },
        "strength": {
            "label": "Era Strength", "type": "float", "min": 0.0,
            "max": 1.0, "default": 1.0, "step": 0.05,
        },
    },
    "status": "ready",
}


def apply(image, *, era="1920s Newspaper", strength=1.0):
    """Return the photo restyled as the chosen era, blended with the input by ``strength``."""
    if era not in ERAS:
        raise ValueError(f"Unknown era: {era!r}")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("Strength must be between 0 and 1.")
    styled = np.clip(ERAS[era][0](image), 0, 255)
    blended = (1.0 - strength) * image.astype(np.float32) + strength * styled
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)
