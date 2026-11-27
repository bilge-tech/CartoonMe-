"""Travel through photo history: each era reuses one of our filters plus one new idea.

* 1890s Cyanotype       - grayscale + gradient map (new idea: gradient map)
* 1920s Sepia Photo     - sepia colour matrix + film grain and vignette
* 1989 Handheld Console - the Pixel Art steps + 4-colour palette with Bayer dithering
* 2020s Anime           - the Cartoon Me Pro filter with fewer, flatter colours
"""

import cv2
import numpy as np

from filters import cartoon

# The 4 shades of a classic handheld console screen, from darkest to lightest (RGB).
HANDHELD_PALETTE = np.array([[15, 56, 15], [48, 98, 48], [139, 172, 15], [155, 188, 15]], dtype=np.uint8)

# 4x4 Bayer matrix for ordered dithering, scaled to thresholds between 0 and 1.
BAYER_4X4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16

# Cyanotype ("blueprint") colours for the darkest and lightest grey levels (RGB).
CYANOTYPE_DARK = np.array([18, 42, 92], dtype=np.float32)
CYANOTYPE_LIGHT = np.array([226, 236, 245], dtype=np.float32)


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


def _contrast_stretch(gray):
    """Map the darkest pixel to 0 and the brightest to 1 (linear intensity transform)."""
    low, high = gray.min(), gray.max()
    return (gray - low) / (high - low) if high > low else np.full_like(gray, 0.5)


def cyanotype_1890s(image):
    """Grayscale -> contrast stretch -> gradient map from Prussian blue to pale paper."""
    gray = _contrast_stretch(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32))
    # Each grey level picks a colour on the line between two colours (a 1-D colour lookup).
    gray = gray[..., None]
    print_blue = (1 - gray) * CYANOTYPE_DARK + gray * CYANOTYPE_LIGHT
    return _vignette(_film_grain(print_blue, 8), 0.35)


# Standard sepia matrix: each new channel is a weighted sum of the old R, G and B.
SEPIA_MATRIX = np.array([
    [0.393, 0.769, 0.189],
    [0.349, 0.686, 0.168],
    [0.272, 0.534, 0.131],
], dtype=np.float32)


def sepia_1920s(image):
    """Sepia colour matrix -> Gaussian film grain -> vignette."""
    sepia = np.clip(image.astype(np.float32) @ SEPIA_MATRIX.T, 0, 255)
    return _vignette(_film_grain(sepia, 18), 0.6)


def handheld_1989(image):
    """Downsampling -> contrast stretch -> Bayer dithering -> 4-colour palette -> nearest upsampling."""
    height, width = image.shape[:2]
    # Low-resolution screen: shrink so the longest side is about 160 pixels.
    scale = min(1.0, 160 / max(height, width))
    small_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = cv2.resize(image, small_size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = _contrast_stretch(gray)
    # Ordered dithering: compare each pixel with a repeating threshold pattern before
    # rounding to 4 levels, so in-between greys become a checkerboard of two shades.
    rows, cols = gray.shape
    threshold = np.tile(BAYER_4X4, (rows // 4 + 1, cols // 4 + 1))[:rows, :cols]
    levels = np.clip(np.floor(gray * 3 + threshold), 0, 3).astype(np.int32)
    screen = HANDHELD_PALETTE[levels]
    return cv2.resize(screen, (width, height), interpolation=cv2.INTER_NEAREST)


def anime_2020s(image):
    """Cartoon Me Pro with 8 colours: flat anime colours and ink outlines."""
    return cartoon.apply(image, colors=8)


# Era name -> processing function, in chronological order.
ERAS = {
    "1890s Cyanotype": cyanotype_1890s,
    "1920s Sepia Photo": sepia_1920s,
    "1989 Handheld Console": handheld_1989,
    "2020s Anime": anime_2020s,
}

METADATA = {
    "id": "time_machine",
    "name": "Time Machine",
    "description": "Restyle the photo as if it were taken in another decade.",
    "techniques": [
        "Gradient mapping", "Sepia colour matrix", "Gaussian noise (film grain)", "Vignette masking",
        "Area downsampling", "Ordered (Bayer) dithering", "Palette mapping", "Cartoon Me Pro",
    ],
    "parameters": {
        "era": {
            "label": "Era", "type": "choice", "options": list(ERAS), "default": "1920s Sepia Photo",
        },
        "strength": {
            "label": "Era Strength", "type": "float", "min": 0.0,
            "max": 1.0, "default": 1.0, "step": 0.05,
        },
    },
    "category": "Creative Effects",
    "status": "ready",
}


def apply(image, *, era="1920s Sepia Photo", strength=1.0):
    """Return the photo restyled as the chosen era, blended with the input by ``strength``."""
    if era not in ERAS:
        raise ValueError(f"Unknown era: {era!r}")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("Strength must be between 0 and 1.")
    styled = np.clip(ERAS[era](image), 0, 255)
    blended = (1.0 - strength) * image.astype(np.float32) + strength * styled
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)
