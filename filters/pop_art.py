"""Andy Warhol-inspired pop-art effect using quantization and palette mapping."""

import cv2
import numpy as np

METADATA = {
    "id": "pop_art",
    "name": "Pop Art Effect",
    "description": "Quantize luminance into bold color bands with optional 2x2 Warhol tiling.",
    "techniques": [
        "Grayscale conversion",
        "Color quantization",
        "Palette mapping",
        "Canny edge detection",
        "Spatial tiling",
    ],
    "parameters": {
        "levels": {
            "label": "Tone Levels", "type": "int", "min": 2,
            "max": 6, "default": 4, "step": 1,
        },
        "layout": {
            "label": "Layout", "type": "choice",
            "options": ["Warhol 2x2 Grid", "Single Frame"],
            "default": "Warhol 2x2 Grid",
        },
        "edge_strength": {
            "label": "Outline Strength", "type": "float", "min": 0.0,
            "max": 1.0, "default": 0.6, "step": 0.1,
        },
    },
    "category": "Creative Effects",
    "status": "ready",
}

# Four bold RGB anchor palettes interpolated to the requested number of tone levels.
_PALETTES = (
    np.array([[22, 14, 58], [232, 34, 128], [46, 213, 255], [255, 236, 72]], dtype=np.float32),
    np.array([[18, 36, 74], [228, 56, 42], [255, 168, 38], [250, 244, 198]], dtype=np.float32),
    np.array([[34, 12, 62], [116, 44, 212], [255, 118, 54], [190, 255, 62]], dtype=np.float32),
    np.array([[14, 48, 54], [0, 178, 169], [255, 82, 162], [255, 224, 102]], dtype=np.float32),
)


def _sample_palette(anchors, levels):
    """Interpolate RGB anchor colors into `levels` discrete uint8 colors."""
    positions = np.linspace(0, len(anchors) - 1, levels)
    low = np.floor(positions).astype(int)
    high = np.minimum(low + 1, len(anchors) - 1)
    weight = (positions - low)[:, None]
    colors = (1.0 - weight) * anchors[low] + weight * anchors[high]
    return np.rint(np.clip(colors, 0, 255)).astype(np.uint8)


def _colorize_panel(bins, edges, anchors, levels, edge_strength):
    palette = _sample_palette(anchors, levels)
    colored = palette[bins]
    if edge_strength > 0.0 and np.any(edges):
        factor = 1.0 - edge_strength
        colored = colored.copy()
        colored[edges] = np.rint(colored[edges].astype(np.float32) * factor).astype(np.uint8)
    return colored


def apply(image, *, levels=4, layout="Warhol 2x2 Grid", edge_strength=0.6):
    """Return a bold pop-art RGB image with the original dimensions."""
    if not 2 <= levels <= 6:
        raise ValueError("Tone levels must be between 2 and 6.")
    if not 0.0 <= edge_strength <= 1.0:
        raise ValueError("Outline strength must be between 0.0 and 1.0.")

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Stretch contrast when the image has a non-zero dynamic range.
    lo, hi = int(gray.min()), int(gray.max())
    if hi > lo:
        stretched = np.rint((gray.astype(np.float32) - lo) * (255.0 / (hi - lo))).astype(np.uint8)
    else:
        stretched = gray

    bins = np.minimum((stretched.astype(np.int32) * levels) // 256, levels - 1)
    edges = cv2.Canny(cv2.GaussianBlur(stretched, (3, 3), 0), 60, 150) != 0

    height, width = image.shape[:2]
    if layout == "Single Frame" or height < 2 or width < 2:
        return _colorize_panel(bins, edges, _PALETTES[0], levels, edge_strength)

    # Build a 2x2 Warhol grid whose combined dimensions exactly match the input.
    # Downsample grayscale once per tile size before palette mapping for 4x less work.
    h1 = height // 2
    h2 = height - h1
    w1 = width // 2
    w2 = width - w1
    tile_sizes = ((w1, h1), (w2, h1), (w1, h2), (w2, h2))

    panels = []
    for palette, size in zip(_PALETTES, tile_sizes):
        small_gray = cv2.resize(stretched, size, interpolation=cv2.INTER_AREA)
        small_bins = np.minimum((small_gray.astype(np.int32) * levels) // 256, levels - 1)
        small_edges = cv2.Canny(cv2.GaussianBlur(small_gray, (3, 3), 0), 60, 150) != 0
        panels.append(_colorize_panel(small_bins, small_edges, palette, levels, edge_strength))
    top = np.concatenate((panels[0], panels[1]), axis=1)
    bottom = np.concatenate((panels[2], panels[3]), axis=1)
    return np.concatenate((top, bottom), axis=0)
