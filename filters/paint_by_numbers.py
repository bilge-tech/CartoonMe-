"""Turn a photo into a printable paint-by-numbers page.

Pipeline (each step is one classical DIP operation):
0. Area downsampling - work on a small copy so regions come out large and paintable.
1. Bilateral filter  - smooth textures but keep object edges.
2. K-means           - reduce the photo to K paint colours (filters/_kmeans.py).
3. Median filter     - remove tiny speckle regions from the colour-label map.
4. Boundary test     - a pixel is a border if its right or lower neighbour has another label.
5. Connected regions - find each separate patch of one colour.
6. Distance transform - put the number at the point farthest from the patch border.
"""

import cv2
import numpy as np

from filters._kmeans import kmeans_colors
from utils.image_utils import fit_within

WORK_SIDE = 480  # Regions are found at this resolution, then enlarged to the page.
INK = (70, 70, 70)
PAPER = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX

METADATA = {
    "id": "paint_by_numbers",
    "name": "Paint by Numbers",
    "description": "Create a numbered colouring page with a matching paint palette.",
    "techniques": [
        "Bilateral smoothing", "K-means colour clustering", "Median filtering",
        "Boundary detection", "Connected components", "Distance transform",
    ],
    "parameters": {
        "colors": {
            "label": "Number of Paints", "type": "int", "min": 3,
            "max": 16, "default": 8, "step": 1,
        },
        "cleanup": {
            "label": "Region Cleanup", "type": "int", "min": 1,
            "max": 15, "default": 7, "step": 2,
        },
        "mode": {
            "label": "Mode", "type": "choice",
            "options": ["Colouring Page", "Painted Preview"], "default": "Colouring Page",
        },
        "show_legend": {"label": "Show Paint Legend", "type": "bool", "default": True},
    },
    "status": "ready",
}


def colour_regions(image, colors, cleanup):
    """Steps 1-3: return a cleaned label map (values 0..K-1) and the K paint colours.

    Regions are computed on a copy at most WORK_SIDE pixels wide: fine textures such as fur
    or grass vanish, so the page gets large, paintable areas (and it is faster).
    """
    work = fit_within(image, WORK_SIDE)
    smooth = cv2.bilateralFilter(work, 9, 60, 60)
    labels, centers = kmeans_colors(smooth, colors)
    if cleanup > 1:
        # The median of the neighbourhood replaces isolated labels with the majority label.
        labels = cv2.medianBlur(labels.astype(np.uint8), cleanup).astype(np.int32)
    return labels, centers


def resize_labels(labels, size):
    """Enlarge a label map; nearest neighbour keeps labels exact, a median smooths the steps."""
    resized = cv2.resize(labels.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    if size[0] > labels.shape[1] * 1.5:
        resized = cv2.medianBlur(resized, 5)
    return resized.astype(np.int32)


def region_borders(labels):
    """Step 4: True where a pixel's right or lower neighbour belongs to another region."""
    border = np.zeros(labels.shape, dtype=bool)
    border[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    border[:-1, :] |= labels[:-1, :] != labels[1:, :]
    return border


def draw_numbers(canvas, labels):
    """Steps 5-6: write each colour number inside every patch that is large enough."""
    height, width = labels.shape
    min_area = max(60, height * width // 2500)
    for color_index in np.unique(labels):
        mask = (labels == color_index).astype(np.uint8)
        count, components, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        for component in range(1, count):
            x, y, w, h, area = stats[component]
            if area < min_area:
                continue
            patch = (components[y:y + h, x:x + w] == component).astype(np.uint8)
            # Distance to the nearest border pixel; its maximum is the patch's "centre".
            distance = cv2.distanceTransform(np.pad(patch, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
            _, radius, _, (cx, cy) = cv2.minMaxLoc(distance)
            text = str(color_index + 1)
            scale = min(1.2, radius / 14)
            if scale < 0.3:
                continue
            thickness = 1 if scale < 0.8 else 2
            (tw, th), _ = cv2.getTextSize(text, FONT, scale, thickness)
            origin = (int(x + cx - tw // 2), int(y + cy + th // 2))
            cv2.putText(canvas, text, origin, FONT, scale, INK, thickness, cv2.LINE_AA)


def draw_legend(strip, centers):
    """Paint one numbered swatch per colour across the legend strip."""
    height, width = strip.shape[:2]
    slot = width / len(centers)
    size = int(max(4, min(height * 0.6, slot * 0.45)))
    scale = max(0.3, size / 28)
    for index, color in enumerate(centers):
        left = int(index * slot + (slot - size) / 2)
        top = (height - size) // 2
        cv2.rectangle(strip, (left, top), (left + size, top + size), tuple(int(c) for c in color), -1)
        cv2.rectangle(strip, (left, top), (left + size, top + size), INK, 1)
        (tw, th), _ = cv2.getTextSize(str(index + 1), FONT, scale, 1)
        brightness = int(color @ np.array([0.299, 0.587, 0.114]))
        text_color = (0, 0, 0) if brightness > 128 else (255, 255, 255)
        cv2.putText(strip, str(index + 1), (left + (size - tw) // 2, top + (size + th) // 2),
                    FONT, scale, text_color, 1, cv2.LINE_AA)


def apply(image, *, colors=8, cleanup=7, mode="Colouring Page", show_legend=True):
    """Return the page with the same width and height as the input photo."""
    if mode not in METADATA["parameters"]["mode"]["options"]:
        raise ValueError(f"Unknown mode: {mode!r}")
    height, width = image.shape[:2]
    labels, centers = colour_regions(image, colors, cleanup)

    # Keep the output size equal to the input: shrink the page to leave room for the legend.
    legend_height = height // 9 if show_legend and height >= 60 and width >= 60 else 0
    scale = (height - legend_height) / height
    page_size = (max(1, round(width * scale)), height - legend_height)
    labels = resize_labels(labels, page_size)

    page = np.empty((*labels.shape, 3), dtype=np.uint8)
    page[:] = PAPER if mode == "Colouring Page" else centers[labels]
    border = region_borders(labels)
    if max(labels.shape) > 900:
        border = cv2.dilate(border.astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool)
    page[border] = INK
    if mode == "Colouring Page":
        draw_numbers(page, labels)

    output = np.empty_like(image)
    output[:] = PAPER
    left = (width - page.shape[1]) // 2
    output[:page.shape[0], left:left + page.shape[1]] = page
    if legend_height:
        draw_legend(output[height - legend_height:], centers)
    return output
