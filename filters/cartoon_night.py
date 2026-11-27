"""Cartoon Night: turn a daytime photo into the night scene of an animated film.

Recipe:
1. Flat colour regions   - smoothing + k-means on a small copy (filters/_cartoon_tools.py).
2. Find the sky          - smooth blue or white areas connected to the top edge.
3. Night palette (LAB)   - only the ~10 k-means colours are recoloured: darker and bluer.
4. Night sky             - a vertical navy gradient with outlined stars and a moon; the moon
                           sits where the distance transform finds the widest open sky.
5. Lights                - small, warm, very light patches (lamps, lit windows) glow yellow,
                           with a Gaussian halo added on top.
6. Ink lines (XDoG)      - the outlines of Cartoon Me Pro.
"""

import cv2
import numpy as np

from filters._cartoon_tools import adjust_lab, flat_regions
from filters.cartoon import smooth, xdog_lines
from utils.image_utils import fit_within

SKY_TOP = np.array([12, 16, 48], dtype=np.float32)  # Deep navy at the top of the sky.
SKY_HORIZON = np.array([48, 52, 110], dtype=np.float32)  # Lighter blue near the horizon.
WINDOW = np.array([255, 205, 90], dtype=np.float32)  # Warm window light.
MOON = (250, 236, 170)
SKY_SIDE = 400  # Working size of the sky test, so its thresholds do not depend on resolution.
INK = (20, 20, 35)

METADATA = {
    "id": "cartoon_night",
    "name": "Cartoon Night",
    "description": "The photo becomes the night scene of an animated film: stars, moon and glowing lights.",
    "techniques": [
        "K-means colour clustering", "Connected components", "Sobel texture test", "Palette remapping (LAB)",
        "Vertical gradient", "Distance transform", "Thresholding", "Gaussian glow",
        "Additive blending", "XDoG ink lines",
    ],
    "parameters": {
        "darkness": {
            "label": "Night Darkness", "type": "float", "min": 0.25,
            "max": 0.75, "default": 0.45, "step": 0.05,
        },
        "stars": {
            "label": "Number of Stars", "type": "int", "min": 0,
            "max": 200, "default": 70, "step": 10,
        },
        "moon": {"label": "Show Moon", "type": "bool", "default": True},
    },
    "category": "Cartoon Worlds",
    "status": "ready",
}


def sky_mask(image, labels, centers):
    """Step 2: the sky is the smooth, blue or white part of the photo connected to the top edge.

    1. Sky colours: blue (B clearly above R) or light and nearly colourless (cloudy sky).
       Saturated colours such as an orange jacket are never sky.
    2. Connected components of all sky-coloured pixels: a sky gradient split into several
       k-means bands still forms one piece.
    3. A piece is sky if it touches the top row, covers at least 15% of the photo and is smooth:
       its median Sobel gradient is low (grass, sand or a wall are textured). The median is
       used because a few branch edges inside a real sky would raise the mean.

    The test runs on a copy at most SKY_SIDE pixels wide, because gradients depend on the
    resolution; the mask is then enlarged back to the photo size.
    """
    height, width = labels.shape
    image = fit_within(image, SKY_SIDE)
    labels = cv2.resize(labels.astype(np.uint8), (image.shape[1], image.shape[0]),
                        interpolation=cv2.INTER_NEAREST).astype(np.int32)
    rgb = centers.astype(np.float32)
    brightness = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    spread = rgb.max(axis=1) - rgb.min(axis=1)
    blue = (rgb[:, 2] > rgb[:, 0] + 15) & (rgb[:, 2] >= rgb[:, 1])
    cloudy = (brightness >= 150) & (spread < 45)
    candidates = np.isin(labels, np.flatnonzero(blue | cloudy))

    gray = cv2.cvtColor(smooth(image, 2), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gradient = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    count, components, stats, _ = cv2.connectedComponentsWithStats(candidates.astype(np.uint8), connectivity=4)
    sky = np.zeros(labels.shape, dtype=bool)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_TOP] != 0 or stats[index, cv2.CC_STAT_AREA] < labels.size * 0.15:
            continue
        piece = components == index
        if np.median(gradient[piece]) < 13.5:
            sky |= piece
    # Closing fills small holes such as birds inside the sky.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    sky = cv2.morphologyEx(sky.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    return cv2.resize(sky, (width, height), interpolation=cv2.INTER_NEAREST) > 0


def light_mask(labels, centers, sky):
    """Step 5: small, warm, very light patches (lamps, lit windows) glow at night.

    * The region's average colour must be light (>= 190) and warm (R at least 20 above B), so
      white clouds, white walls, teeth or sky patches never turn into lamps.
    * Size: 20 pixels up to 1.5% of the photo, not touching the border.
    * Shape: the patch must fill at least half of its bounding box (lamps and windows are
      compact; thin bright streaks are not).
    """
    rgb = centers.astype(np.float32)
    brightness = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    warm = rgb[:, 0] >= rgb[:, 2] + 20
    lights = np.zeros(labels.shape, dtype=bool)
    height, width = labels.shape
    for label in np.flatnonzero((brightness >= 190) & warm):
        region = (labels == label) & ~sky
        count, components, stats, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8), connectivity=4)
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            touches_border = x == 0 or y == 0 or x + w == width or y + h == height
            if 20 <= area <= labels.size * 0.015 and area >= 0.5 * w * h and min(w, h) >= 3 and not touches_border:
                lights |= components == index
    return lights


def night_palette(centers, darkness):
    """Step 3: L' = 6 + darkness * L, colours muted to 60% and shifted towards blue (B - 18)."""
    night = adjust_lab(centers[None].astype(np.float32), lift=6, gain=darkness, chroma=0.6, b_shift=-18)
    return night[0]


def draw_star(canvas, x, y, size):
    """A four-pointed cartoon star: a filled diamond pair with a dark outline."""
    points = np.array([
        [x, y - size], [x + size // 3, y - size // 3], [x + size, y], [x + size // 3, y + size // 3],
        [x, y + size], [x - size // 3, y + size // 3], [x - size, y], [x - size // 3, y - size // 3],
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [points], (255, 250, 210), cv2.LINE_AA)
    cv2.polylines(canvas, [points], True, INK, 1, cv2.LINE_AA)


def paint_sky(canvas, sky, stars, moon):
    """Step 4: gradient, stars and moon, drawn only inside the sky mask."""
    height, width = sky.shape
    rows = np.where(sky.any(axis=1))[0]
    if rows.size == 0:
        return canvas
    # Vertical gradient from the top of the image to the lowest sky row.
    t = np.clip(np.arange(height, dtype=np.float32) / max(rows.max(), 1), 0, 1)[:, None, None]
    gradient = (1 - t) * SKY_TOP + t * SKY_HORIZON
    canvas[sky] = np.broadcast_to(gradient, canvas.shape)[sky]

    layer = canvas.copy()
    scale = max(height, width) / 600
    rng = np.random.default_rng(7)  # Fixed seed: the same stars every time.
    ys, xs = np.nonzero(sky)
    for index in rng.choice(len(xs), size=min(stars, len(xs)), replace=False) if stars else []:
        size = int(round(rng.choice([2, 3, 3, 4, 6]) * scale))
        if size <= 2:
            cv2.circle(layer, (int(xs[index]), int(ys[index])), max(1, size // 2), (255, 250, 220), -1, cv2.LINE_AA)
        else:
            draw_star(layer, int(xs[index]), int(ys[index]), size)

    if moon:
        # Distance transform: each sky pixel's distance to the nearest non-sky pixel.
        distance = cv2.distanceTransform(np.pad(sky.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        _, widest, _, (mx, my) = cv2.minMaxLoc(distance)
        radius = int(min(widest * 0.6, max(height, width) / 12))
        if radius >= 6:
            cv2.circle(layer, (mx, my), radius, MOON, -1, cv2.LINE_AA)
            # A crescent: cover part of the full moon with a sky-coloured circle.
            cv2.circle(layer, (mx + radius // 2, my - radius // 4), radius, tuple(int(c) for c in gradient[my, 0]), -1, cv2.LINE_AA)
            cv2.circle(layer, (mx, my), radius, INK, max(1, radius // 12), cv2.LINE_AA)
    canvas[sky] = layer[sky]
    return canvas


def apply(image, *, darkness=0.45, stars=70, moon=True):
    labels, centers = flat_regions(image, 10)
    sky = sky_mask(image, labels, centers)
    scene = night_palette(centers, darkness)[labels].astype(np.float32)

    lights = light_mask(labels, centers, sky)
    scene[lights] = WINDOW
    scene = paint_sky(scene, sky, stars, moon)

    # Ink lines, then the glow on top so lights shine over the outlines.
    ink = xdog_lines(cv2.cvtColor(smooth(image, 3), cv2.COLOR_RGB2GRAY), 1.4)
    scene *= ink[..., None]
    glow_size = max(3, int(max(image.shape[:2]) / 60)) | 1
    glow = cv2.GaussianBlur(lights.astype(np.float32), (glow_size * 4 + 1, glow_size * 4 + 1), 0)
    scene += glow[..., None] * WINDOW * 0.6
    return np.clip(np.rint(scene), 0, 255).astype(np.uint8)
