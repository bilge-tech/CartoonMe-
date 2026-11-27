"""Building blocks shared by the cartoon styles (Spider-Verse Comic, Cartoon Night).

Every function here is one classical DIP idea, so each style file stays a short recipe.
"""

import cv2
import numpy as np

from filters._kmeans import kmeans_colors
from filters.cartoon import smooth
from utils.image_utils import fit_within


def flat_regions(image, colors, work_side=560):
    """Large, clean colour regions -> (labels, centers).

    The photo is shrunk to ``work_side`` pixels, smoothed and clustered with k-means, so fine
    texture never becomes its own region. The label map is cleaned with a median filter and
    enlarged back with nearest-neighbour resizing (labels must stay whole numbers), then a
    second median smooths the staircase edges of the enlarged regions.
    """
    height, width = image.shape[:2]
    small = smooth(fit_within(image, work_side), 3)
    labels, centers = kmeans_colors(small, colors)
    labels = cv2.medianBlur(labels.astype(np.uint8), 5)
    labels = cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)
    return cv2.medianBlur(labels, 5).astype(np.int32), centers


def adjust_lab(rgb, lift=0.0, gain=1.0, chroma=1.0, a_shift=0.0, b_shift=0.0):
    """Recolour in LAB: L' = lift + gain * L (light), A/B' = chroma * A/B + shift (colour)."""
    lab = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    lab[..., 0] = np.clip(lift + lab[..., 0] * gain, 0, 100)
    lab[..., 1] = lab[..., 1] * chroma + a_shift
    lab[..., 2] = lab[..., 2] * chroma + b_shift
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) * 255.0, 0, 255)
