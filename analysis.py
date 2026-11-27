"""Grayscale histogram calculations, independent of the Streamlit UI."""

import cv2
import numpy as np

from utils.image_utils import validate_rgb


def intensity_histogram(image):
    """Return the percentage of pixels at each grayscale intensity (0 to 255)."""
    validate_rgb(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    counts = np.bincount(gray.ravel(), minlength=256)
    return 100 * counts / gray.size


def describe_histograms(original, processed):
    """Quantify the change in mean intensity and grayscale distribution."""
    intensities = np.arange(256)
    original_mean = np.dot(intensities, original) / 100
    processed_mean = np.dot(intensities, processed) / 100
    # Half the L1 distance avoids counting the same redistributed share twice.
    difference = np.abs(original - processed).sum() / 2
    return (
        f"Mean grayscale intensity: {original_mean:.1f} → {processed_mean:.1f} "
        f"({processed_mean - original_mean:+.1f} on a 0–255 scale). "
        f"Histogram distance: {difference:.1f}% "
        "(0% for identical distributions and 100% for disjoint distributions)."
    )
